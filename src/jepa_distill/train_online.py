"""Online co-adapting teacher-student KD & Predictive Latent Distillation trainer.

Supports any Hugging Face causal LM family (SmolLM2, Qwen3, etc.) sharing a
tokenizer between teacher and student, with optional floating teacher LoRA
adapters anchored by teacher cross-entropy loss so teacher representations can
co-adapt toward the student without collapsing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from jepa_distill.data import MathExample, format_prompt, load_math_dataset
from jepa_distill.losses import (
    compute_ce_loss,
    compute_jepa_loss,
    compute_off_diag_cos_sim,
    compute_topk_kl_loss,
)
from jepa_distill.model_family import resolve_layer_index, select_pred_token_ids
from jepa_distill.train import build_jepa_projection, extract_solution_logits, set_seed


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper compatible with nn.Linear and 4-bit Linear4bit."""

    def __init__(
        self,
        base_layer: nn.Module,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: float = 16.0,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.lora_a = nn.Linear(in_features, self.r, bias=False, dtype=dtype, device=device)
        self.lora_b = nn.Linear(self.r, out_features, bias=False, dtype=dtype, device=device)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_in = x.to(self.lora_a.weight.dtype)
        delta = self.lora_b(self.lora_a(lora_in)) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_teacher_lora(
    teacher_model: nn.Module,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    start_layer_idx: int = 0,
    r: int = 8,
    alpha: float = 16.0,
    dtype: torch.dtype = torch.bfloat16,
) -> list[nn.Parameter]:
    """Freeze base teacher weights and inject LoRA into upper transformer layers."""
    for p in teacher_model.parameters():
        p.requires_grad = False

    layers = teacher_model.model.layers
    device = next(teacher_model.parameters()).device
    trainable: list[nn.Parameter] = []

    for layer_idx in range(max(0, start_layer_idx), len(layers)):
        layer = layers[layer_idx]
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for name in target_modules:
            sub = getattr(attn, name, None)
            if sub is None or not hasattr(sub, "in_features") or not hasattr(sub, "out_features"):
                continue
            wrapped = LoRALinear(
                base_layer=sub,
                in_features=int(sub.in_features),
                out_features=int(sub.out_features),
                r=r,
                alpha=alpha,
                dtype=dtype,
                device=device,
            )
            setattr(attn, name, wrapped)
            trainable.extend([wrapped.lora_a.weight, wrapped.lora_b.weight])

    return trainable


class RunningTargetMean:
    """EMA mean tracker for online target centering (prevents constant-vector collapse)."""

    def __init__(self, momentum: float = 0.99) -> None:
        self.momentum = float(momentum)
        self.mean: torch.Tensor | None = None

    @torch.no_grad()
    def update_and_get(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        batch_mean = x.detach().float().mean(dim=0)
        if self.mean is None:
            self.mean = batch_mean.clone()
        elif update:
            self.mean = self.momentum * self.mean.to(batch_mean.device) + (1.0 - self.momentum) * batch_mean
        return self.mean.to(x.device)


class OnlineMathDataset(Dataset):
    """In-memory tokenized (Question, Solution) dataset for any model family."""

    def __init__(
        self,
        examples: list[MathExample],
        tokenizer,
        max_seq_len: int = 512,
    ) -> None:
        self.records: list[dict[str, torch.Tensor]] = []
        eos_id = tokenizer.eos_token_id
        for ex in examples:
            prompt_text = format_prompt(ex.question, tokenizer=tokenizer)
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
            sol_ids = tokenizer.encode(ex.solution, add_special_tokens=False)
            if eos_id is not None:
                sol_ids = sol_ids + [eos_id]
            if len(prompt_ids) + len(sol_ids) > max_seq_len:
                keep_sol = max(16, max_seq_len - len(prompt_ids))
                sol_ids = sol_ids[:keep_sol]
            self.records.append(
                {
                    "prompt_ids": torch.tensor(prompt_ids, dtype=torch.int32),
                    "solution_ids": torch.tensor(sol_ids, dtype=torch.int32),
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.records[idx]


def make_online_collate_fn(pad_token_id: int, pred_token_ids: list[int]):
    """Build a batch collator for online teacher-student training."""
    pred_t = torch.tensor(pred_token_ids, dtype=torch.long)

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        full_seqs, prompt_lens, sol_lens, v1_seqs = [], [], [], []
        for rec in batch:
            p_ids = rec["prompt_ids"].long()
            s_ids = rec["solution_ids"].long()
            full_seqs.append(torch.cat([p_ids, s_ids], dim=0))
            prompt_lens.append(len(p_ids))
            sol_lens.append(len(s_ids))
            v1_seqs.append(torch.cat([p_ids, pred_t], dim=0))

        max_full = max(len(x) for x in full_seqs)
        max_sol = max(sol_lens)
        max_v1 = max(len(x) for x in v1_seqs)

        input_ids = torch.full((bsz, max_full), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_full), dtype=torch.long)
        labels = torch.full((bsz, max_full), -100, dtype=torch.long)
        sol_mask = torch.zeros((bsz, max_sol), dtype=torch.float32)

        v1_ids = torch.full((bsz, max_v1), pad_token_id, dtype=torch.long)
        v1_mask = torch.zeros((bsz, max_v1), dtype=torch.long)
        v1_last_idx = torch.zeros(bsz, dtype=torch.long)

        for i in range(bsz):
            seq = full_seqs[i]
            p_len, s_len = prompt_lens[i], sol_lens[i]
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1
            labels[i, p_len : p_len + s_len] = seq[p_len : p_len + s_len]
            sol_mask[i, :s_len] = 1.0

            v1 = v1_seqs[i]
            v1_ids[i, : len(v1)] = v1
            v1_mask[i, : len(v1)] = 1
            v1_last_idx[i] = len(v1) - 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_lens": torch.tensor(prompt_lens, dtype=torch.long),
            "sol_lens": torch.tensor(sol_lens, dtype=torch.long),
            "sol_mask": sol_mask,
            "v1_ids": v1_ids,
            "v1_mask": v1_mask,
            "v1_last_idx": v1_last_idx,
        }

    return collate


def extract_teacher_delta_target(
    hidden_states: torch.Tensor,
    prompt_lens: torch.Tensor,
    sol_lens: torch.Tensor,
    tail_tokens: int = 12,
) -> torch.Tensor:
    """Extract per-example reasoning delta: mean(last `tail_tokens` non-EOS) - question_end."""
    bsz = hidden_states.size(0)
    out = []
    for i in range(bsz):
        p_len = int(prompt_lens[i].item())
        s_len = int(sol_lens[i].item())
        sol_end = p_len + s_len - 1 if s_len > 1 else p_len + s_len
        tail_start = max(p_len, sol_end - max(1, tail_tokens))
        q_vec = hidden_states[i, p_len - 1].float()
        tail_vec = hidden_states[i, tail_start:sol_end].float().mean(dim=0)
        out.append(tail_vec - q_vec)
    return torch.stack(out, dim=0)


def compute_online_step(
    student_model: nn.Module,
    teacher_model: nn.Module,
    batch: dict[str, torch.Tensor],
    kd_alpha: float,
    temperature: float,
    kl_type: str,
    topk: int,
    jepa_weight: float,
    teacher_float_weight: float,
    jepa_proj: nn.Module | None,
    device: torch.device,
    grad_accum: int = 1,
    do_backward: bool = True,
    student_layer_idx: int = -1,
    teacher_layer_idx: int = -1,
    tail_tokens: int = 12,
    running_mean: RunningTargetMean | None = None,
    collect_embeddings: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
) -> dict[str, float]:
    """Run one online teacher-student micro-batch (frozen or floating teacher LoRA)."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    sol_mask = batch["sol_mask"].to(device)
    prompt_lens = batch["prompt_lens"]
    sol_lens = batch["sol_lens"]
    max_sol = int(sol_mask.shape[1])

    float_teacher = do_backward and teacher_float_weight > 0.0 and jepa_weight > 0.0
    need_teacher_hs = jepa_weight > 0.0

    # 1. Teacher forward pass (no_grad if frozen; with grad through LoRA if floating)
    ctx = torch.enable_grad() if float_teacher else torch.no_grad()
    with ctx:
        t_out = teacher_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=need_teacher_hs,
            use_cache=False,
        )
        t_ce_loss = compute_ce_loss(t_out.logits, labels) if float_teacher else t_out.logits.new_zeros(())

        # Extract detached Top-K teacher log-probs for student Reverse KL
        with torch.no_grad():
            t_sol_logits = extract_solution_logits(t_out.logits.detach(), prompt_lens, sol_lens, max_sol)
            t_log_probs = F.log_softmax(t_sol_logits.float(), dim=-1)
            topk_vals, topk_ids = torch.topk(t_log_probs, k=min(topk, t_log_probs.size(-1)), dim=-1)
            del t_sol_logits, t_log_probs

        t_target_raw: torch.Tensor | None = None
        if need_teacher_hs:
            t_h = (
                t_out.hidden_states[teacher_layer_idx]
                if teacher_layer_idx != -1
                else t_out.hidden_states[-1]
            )
            t_target_raw = extract_teacher_delta_target(t_h, prompt_lens, sol_lens, tail_tokens=tail_tokens)

    teacher_ce_val = float(t_ce_loss.item())
    # Free teacher logits graph immediately if not floating
    if not float_teacher:
        del t_out

    # 2. Student LM + Top-K KL forward & backward
    s_out = student_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    s_ce_loss = compute_ce_loss(s_out.logits, labels)
    if kd_alpha > 0.0:
        s_sol_logits = extract_solution_logits(s_out.logits, prompt_lens, sol_lens, max_sol)
        s_kl_loss = compute_topk_kl_loss(
            student_logits=s_sol_logits,
            topk_ids=topk_ids,
            topk_teacher_logprobs=topk_vals,
            mask=sol_mask,
            temperature=temperature,
            kl_type=kl_type,
        )
    else:
        s_kl_loss = s_ce_loss.new_zeros(())

    lm_kd_loss = (1.0 - kd_alpha) * s_ce_loss + kd_alpha * s_kl_loss
    metrics: dict[str, float] = {
        "teacher_ce_loss": teacher_ce_val,
        "ce_loss": float(s_ce_loss.item()),
        "kl_loss": float(s_kl_loss.item()),
        "jepa_loss": 0.0,
        "jepa_cos_sim": 0.0,
        "pred_embed_std": 0.0,
        "target_embed_std": 0.0,
    }
    total_val = float(lm_kd_loss.item())

    if do_backward:
        (lm_kd_loss / grad_accum).backward()
    del s_out, s_ce_loss, s_kl_loss, lm_kd_loss

    # 3. Student View-1 PLD + optional floating teacher co-adaptation
    if jepa_weight > 0.0:
        if jepa_proj is None or t_target_raw is None:
            raise ValueError("jepa_proj and teacher hidden states are required when jepa_weight > 0.")

        v1_ids = batch["v1_ids"].to(device)
        v1_mask = batch["v1_mask"].to(device)
        v1_last = batch["v1_last_idx"].to(device)
        row_idx = torch.arange(v1_ids.size(0), device=device)

        use_mid = student_layer_idx != -1
        if use_mid:
            v1_out = student_model.model(
                input_ids=v1_ids,
                attention_mask=v1_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            v1_h = v1_out.hidden_states[student_layer_idx]
        else:
            v1_out = student_model.model(input_ids=v1_ids, attention_mask=v1_mask, use_cache=False)
            v1_h = v1_out.last_hidden_state

        pred_emb = v1_h[row_idx, v1_last]
        proj_dtype = next(jepa_proj.parameters()).dtype
        pred_proj = jepa_proj(pred_emb.to(proj_dtype))

        if running_mean is not None:
            mu = running_mean.update_and_get(t_target_raw, update=do_backward)
            t_target_centered = t_target_raw - mu
        else:
            t_target_centered = t_target_raw

        # Student JEPA loss (stop-grad on teacher target)
        s_jepa_loss, jepa_metrics = compute_jepa_loss(pred_proj, t_target_centered)
        if do_backward:
            ((jepa_weight * s_jepa_loss) / grad_accum).backward()

        # Floating teacher loss: anchored by teacher CE + pulled gently toward student pred
        if float_teacher:
            t_cos = F.cosine_similarity(pred_proj.detach().float(), t_target_centered.float(), dim=-1)
            t_jepa_loss = (1.0 - t_cos).mean()
            t_total_loss = t_ce_loss + teacher_float_weight * t_jepa_loss
            (t_total_loss / grad_accum).backward()
            del t_out

        if collect_embeddings is not None:
            pred_buf, tgt_buf = collect_embeddings
            pred_buf.append(F.normalize(pred_proj.detach().float(), dim=-1).cpu())
            tgt_buf.append(F.normalize(t_target_centered.detach().float(), dim=-1).cpu())

        total_val += jepa_weight * float(s_jepa_loss.item())
        metrics["jepa_loss"] = float(s_jepa_loss.item())
        metrics["jepa_cos_sim"] = jepa_metrics["jepa_cos_sim"]
        metrics["pred_embed_std"] = jepa_metrics["pred_embed_std"]
        metrics["target_embed_std"] = jepa_metrics["target_embed_std"]

    metrics["total_loss"] = total_val
    return metrics


def load_online_teacher(model_id: str, load_in_4bit: bool, device: torch.device, dtype: torch.dtype):
    if load_in_4bit and device.type == "cuda":
        cfg = AutoConfig.from_pretrained(model_id)
        if getattr(cfg, "quantization_config", None) is not None:
            return AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype=dtype)
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        return AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_cfg, device_map="auto", dtype=dtype
        )
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)


def train_online(cfg: dict) -> dict:
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    student_path = cfg["student_init_path"]
    teacher_path = cfg["teacher_model_path"]
    tokenizer = AutoTokenizer.from_pretrained(student_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    student = AutoModelForCausalLM.from_pretrained(student_path, dtype=dtype).to(device)
    if cfg.get("gradient_checkpointing", False):
        student.gradient_checkpointing_enable()
        student.config.use_cache = False

    teacher = load_online_teacher(
        teacher_path, load_in_4bit=bool(cfg.get("teacher_load_in_4bit", True)), device=device, dtype=dtype
    )
    teacher.config.use_cache = False

    jepa_weight = float(cfg.get("jepa_weight", 0.5))
    teacher_float_weight = float(cfg.get("teacher_float_weight", 0.0))
    student_layer_idx = resolve_layer_index(
        int(student.config.num_hidden_layers), cfg.get("jepa_student_layer_idx", 0.78)
    )
    teacher_layer_idx = resolve_layer_index(
        int(teacher.config.num_hidden_layers), cfg.get("jepa_teacher_layer_idx", 0.78)
    )

    teacher_lora_params: list[nn.Parameter] = []
    if teacher_float_weight > 0.0 and jepa_weight > 0.0:
        lora_start = resolve_layer_index(
            int(teacher.config.num_hidden_layers), cfg.get("teacher_lora_start_depth", 0.5)
        )
        teacher_lora_params = inject_teacher_lora(
            teacher,
            target_modules=tuple(cfg.get("teacher_lora_modules", ["q_proj", "v_proj"])),
            start_layer_idx=lora_start,
            r=int(cfg.get("teacher_lora_r", 8)),
            alpha=float(cfg.get("teacher_lora_alpha", 16.0)),
            dtype=dtype,
        )
        teacher.train()
    else:
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.eval()

    jepa_proj = (
        build_jepa_projection(
            int(student.config.hidden_size), int(teacher.config.hidden_size), device=device, dtype=dtype
        )
        if jepa_weight > 0.0
        else None
    )

    # Load and deterministically split math dataset
    all_examples = load_math_dataset(
        str(cfg.get("dataset", "gsm8k")),
        split="train",
        max_samples=cfg.get("max_samples", None),
        seed=int(cfg.get("seed", 42)),
    )
    rng = random.Random(int(cfg.get("seed", 42)))
    idxs = list(range(len(all_examples)))
    rng.shuffle(idxs)
    val_count = max(1, int(round(len(idxs) * float(cfg.get("val_fraction", 0.05)))))
    val_examples = [all_examples[i] for i in sorted(idxs[:val_count])]
    train_examples = [all_examples[i] for i in sorted(idxs[val_count:])]

    max_seq_len = int(cfg.get("max_seq_len", 512))
    train_ds = OnlineMathDataset(train_examples, tokenizer, max_seq_len=max_seq_len)
    val_ds = OnlineMathDataset(val_examples, tokenizer, max_seq_len=max_seq_len)

    num_pred = int(cfg.get("num_pred_tokens", 2))
    pred_token_ids = select_pred_token_ids(tokenizer, num_pred)
    collate_fn = make_online_collate_fn(tokenizer.pad_token_id, pred_token_ids)

    batch_size = int(cfg.get("batch_size", 2))
    grad_accum = int(cfg.get("grad_accum_steps", 8))
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)

    student_params = list(student.parameters()) + (list(jepa_proj.parameters()) if jepa_proj is not None else [])
    lr = float(cfg.get("learning_rate", 5e-5))
    teacher_lr = float(cfg.get("teacher_learning_rate", 2e-5))
    weight_decay = float(cfg.get("weight_decay", 0.01))

    param_groups = [{"params": student_params, "lr": lr}]
    if teacher_lora_params:
        param_groups.append({"params": teacher_lora_params, "lr": teacher_lr})
    if bool(cfg.get("use_8bit_adam", True)) and torch.cuda.is_available():
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(param_groups, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

    epochs = int(cfg.get("epochs", 3))
    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(total_opt_steps * float(cfg.get("warmup_ratio", 0.05))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    running_mean = RunningTargetMean(momentum=float(cfg.get("ema_mean_momentum", 0.99)))

    kd_alpha = float(cfg.get("kd_alpha", 0.5))
    temperature = float(cfg.get("temperature", 2.0))
    kl_type = str(cfg.get("kl_type", "reverse"))
    topk = int(cfg.get("topk", 64))
    tail_tokens = int(cfg.get("tail_tokens", 12))

    metrics_path = output_dir / "metrics.jsonl"
    best_val_ce = float("inf")
    global_step = 0
    start_time = time.time()
    all_trainable = student_params + teacher_lora_params

    print(
        f"Online Training {cfg.get('run_name', output_dir.name)} | "
        f"teacher={teacher_path} (layer={teacher_layer_idx}, float_w={teacher_float_weight}, lora_params={sum(p.numel() for p in teacher_lora_params)}) | "
        f"student={student_path} (layer={student_layer_idx}) | train={len(train_ds)} val={len(val_ds)}"
    )

    for epoch in range(1, epochs + 1):
        student.train()
        if jepa_proj is not None:
            jepa_proj.train()
        optimizer.zero_grad(set_to_none=True)
        accum_metrics: dict[str, float] = {}
        accum_pred_embs: list[torch.Tensor] = []
        accum_tgt_embs: list[torch.Tensor] = []
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            m = compute_online_step(
                student_model=student,
                teacher_model=teacher,
                batch=batch,
                kd_alpha=kd_alpha,
                temperature=temperature,
                kl_type=kl_type,
                topk=topk,
                jepa_weight=jepa_weight,
                teacher_float_weight=teacher_float_weight,
                jepa_proj=jepa_proj,
                device=device,
                grad_accum=grad_accum,
                do_backward=True,
                student_layer_idx=student_layer_idx,
                teacher_layer_idx=teacher_layer_idx,
                tail_tokens=tail_tokens,
                running_mean=running_mean,
                collect_embeddings=(accum_pred_embs, accum_tgt_embs),
            )
            for k, v in m.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v
            accum_count += 1

            is_update = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            if is_update:
                torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_m = {k: v / accum_count for k, v in accum_metrics.items()}
                avg_m["pred_off_diag_sim"] = compute_off_diag_cos_sim(accum_pred_embs)
                avg_m["teacher_off_diag_sim"] = compute_off_diag_cos_sim(accum_tgt_embs)
                vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                row = {
                    "type": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "lr": scheduler.get_last_lr()[0],
                    "peak_vram_gb": round(vram_gb, 3),
                    "elapsed_s": round(time.time() - start_time, 1),
                    **{k: round(v, 5) for k, v in avg_m.items()},
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")

                if global_step == 1 or global_step % int(cfg.get("log_every", 50)) == 0:
                    print(
                        f"[ep {epoch} step {global_step}/{total_opt_steps}] "
                        f"ce={avg_m['ce_loss']:.4f} kl={avg_m['kl_loss']:.4f} "
                        f"t_ce={avg_m['teacher_ce_loss']:.4f} jepa={avg_m['jepa_loss']:.4f} "
                        f"pos={avg_m['jepa_cos_sim']:.3f} pred_off={avg_m['pred_off_diag_sim']:.3f} "
                        f"tgt_off={avg_m['teacher_off_diag_sim']:.3f} vram={vram_gb:.2f}GB"
                    )
                accum_metrics, accum_pred_embs, accum_tgt_embs, accum_count = {}, [], [], 0

        # Validation
        student.eval()
        teacher.eval()
        if jepa_proj is not None:
            jepa_proj.eval()
        val_sums: dict[str, float] = {}
        val_pred, val_tgt = [], []
        val_cnt = 0
        with torch.no_grad():
            for batch in val_loader:
                vm = compute_online_step(
                    student_model=student,
                    teacher_model=teacher,
                    batch=batch,
                    kd_alpha=kd_alpha,
                    temperature=temperature,
                    kl_type=kl_type,
                    topk=topk,
                    jepa_weight=jepa_weight,
                    teacher_float_weight=0.0,
                    jepa_proj=jepa_proj,
                    device=device,
                    do_backward=False,
                    student_layer_idx=student_layer_idx,
                    teacher_layer_idx=teacher_layer_idx,
                    tail_tokens=tail_tokens,
                    running_mean=running_mean,
                    collect_embeddings=(val_pred, val_tgt),
                )
                for k, v in vm.items():
                    val_sums[k] = val_sums.get(k, 0.0) + v
                val_cnt += 1
        if teacher_lora_params:
            teacher.train()
        val_m = {k: v / max(1, val_cnt) for k, v in val_sums.items()}
        val_m["pred_off_diag_sim"] = compute_off_diag_cos_sim(val_pred)
        val_m["teacher_off_diag_sim"] = compute_off_diag_cos_sim(val_tgt)
        val_row = {"type": "val", "epoch": epoch, "step": global_step, **{k: round(v, 5) for k, v in val_m.items()}}
        with metrics_path.open("a") as f:
            f.write(json.dumps(val_row) + "\n")
        print(
            f"--> [VAL ep {epoch}] ce={val_m['ce_loss']:.4f} kl={val_m['kl_loss']:.4f} "
            f"jepa={val_m['jepa_loss']:.4f} pos={val_m['jepa_cos_sim']:.3f} "
            f"pred_off={val_m['pred_off_diag_sim']:.3f} tgt_off={val_m['teacher_off_diag_sim']:.3f}"
        )

        if val_m["ce_loss"] < best_val_ce:
            best_val_ce = val_m["ce_loss"]
            best_dir = output_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            (best_dir / "pred_token_ids.json").write_text(json.dumps(pred_token_ids))

    last_dir = output_dir / "last"
    last_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(last_dir)
    tokenizer.save_pretrained(last_dir)
    (last_dir / "pred_token_ids.json").write_text(json.dumps(pred_token_ids))

    summary = {
        "run_name": cfg.get("run_name", output_dir.name),
        "best_val_ce": round(best_val_ce, 5),
        "total_steps": global_step,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0, 3),
        "elapsed_s": round(time.time() - start_time, 1),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Online co-adapting teacher-student KD & PLD trainer.")
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    train_online(yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()
