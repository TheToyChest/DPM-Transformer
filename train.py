import argparse
import csv
from dataclasses import asdict
import datetime
import math
import os
import random
import time

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from model import DPMConfig, DPMTransformer, fused_dpl_loss, generate_text

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

SCALE_PRESETS = {
    "15l":      dict(num_layers=15, embed_dim=256, num_heads=4, ffn_dim=1024, batch_size=16, steps=125000),
    "45l":      dict(num_layers=45, embed_dim=256, num_heads=4, ffn_dim=1024, batch_size=16, steps=125000),
    "12l_wide": dict(num_layers=12, embed_dim=512, num_heads=8, ffn_dim=2048, batch_size=64, steps=31250),
}


def get_batch(data: np.memmap, batch_size: int, seq_len: int, device: torch.device):
    ix = np.random.randint(0, len(data) - seq_len - 1, size=(batch_size,))
    idx = ix[:, None] + np.arange(seq_len)
    x = torch.from_numpy(data[idx].astype(np.int64)).to(device, non_blocking=True)
    y = torch.from_numpy(data[idx + 1].astype(np.int64)).to(device, non_blocking=True)
    return x, y


def compute_loss(model, logits, targets, cfg: DPMConfig) -> torch.Tensor:
    if cfg.loss_mode == "dpm":
        base = model._orig_mod if hasattr(model, "_orig_mod") else model
        return fused_dpl_loss(
            logits, targets,
            poly_a=base.loss_poly_a,
            poly_b=base.loss_poly_b,
            loss_bias=base.loss_bias,
            z_loss=cfg.z_loss,
            loss_floor=cfg.loss_floor,
            logits_clamp=cfg.logits_clamp,
        )
    return F.cross_entropy(logits.float().view(-1, cfg.vocab_size), targets.view(-1))


@torch.no_grad()
def evaluate(model, val_data, cfg: DPMConfig, batch_size: int, device: torch.device, eval_iters: int = 50):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    anisotropy_vals = []

    for _ in range(eval_iters):
        x, y = get_batch(val_data, batch_size, cfg.seq_len, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, final_hidden = model(x)
            loss = compute_loss(model, logits, y, cfg)

        total_loss += loss.item()
        total_correct += (torch.argmax(logits, dim=-1) == y).sum().item()
        total_tokens += y.numel()

        flat = F.normalize(final_hidden.float().view(-1, final_hidden.size(-1)), p=2, dim=-1)
        anisotropy_vals.append((flat * torch.roll(flat, shifts=1, dims=0)).sum(dim=-1).mean())

    model.train()
    return (
        total_loss / eval_iters,
        (total_correct / total_tokens) * 100.0,
        torch.stack(anisotropy_vals).mean().item(),
    )


def print_dpm_profile(model, step: int):
    base = model._orig_mod if hasattr(model, "_orig_mod") else model
    cfg = base.cfg
    print(f"\n--- DPM Parameter Profile (Step {step}) ---")
    if cfg.attn_mode == "dpm":
        for i, layer in enumerate(base.layers):
            a = F.softplus(layer.attn.poly_a).item()
            b = F.softplus(layer.attn.poly_b).item()
            shift = layer.attn.score_bias.item()
            sparsity = layer.attn.last_sparsity.item()
            print(f"Layer {i:2d} | a: {a:.4f} | b: {b:.4f} | Sparsity: {sparsity:5.1f}% | Shift: {shift:+.4f}")
    if cfg.loss_mode == "dpm":
        la = F.softplus(base.loss_poly_a).item()
        lb = F.softplus(base.loss_poly_b).item()
        lshift = base.loss_bias.item()
        print(f"DPL Head | a: {la:.4f} | b: {lb:.4f} | Shift: {lshift:+.4f}\n")


def save_checkpoint(model, optimizer, scheduler, step: int, val_loss: float, cfg: DPMConfig, path: str):
    base = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "step": step,
            "val_loss": val_loss,
            "config": asdict(cfg),
            "model_state_dict": base.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )
    print(f"[CHECKPOINT] Saved to {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Train DPM or Pre-LN Softmax Transformer on OpenWebText.")
    p.add_argument("--scale", choices=SCALE_PRESETS.keys(), default="12l_wide")
    p.add_argument("--attn", choices=["dpm", "softmax"], default="dpm")
    p.add_argument("--loss", choices=["dpm", "softmax"], default="dpm")
    p.add_argument("--seed", type=int, default=999)
    p.add_argument("--attn_dropout", type=float, default=None, help="Defaults to 0.0 for DPM attn, 0.1 for Softmax attn.")
    p.add_argument("--data_dir", type=str, default="./data", help="Directory containing owt_train.bin and owt_val.bin.")
    p.add_argument("--out_dir", type=str, default="./checkpoints")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.04)
    p.add_argument("--eval_interval", type=int, default=1000)
    p.add_argument("--profile_interval", type=int, default=10000)
    p.add_argument("--no_compile", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    preset = SCALE_PRESETS[args.scale]
    attn_dropout = args.attn_dropout if args.attn_dropout is not None else (0.0 if args.attn == "dpm" else 0.1)

    enc = tiktoken.get_encoding("gpt2")
    cfg = DPMConfig(
        vocab_size=enc.n_vocab,
        embed_dim=preset["embed_dim"],
        num_layers=preset["num_layers"],
        num_heads=preset["num_heads"],
        ffn_dim=preset["ffn_dim"],
        attn_mode=args.attn,
        loss_mode=args.loss,
        attn_dropout=attn_dropout,
    )

    train_data = np.memmap(os.path.join(args.data_dir, "owt_train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "owt_val.bin"), dtype=np.uint16, mode="r")

    model = DPMTransformer(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] {args.scale} | attn={args.attn} | loss={args.loss} | seed={args.seed} | params={total_params:,}")

    if not args.no_compile and device.type == "cuda":
        model = torch.compile(model, mode="default")

    # Parameter groups: 0.0 weight decay on norms, biases, and DPM polynomial scalars
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "poly" in name or p.ndim < 2:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        fused=(device.type == "cuda"),
    )

    total_steps = preset["steps"]
    batch_size = preset["batch_size"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.05,
        anneal_strategy="cos",
        div_factor=5.0,
        final_div_factor=10.0,
    )

    run_name = f"dpm_{args.scale}_attn-{args.attn}_loss-{args.loss}_seed{args.seed}"
    metrics_path = os.path.join(args.out_dir, f"{run_name}_metrics.csv")
    with open(metrics_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "val_loss", "val_ppl", "val_acc", "anisotropy"])

    start_time = time.time()
    val_loss = float("inf")

    for step in range(total_steps):
        x, y = get_batch(train_data, batch_size, cfg.seq_len, device)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(x)
            loss = compute_loss(model, logits, y, cfg)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if step % args.eval_interval == 0 or step == total_steps - 1:
            val_loss, val_acc, aniso = evaluate(model, val_data, cfg, batch_size, device)
            val_ppl = math.exp(min(val_loss, 20.0))
            elapsed = str(datetime.timedelta(seconds=int(time.time() - start_time)))
            print(
                f"Step {step:6d}/{total_steps} | LR: {optimizer.param_groups[0]['lr']:.5f} | "
                f"Train: {loss.item():.4f} | Val Loss: {val_loss:.4f} (PPL {val_ppl:.2f}) | "
                f"Acc: {val_acc:.2f}% | Aniso: {aniso:.3f} | Elapsed: {elapsed}"
            )
            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow([step, f"{val_loss:.4f}", f"{val_ppl:.2f}", f"{val_acc:.2f}", f"{aniso:.4f}"])

        if step > 0 and step % args.profile_interval == 0:
            print_dpm_profile(model, step)
            print(f"[SAMPLE] {generate_text(model, enc)}\n")

    print_dpm_profile(model, total_steps)
    ckpt_path = os.path.join(args.out_dir, f"{run_name}_final.pt")
    save_checkpoint(model, optimizer, scheduler, total_steps, val_loss, cfg, ckpt_path)


if __name__ == "__main__":
    main()