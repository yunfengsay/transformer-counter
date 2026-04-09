"""
=============================================================
  数数 Transformer — 训练脚本

  用法:
    1. 先运行 python generate_data.py
    2. 再运行 python train.py

  训练日志会实时打印, 模型自动保存到 checkpoints/
=============================================================
"""
import json
import time
import math
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import (
    CountingTransformer, ModelConfig, CountingDataset,
    encode_prompt, decode_tokens, tokens_to_numbers,
    PAD_ID, BOS_ID, EOS_ID, SEP_ID,
)


# ═══════════════════════════════════════════════════════════
#  Cosine Annealing with Warmup
# ═══════════════════════════════════════════════════════════

class CosineWarmupScheduler:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 lr_min: float = 1e-5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_min = lr_min
        self.base_lr = optimizer.param_groups[0]["lr"]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            lr = self.base_lr * self.step_count / self.warmup_steps
        else:
            progress = (self.step_count - self.warmup_steps) / \
                       max(1, self.total_steps - self.warmup_steps)
            lr = self.lr_min + 0.5 * (self.base_lr - self.lr_min) * \
                 (1.0 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def state_dict(self):
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "lr_min": self.lr_min,
            "base_lr": self.base_lr,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state):
        self.warmup_steps = state["warmup_steps"]
        self.total_steps = state["total_steps"]
        self.lr_min = state["lr_min"]
        self.base_lr = state["base_lr"]
        self.step_count = state["step_count"]


# ═══════════════════════════════════════════════════════════
#  设备选择 (CUDA / MPS / CPU)
# ═══════════════════════════════════════════════════════════

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ═══════════════════════════════════════════════════════════
#  参数固定化 (Freezing)
#
#  freeze_spec 语法 (逗号分隔, 多个可叠加):
#    none                — 不冻结 (默认)
#    all                 — 冻结全部参数
#    emb                 — 冻结 token embedding (与 lm_head 共享, 一并冻结)
#    out_norm            — 冻结输出层 RMSNorm
#    layers              — 冻结全部 Transformer 层
#    layer:N             — 冻结第 N 层 (0-indexed)
#    layers:0-3          — 冻结第 0..3 层 (闭区间)
#    all_but_head        — 冻结除 lm_head/out_norm 之外的全部参数
#                          (lm_head 与 emb 共享, 故这种模式下相当于只训 out_norm)
# ═══════════════════════════════════════════════════════════

def apply_freeze(model: nn.Module, freeze_spec: str) -> dict:
    """根据 spec 设置 requires_grad. 返回统计信息."""
    # 默认所有可训
    for p in model.parameters():
        p.requires_grad_(True)

    spec = (freeze_spec or "none").strip().lower()
    if spec in ("", "none"):
        return _freeze_stats(model, "none")

    n_layers = len(model.layers)

    def freeze_module(mod: nn.Module):
        for p in mod.parameters():
            p.requires_grad_(False)

    for raw in spec.split(","):
        token = raw.strip()
        if not token or token == "none":
            continue

        if token == "all":
            for p in model.parameters():
                p.requires_grad_(False)

        elif token == "emb":
            freeze_module(model.tok_emb)  # 与 lm_head 共享, 一起冻

        elif token == "out_norm":
            freeze_module(model.out_norm)

        elif token == "layers":
            for layer in model.layers:
                freeze_module(layer)

        elif token.startswith("layer:"):
            idx = int(token.split(":", 1)[1])
            if not (0 <= idx < n_layers):
                raise ValueError(f"layer index {idx} 越界 (共 {n_layers} 层)")
            freeze_module(model.layers[idx])

        elif token.startswith("layers:"):
            rng = token.split(":", 1)[1]
            if "-" in rng:
                a, b = rng.split("-", 1)
                start, end = int(a), int(b)
            else:
                start = end = int(rng)
            for i in range(start, end + 1):
                if 0 <= i < n_layers:
                    freeze_module(model.layers[i])

        elif token == "all_but_head":
            for p in model.parameters():
                p.requires_grad_(False)
            for p in model.lm_head.parameters():
                p.requires_grad_(True)
            for p in model.out_norm.parameters():
                p.requires_grad_(True)

        else:
            raise ValueError(f"未知的 freeze 选项: {token!r}")

    return _freeze_stats(model, spec)


def _freeze_stats(model: nn.Module, spec: str) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "spec": spec,
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


# ═══════════════════════════════════════════════════════════
#  验证: 在几个特定数字上测试生成效果
# ═══════════════════════════════════════════════════════════

def validate_generation(model, device, test_numbers=None):
    """用几个数字测试模型的生成能力, 返回正确率"""
    if test_numbers is None:
        test_numbers = [0, 7, 42, 99, 100, 456, 999, 1000, 3654, 9995, 9999]

    model.eval()
    correct = 0
    total = len(test_numbers)

    for n in test_numbers:
        prompt = encode_prompt(n)
        generated = model.generate(prompt, max_new_tokens=200)
        numbers = tokens_to_numbers(generated)
        expected = list(range(n, n + 11))

        if numbers == expected:
            correct += 1

    model.train()
    return correct / total


def validate_loss(model, val_loader, device):
    """计算验证集 loss"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for input_ids, target_ids in val_loader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            _, loss = model(input_ids, target_ids)
            # 计算非 padding token 数
            n_tokens = (target_ids != PAD_ID).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

    model.train()
    return total_loss / max(total_tokens, 1)


# ═══════════════════════════════════════════════════════════
#  训练主循环
# ═══════════════════════════════════════════════════════════

def train(args):
    device = pick_device()
    print(f"\n{'=' * 60}")
    print(f"  数数 Transformer — 开始训练")
    print(f"  Device: {device}")
    print(f"{'=' * 60}\n")

    # ── 加载数据 ──
    with open(f"{args.data_dir}/train.json") as f:
        train_seqs = json.load(f)
    with open(f"{args.data_dir}/val.json") as f:
        val_seqs = json.load(f)

    train_dataset = CountingDataset(train_seqs, max_len=args.max_seq_len)
    val_dataset   = CountingDataset(val_seqs,   max_len=args.max_seq_len)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    print(f"  训练样本: {len(train_dataset):,}  |  验证样本: {len(val_dataset):,}")
    print(f"  Batch Size: {args.batch_size}  |  Max Seq Len: {args.max_seq_len}")

    # ── 加载 checkpoint (如果指定 --resume) ──
    resume_ckpt = None
    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
        print(f"  📦 Resume: 加载 {ckpt_path}")
        resume_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        # 用 ckpt 的 config 覆盖, 保证结构一致
        config = resume_ckpt["config"]
    else:
        config = ModelConfig(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            max_seq_len=args.max_seq_len,
        )

    # ── 模型 ──
    model = CountingTransformer(config).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state_dict"])
    print(f"  模型参数: {model.num_params:,}")
    print(f"  结构: d={config.d_model}, h={config.n_heads}, "
          f"L={config.n_layers}, ff={config.d_ff}")

    # ── 参数固定化 ──
    fz = apply_freeze(model, args.freeze)
    if fz["frozen"] > 0:
        print(f"  🔒 Freeze [{fz['spec']}]: "
              f"trainable {fz['trainable']:,} / {fz['total']:,} "
              f"(冻结 {fz['frozen']:,}, {fz['frozen']/fz['total']:.1%})")
    else:
        print(f"  Freeze: none (全部参数可训练)")

    # ── 优化器 & 学习率调度 ──
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("没有可训练的参数 — 检查 --freeze 设置")
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr,
        betas=(0.9, 0.98), weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = min(total_steps // 10, 500)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)

    print(f"  总训练步数: {total_steps:,}  |  Warmup: {warmup_steps}")

    # ── 检查点目录 ──
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)

    # ── 训练循环初始状态 ──
    best_val_loss = float("inf")
    best_gen_acc = 0.0
    global_step = 0
    start_epoch = 1
    log_interval = max(1, len(train_loader) // 5)  # 每 epoch 打印 ~5 次

    # ── 恢复优化器/调度器/计数器 ──
    if resume_ckpt is not None:
        if args.reset_optimizer:
            print(f"  ⚠️  --reset_optimizer: 不恢复 optimizer / scheduler / 计数器")
        else:
            if "optimizer_state_dict" in resume_ckpt:
                try:
                    optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                except ValueError as e:
                    print(f"  ⚠️  optimizer state 不兼容 (可能因 freeze 改变), 跳过: {e}")
            # 注意: 不恢复 scheduler 状态. resume 时使用全新的 cosine schedule
            # (覆盖新的 --epochs 范围), 这样持续训练时 LR 行为是干净可预期的.
            start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
            global_step = int(resume_ckpt.get("global_step", 0))
            best_val_loss = float(resume_ckpt.get("best_val_loss",
                                                  resume_ckpt.get("val_loss", float("inf"))))
            best_gen_acc = float(resume_ckpt.get("best_gen_acc",
                                                 resume_ckpt.get("gen_acc", 0.0)))
            print(f"  ▶️  从 epoch {start_epoch} 继续 "
                  f"(global_step={global_step}, best_val_loss={best_val_loss:.4f}, "
                  f"best_gen_acc={best_gen_acc:.1%})")

    print(f"\n{'─' * 60}")
    print(f"  {'Epoch':>5} | {'Step':>7} | {'Train Loss':>10} | "
          f"{'Val Loss':>10} | {'Gen Acc':>8} | {'LR':>10} | {'Time':>6}")
    print(f"{'─' * 60}")

    end_epoch = start_epoch + args.epochs - 1 if args.resume else args.epochs
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        epoch_start = time.time()

        for batch_idx, (input_ids, target_ids) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            _, loss = model(input_ids, target_ids)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            lr = scheduler.step()

            n_tokens = (target_ids != PAD_ID).sum().item()
            epoch_loss += loss.item() * n_tokens
            epoch_tokens += n_tokens
            global_step += 1

            # 每隔一段打印训练 loss
            if (batch_idx + 1) % log_interval == 0:
                avg = epoch_loss / max(epoch_tokens, 1)
                print(f"  {epoch:>5} | {global_step:>7} | {avg:>10.4f} | "
                      f"{'...':>10} | {'...':>8} | {lr:>10.2e} | "
                      f"{time.time() - epoch_start:>5.1f}s", flush=True)

        # ── Epoch 结束: 验证 ──
        avg_train_loss = epoch_loss / max(epoch_tokens, 1)
        val_loss = validate_loss(model, val_loader, device)
        gen_acc = validate_generation(model, device)
        elapsed = time.time() - epoch_start

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            improved += " ★loss"
        if gen_acc > best_gen_acc:
            best_gen_acc = gen_acc
            improved += " ★gen"

        print(f"  {epoch:>5} | {global_step:>7} | {avg_train_loss:>10.4f} | "
              f"{val_loss:>10.4f} | {gen_acc:>7.1%} | {lr:>10.2e} | "
              f"{elapsed:>5.1f}s{improved}")

        # ── 保存检查点 ──
        def _ckpt_payload():
            return {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": config,
                "val_loss": val_loss,
                "gen_acc": gen_acc,
                "best_val_loss": best_val_loss,
                "best_gen_acc": best_gen_acc,
                "freeze_spec": args.freeze,
            }

        # 每 5 epoch 或生成准确率提升时保存 epoch 快照
        if gen_acc >= best_gen_acc or epoch % 5 == 0 or epoch == end_epoch:
            ckpt_path = ckpt_dir / f"model_epoch{epoch:03d}_acc{gen_acc:.2f}.pt"
            torch.save(_ckpt_payload(), ckpt_path)

        # 始终保存 best 模型
        if gen_acc >= best_gen_acc:
            best_path = ckpt_dir / "best_model.pt"
            torch.save(_ckpt_payload(), best_path)

        # 始终更新 last 检查点 (方便 --resume checkpoints/last.pt)
        last_path = ckpt_dir / "last.pt"
        torch.save(_ckpt_payload(), last_path)

        # 提前停止: 连续生成准确率 100% 且 loss 很低
        if gen_acc >= 1.0 and val_loss < 0.001:
            print(f"\n  🎉 生成准确率 100%, 验证 loss < 0.001, 提前结束!")
            break

    print(f"\n{'=' * 60}")
    print(f"  训练完成!")
    print(f"  最佳验证 Loss: {best_val_loss:.4f}")
    print(f"  最佳生成准确率: {best_gen_acc:.1%}")
    print(f"  模型已保存到: {ckpt_dir}/best_model.pt")
    print(f"{'=' * 60}")

    # ── 训练结束后做一次详细的生成测试 ──
    print(f"\n{'─' * 60}")
    print(f"  训练完成后生成测试 (训练域内)")
    print(f"{'─' * 60}")

    test_nums = [0, 5, 42, 99, 100, 555, 999, 1000, 2468, 5555, 9995, 9999]
    model.eval()
    for n in test_nums:
        prompt = encode_prompt(n)
        generated = model.generate(prompt, max_new_tokens=200)
        numbers = tokens_to_numbers(generated)
        expected = list(range(n, n + 11))
        ok = "✓" if numbers == expected else "✗"
        print(f"  {ok} {n:>5} → {numbers}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练数数 Transformer")

    # 数据
    parser.add_argument("--data_dir",    type=str,   default="data")
    parser.add_argument("--max_seq_len", type=int,   default=128)

    # 模型
    parser.add_argument("--d_model",  type=int,   default=128)
    parser.add_argument("--n_heads",  type=int,   default=4)
    parser.add_argument("--n_layers", type=int,   default=6)
    parser.add_argument("--d_ff",     type=int,   default=512)
    parser.add_argument("--dropout",  type=float, default=0.1)

    # 训练
    parser.add_argument("--epochs",       type=int,   default=40)
    parser.add_argument("--batch_size",   type=int,   default=128)
    parser.add_argument("--lr",           type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--ckpt_dir",     type=str,   default="checkpoints")

    # 持续训练 (resume)
    parser.add_argument("--resume", type=str, default=None,
                        help="从指定 checkpoint 继续训练 (例: checkpoints/last.pt)")
    parser.add_argument("--reset_optimizer", action="store_true",
                        help="resume 时不恢复 optimizer/scheduler/计数器, 只加载模型权重")

    # 参数固定化 (freeze)
    parser.add_argument("--freeze", type=str, default="none",
                        help="冻结哪些参数 (逗号分隔). 可选: none, all, emb, out_norm, "
                             "layers, layer:N, layers:A-B, all_but_head. "
                             "示例: --freeze emb,layers:0-3")

    args = parser.parse_args()
    train(args)
