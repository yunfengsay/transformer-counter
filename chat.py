"""
=============================================================
  数数 Transformer — 流式推理 CLI

  加载训练好的 checkpoint, 接受用户输入的数字, 流式打印生成结果.

  用法:
    uv run python chat.py
    uv run python chat.py --ckpt checkpoints/best_model.pt
    uv run python chat.py --temperature 0.0 --max_tokens 200
=============================================================
"""
import argparse
import sys
import time
import torch
import torch.nn.functional as F

from model import (
    CountingTransformer,
    encode_prompt, decode_tokens,
    PAD_ID, BOS_ID, EOS_ID, SEP_ID, DIGIT_OFFSET,
)


# ═══════════════════════════════════════════════════════════
#  设备 & 加载
# ═══════════════════════════════════════════════════════════

def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = CountingTransformer(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    epoch = ckpt.get("epoch", "?")
    gen_acc = ckpt.get("gen_acc", "?")
    val_loss = ckpt.get("val_loss", "?")
    if isinstance(gen_acc, float):
        gen_acc = f"{gen_acc:.1%}"
    if isinstance(val_loss, float):
        val_loss = f"{val_loss:.4f}"

    print(f"  ✓ 加载: {ckpt_path}")
    print(f"    epoch={epoch}  val_loss={val_loss}  gen_acc={gen_acc}")
    print(f"    参数量: {model.num_params:,}  device: {device}")
    return model


# ═══════════════════════════════════════════════════════════
#  Token → 可读字符 (用于流式输出)
# ═══════════════════════════════════════════════════════════

def token_to_str(token_id: int) -> str:
    """单个 token id 转成展示用字符. 控制 token 返回空串."""
    if token_id in (PAD_ID, BOS_ID, EOS_ID):
        return ""
    if token_id == SEP_ID:
        return ">"
    if DIGIT_OFFSET <= token_id < DIGIT_OFFSET + 10:
        return str(token_id - DIGIT_OFFSET)
    return f"<{token_id}>"


# ═══════════════════════════════════════════════════════════
#  流式生成
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def stream_generate(model, prompt_ids: list[int], device: torch.device,
                    max_new_tokens: int = 200, temperature: float = 0.0,
                    delay: float = 0.0):
    """
    自回归 + 流式输出. 每生成一个 token 立即 yield 出可读字符.
    用 yield 而非直接 print, 调用方决定如何展示.
    """
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits, _ = model(tokens)
        next_logits = logits[:, -1, :]

        if temperature <= 0:
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1)

        tid = int(next_token.item())
        tokens = torch.cat([tokens, next_token], dim=1)

        if tid == EOS_ID:
            return

        ch = token_to_str(tid)
        if ch:
            yield ch
            if delay > 0:
                time.sleep(delay)


# ═══════════════════════════════════════════════════════════
#  REPL
# ═══════════════════════════════════════════════════════════

BANNER = """
═══════════════════════════════════════════════════════════
  数数 Transformer — 流式推理 CLI
  输入一个数字, 模型会往后数, 边生成边显示
  命令: :q 退出  |  :t <float> 设置温度  |  :n <int> 设置最大 token
═══════════════════════════════════════════════════════════
"""


def repl(model, device: torch.device, temperature: float, max_tokens: int,
         delay: float):
    print(BANNER)
    print(f"  当前设置: temperature={temperature}  max_tokens={max_tokens}  "
          f"delay={delay}s\n")

    while True:
        try:
            line = input("  >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  bye")
            return

        if not line:
            continue

        # 命令
        if line in (":q", ":quit", "q", "quit", "exit"):
            print("  bye")
            return
        if line.startswith(":t "):
            try:
                temperature = float(line[3:].strip())
                print(f"  temperature -> {temperature}\n")
            except ValueError:
                print("  用法: :t 0.8\n")
            continue
        if line.startswith(":n "):
            try:
                max_tokens = int(line[3:].strip())
                print(f"  max_tokens -> {max_tokens}\n")
            except ValueError:
                print("  用法: :n 300\n")
            continue

        if not line.lstrip("-").isdigit() or line.startswith("-"):
            print("  请输入一个非负整数 (或 :q 退出)\n")
            continue

        num = int(line)
        prompt_ids = encode_prompt(num)

        # 先打印 prompt 的可读形式
        prompt_str = "".join(token_to_str(t) for t in prompt_ids)
        sys.stdout.write(f"  ← {prompt_str}")
        sys.stdout.flush()

        t0 = time.time()
        n_chars = 0
        for ch in stream_generate(
            model, prompt_ids, device,
            max_new_tokens=max_tokens,
            temperature=temperature,
            delay=delay,
        ):
            sys.stdout.write(ch)
            sys.stdout.flush()
            n_chars += 1

        elapsed = time.time() - t0
        rate = n_chars / elapsed if elapsed > 0 else 0
        sys.stdout.write(f"\n      ({n_chars} chars, {elapsed*1000:.0f}ms, "
                         f"{rate:.0f} ch/s)\n\n")


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="数数 Transformer 流式推理 CLI")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_model.pt",
                        help="模型检查点路径 (默认: checkpoints/best_model.pt)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="采样温度. 0=greedy, >0=sampling")
    parser.add_argument("--max_tokens", type=int, default=200,
                        help="最大生成 token 数")
    parser.add_argument("--delay", type=float, default=0.02,
                        help="每个 token 之间的延迟 (秒). 0=不延迟")
    parser.add_argument("--prompt", type=int, default=None,
                        help="非交互模式: 直接对该数字流式生成一次后退出")
    args = parser.parse_args()

    device = pick_device()
    model = load_model(args.ckpt, device)

    if args.prompt is not None:
        prompt_ids = encode_prompt(args.prompt)
        sys.stdout.write("  " + "".join(token_to_str(t) for t in prompt_ids))
        sys.stdout.flush()
        for ch in stream_generate(
            model, prompt_ids, device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            delay=args.delay,
        ):
            sys.stdout.write(ch)
            sys.stdout.flush()
        sys.stdout.write("\n")
        return

    repl(model, device, args.temperature, args.max_tokens, args.delay)


if __name__ == "__main__":
    main()
