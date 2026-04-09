"""
=============================================================
  数数 Transformer — 推理 & 泛化测试

  用法:
    python inference.py                      # 交互模式
    python inference.py --test               # 运行泛化测试
    python inference.py --test --verbose     # 详细输出
    python inference.py --ckpt checkpoints/best_model.pt
=============================================================
"""
import argparse
import random
import time
import torch

from model import (
    CountingTransformer, ModelConfig,
    encode_prompt, decode_tokens, tokens_to_numbers,
)


def load_model(ckpt_path: str, device: torch.device):
    """加载训练好的模型"""
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = CountingTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    epoch = checkpoint.get("epoch", "?")
    gen_acc = checkpoint.get("gen_acc", "?")
    print(f"  ✓ 模型已加载: {ckpt_path}")
    print(f"    Epoch: {epoch}, Gen Acc: {gen_acc}")
    print(f"    参数量: {model.num_params:,}")
    return model


def count_from(model, start_num: int, device: torch.device,
               max_tokens: int = 500) -> list[int]:
    """从 start_num 开始往后数10个数"""
    prompt = encode_prompt(start_num)
    generated = model.generate(prompt, max_new_tokens=max_tokens)
    numbers = tokens_to_numbers(generated)
    return numbers


# ═══════════════════════════════════════════════════════════
#  泛化测试套件
# ═══════════════════════════════════════════════════════════

def run_test_suite(model, device, verbose=False):
    """
    分层测试:
      Level 1: 训练域内 (0 ~ 9,999)
      Level 2: 域外 — 万级 (10,000 ~ 99,999)
      Level 3: 域外 — 十万级 (100,000 ~ 999,999)
      Level 4: 域外 — 百万级 (1,000,000 ~ 9,999,999)
      Level 5: 域外 — 千万/亿级 (10,000,000 ~ 999,999,999)
      Level 6: 进位边界 (跨位数)
    """
    test_levels = {
        "Level 1: 训练域内 (0~9999)": {
            "fixed": [0, 7, 42, 99, 100, 456, 999, 1000, 5678, 9990, 9999],
            "random_range": (0, 9999),
            "random_count": 20,
        },
        "Level 2: 万级 (1万~10万)": {
            "fixed": [10000, 12345, 50000, 77777, 99990, 99999],
            "random_range": (10000, 99999),
            "random_count": 20,
        },
        "Level 3: 十万级 (10万~100万)": {
            "fixed": [100000, 123456, 500000, 888888, 999990, 999999],
            "random_range": (100000, 999999),
            "random_count": 20,
        },
        "Level 4: 百万级 (100万~1000万)": {
            "fixed": [1000000, 1234567, 5000000, 9999990, 9999999],
            "random_range": (1000000, 9999999),
            "random_count": 15,
        },
        "Level 5: 千万~亿级": {
            "fixed": [
                10000000, 12345678, 99999990, 99999999,  # 千万
                100000000, 360000000, 999999990, 999999999,  # 亿
            ],
            "random_range": (10000000, 999999999),
            "random_count": 15,
        },
        "Level 6: 进位边界 (关键!)": {
            "fixed": [
                9, 99, 999, 9999, 99999, 999999,
                9999999, 99999999, 999999999,
                10, 100, 1000, 10000, 100000,
                19999, 29999, 99999, 109999,
                999990, 9999990, 99999990,
            ],
            "random_range": None,
            "random_count": 0,
        },
    }

    random.seed(42)
    overall_correct = 0
    overall_total = 0

    print(f"\n{'═' * 65}")
    print(f"  数数 Transformer — 泛化能力测试")
    print(f"{'═' * 65}")

    for level_name, level_cfg in test_levels.items():
        test_numbers = list(level_cfg["fixed"])
        if level_cfg.get("random_range"):
            lo, hi = level_cfg["random_range"]
            test_numbers += [random.randint(lo, hi) for _ in range(level_cfg["random_count"])]

        correct = 0
        total = len(test_numbers)
        failures = []

        for n in test_numbers:
            numbers = count_from(model, n, device)
            expected = list(range(n, n + 11))
            if numbers == expected:
                correct += 1
            else:
                failures.append((n, numbers, expected))

        acc = correct / total if total > 0 else 0
        overall_correct += correct
        overall_total += total

        status = "✓ PASS" if acc == 1.0 else ("◐ PARTIAL" if acc > 0.5 else "✗ FAIL")
        print(f"\n  {status}  {level_name}")
        print(f"         正确: {correct}/{total} ({acc:.1%})")

        if verbose and failures:
            print(f"         失败案例:")
            for n, got, exp in failures[:5]:  # 最多显示5个
                got_str = ">".join(str(x) for x in got[:6])
                if len(got) > 6:
                    got_str += ">..."
                exp_str = ">".join(str(x) for x in exp[:6]) + ">..."
                print(f"           {n}: 得到 [{got_str}]")
                print(f"           {' ' * len(str(n))}  期望 [{exp_str}]")

    overall_acc = overall_correct / overall_total if overall_total > 0 else 0
    print(f"\n{'─' * 65}")
    print(f"  总计: {overall_correct}/{overall_total} ({overall_acc:.1%})")
    print(f"{'═' * 65}")

    return overall_acc


# ═══════════════════════════════════════════════════════════
#  交互模式
# ═══════════════════════════════════════════════════════════

def interactive_mode(model, device):
    print(f"\n{'═' * 55}")
    print(f"  数数 Transformer — 交互模式")
    print(f"  输入任意数字, 模型会往后数10个")
    print(f"  输入 'q' 退出, 'test' 运行测试")
    print(f"{'═' * 55}\n")

    while True:
        try:
            user_input = input("  输入数字 >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  再见!")
            break

        if user_input.lower() in ("q", "quit", "exit"):
            print("  再见!")
            break

        if user_input.lower() == "test":
            run_test_suite(model, device, verbose=True)
            continue

        if not user_input.isdigit():
            print("  请输入一个非负整数\n")
            continue

        num = int(user_input)
        start_time = time.time()
        numbers = count_from(model, num, device)
        elapsed = time.time() - start_time

        # 验证正确性
        expected = list(range(num, num + 11))
        is_correct = numbers == expected
        status = "✓" if is_correct else "✗"

        # 格式化输出
        if numbers:
            display = " → ".join(str(n) for n in numbers)
        else:
            display = "(生成失败)"

        print(f"  {status} {display}")
        print(f"    ({elapsed*1000:.1f}ms)")
        if not is_correct:
            exp_display = " → ".join(str(n) for n in expected)
            print(f"    期望: {exp_display}")
        print()


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数数 Transformer 推理")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_model.pt",
                        help="模型检查点路径")
    parser.add_argument("--test", action="store_true",
                        help="运行泛化测试套件")
    parser.add_argument("--verbose", action="store_true",
                        help="详细输出 (显示失败案例)")
    parser.add_argument("--num", type=int, default=None,
                        help="直接测试某个数字")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    model = load_model(args.ckpt, device)

    if args.num is not None:
        numbers = count_from(model, args.num, device)
        expected = list(range(args.num, args.num + 11))
        ok = "✓" if numbers == expected else "✗"
        print(f"\n  {ok} {' → '.join(str(n) for n in numbers)}")
    elif args.test:
        run_test_suite(model, device, verbose=args.verbose)
    else:
        interactive_mode(model, device)
