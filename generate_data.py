"""
=============================================================
  数数 Transformer — 训练数据生成器 (多位数版)

  生成格式: "3654>3655>3656>3657>...>3664"
  每条数据: 一个起始数 + 往后数10个 = 11个数字用 > 连接

  关键: 为了让模型学会"任意位数"的数数, 训练数据必须
  在每个位数桶上都有充分的样本.
  - 1~4 位: 全量覆盖 (0..9999)
  - 5~max_digits 位: 每个位数桶采样 N 条
  - 进位边界 (10^k 周围): 5~10x 过采样
  - 末尾大量 9 的数: 强化进位学习
=============================================================
"""
import json
import random
import argparse
from pathlib import Path


def make_sequence(start: int, count: int = 10) -> str:
    """从 start 往后数 count 个数, 用 > 连接"""
    return ">".join(str(start + i) for i in range(count + 1))


def generate_dataset(
    max_digits: int = 10,
    samples_per_length: int = 2000,
    count: int = 10,
    output_dir: str = "data",
    seed: int = 42,
):
    """
    max_digits: 训练数据最大位数 (默认 10, 即 0..9999999999)
    samples_per_length: 每个位数桶 (5..max_digits) 的采样条数
    """
    random.seed(seed)
    Path(output_dir).mkdir(exist_ok=True)

    sequences = []

    # ── 1. 全量覆盖: 0 ~ 9999 (短数字, 模型必须熟练) ──
    short_max = min(9999, 10 ** max_digits - 1)
    for n in range(short_max + 1):
        sequences.append(make_sequence(n, count))

    # ── 2. 中长位数: 每个位数桶均匀采样 ──
    #   位数 5..max_digits, 每桶 samples_per_length 条
    for digit_len in range(5, max_digits + 1):
        lo = 10 ** (digit_len - 1)             # 例: 5位 -> 10000
        hi = 10 ** digit_len - 1 - count       # 留出 +count 空间
        if hi < lo:
            continue
        for _ in range(samples_per_length):
            n = random.randint(lo, hi)
            sequences.append(make_sequence(n, count))

    # ── 3. 进位边界 (核心!) ──
    #   每个 10^k 边界周围 + 过采样, 让模型学会跨位数进位
    carry_oversample = 8
    for k in range(1, max_digits):
        boundary = 10 ** k
        for offset in range(-(count + 2), 4):
            n = boundary + offset
            if 0 <= n <= 10 ** max_digits - 1 - count:
                for _ in range(carry_oversample):
                    sequences.append(make_sequence(n, count))

    # ── 4. 末尾连续 9 的数 (进位的难点) ──
    #   形如 X99, X999, X9999... 强化"连续进位"
    for trailing_9s in range(1, max_digits):
        for _ in range(samples_per_length):
            # 随机一个前缀, 再拼上 trailing_9s 个 9
            prefix_len_max = max_digits - trailing_9s
            if prefix_len_max <= 0:
                continue
            prefix_len = random.randint(0, prefix_len_max)
            if prefix_len == 0:
                prefix = 0
            else:
                prefix = random.randint(1, 10 ** prefix_len - 1)
            n = prefix * (10 ** trailing_9s) + (10 ** trailing_9s - 1)
            if 0 <= n <= 10 ** max_digits - 1 - count:
                sequences.append(make_sequence(n, count))

    # ── 5. 中长位数的"末尾接近边界"模式 ──
    #   例如 12397>12398>12399>12400>12401 — 跨小段进位
    for digit_len in range(5, max_digits + 1):
        for _ in range(samples_per_length // 2):
            # 随机选一个高位前缀, 让低 2~3 位接近 9?9
            sub = 10 ** digit_len
            n = random.randint(10 ** (digit_len - 1), sub - 1 - count)
            # 把末尾两位拉成 9X 范围
            n = (n // 100) * 100 + random.randint(85, 99 - count // 2)
            if 0 <= n <= 10 ** max_digits - 1 - count:
                sequences.append(make_sequence(n, count))

    # ── 去重 + 打乱 ──
    sequences = list(set(sequences))
    random.shuffle(sequences)

    # ── 分割 train / val ──
    split_idx = int(len(sequences) * 0.97)
    train_data = sequences[:split_idx]
    val_data = sequences[split_idx:]

    train_path = f"{output_dir}/train.json"
    val_path = f"{output_dir}/val.json"
    with open(train_path, "w") as f:
        json.dump(train_data, f)
    with open(val_path, "w") as f:
        json.dump(val_data, f)

    # ── 统计每个位数桶的覆盖 ──
    bucket_counts = {}
    for seq in train_data:
        first = seq.split(">", 1)[0]
        d = len(first)
        bucket_counts[d] = bucket_counts.get(d, 0) + 1

    print("=" * 60)
    print("  数数 Transformer — 数据生成完成 (多位数版)")
    print("=" * 60)
    print(f"  最大位数  : {max_digits}")
    print(f"  每条往后数: {count}")
    print(f"  训练集    : {len(train_data):,} 条  -> {train_path}")
    print(f"  验证集    : {len(val_data):,} 条  -> {val_path}")
    print(f"  总计      : {len(sequences):,} 条")
    print("-" * 60)
    print(f"  位数分布 (train):")
    for d in sorted(bucket_counts.keys()):
        bar = "█" * min(50, bucket_counts[d] // 100)
        print(f"    {d:>2}位: {bucket_counts[d]:>6}  {bar}")
    print("-" * 60)
    print(f"  样本示例:")
    for i in range(5):
        idx = random.randint(0, len(train_data) - 1)
        s = train_data[idx]
        if len(s) > 80:
            s = s[:77] + "..."
        print(f"    {s}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成数数训练数据 (多位数版)")
    parser.add_argument("--max_digits", type=int, default=10,
                        help="训练数据最大位数 (默认10, 即0..9999999999)")
    parser.add_argument("--samples_per_length", type=int, default=2500,
                        help="每个位数桶的采样条数 (默认2500)")
    parser.add_argument("--count",  type=int, default=10, help="往后数几个 (默认10)")
    parser.add_argument("--output", type=str, default="data", help="输出目录")
    parser.add_argument("--seed",   type=int, default=42,   help="随机种子")
    args = parser.parse_args()
    generate_dataset(
        max_digits=args.max_digits,
        samples_per_length=args.samples_per_length,
        count=args.count,
        output_dir=args.output,
        seed=args.seed,
    )
