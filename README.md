# 数数 Transformer

让 Transformer 学会数数！输入任意数字，模型往后数 10 个。

## 架构亮点

| 组件 | 选择 | 为什么 |
|------|------|--------|
| Tokenization | 字符级 (每个数字一个token) | 泛化到任意位数的关键 |
| 位置编码 | RoPE (旋转位置编码) | 编码相对位置，支持序列长度外推 |
| 归一化 | RMSNorm (Pre-Norm) | 训练更稳定，兼容性好 |
| FFN | SwiGLU | 参数效率更高 (LLaMA/Qwen 同款) |
| 权重共享 | Embedding ↔ LM Head | 减少参数，提升泛化 |

## 运行步骤

```bash
# 环境要求
pip install torch  # PyTorch >= 2.0

# 第 1 步: 生成训练数据 (0~9999, 约1.5万条)
python generate_data.py

# 第 2 步: 训练模型 (GPU约10-20分钟, CPU约1-2小时)
python train.py

# 第 3 步: 推理测试
python inference.py              # 交互模式
python inference.py --test       # 泛化测试 (十万/百万/亿级)
python inference.py --num 360000000  # 测试单个数字
```

## 自定义参数

```bash
# 数据生成
python generate_data.py --max_num 9999 --count 10

# 训练
python train.py --epochs 40 --batch_size 128 --lr 3e-4 \
                --d_model 128 --n_heads 4 --n_layers 6 --d_ff 512

# 如果 GPU 显存不够，减小 batch_size:
python train.py --batch_size 64
```

## 泛化测试等级

测试覆盖从训练域内到训练域外 5 个数量级：

- **Level 1**: 训练域内 (0 ~ 9,999)
- **Level 2**: 万级 (1万 ~ 10万) — 域外
- **Level 3**: 十万级 (10万 ~ 100万) — 域外
- **Level 4**: 百万级 (100万 ~ 1000万) — 域外
- **Level 5**: 千万~亿级 — 域外
- **Level 6**: 进位边界 (9→10, 99→100, 9999999→10000000 等)

## 文件说明

```
generate_data.py  — 训练数据生成器
model.py          — 模型定义 (Transformer + RoPE + 词表 + Dataset)
train.py          — 训练脚本 (含 Cosine Warmup 学习率调度)
inference.py      — 推理 & 泛化测试
```
