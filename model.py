"""
=============================================================
  数数 Transformer — 模型定义
  
  架构设计要点:
  1. Decoder-Only GPT 风格, 自回归生成
  2. 字符级 tokenization: 每个数字字符是一个 token
     → 这是泛化到任意位数的关键
  3. RoPE (旋转位置编码): 编码相对位置关系
     → 比绝对位置编码更容易泛化到更长序列
  4. RMSNorm + SwiGLU: 现代 Transformer 标配
  5. Weight Tying: embedding 和 output head 共享权重
  
  词表 (共14个token):
    0: <pad>   1: <bos>   2: <eos>   3: > (分隔符)
    4~13: 数字 '0'~'9'
=============================================================
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from dataclasses import dataclass


# ═══════════════════════════════════════════════════════════
#  词表定义
# ═══════════════════════════════════════════════════════════

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SEP_ID = 3   # '>' 分隔符
DIGIT_OFFSET = 4  # 数字 '0'~'9' -> token 4~13
VOCAB_SIZE = 14


def encode_sequence(text: str) -> list[int]:
    """将 '3654>3655>3656>...' 编码为 token 序列"""
    tokens = [BOS_ID]
    for ch in text:
        if ch == ">":
            tokens.append(SEP_ID)
        elif ch.isdigit():
            tokens.append(int(ch) + DIGIT_OFFSET)
    tokens.append(EOS_ID)
    return tokens


def encode_prompt(number: int) -> list[int]:
    """将输入数字编码为 prompt: <bos>3654>"""
    tokens = [BOS_ID]
    for ch in str(number):
        tokens.append(int(ch) + DIGIT_OFFSET)
    tokens.append(SEP_ID)  # '>' 表示开始生成下一个数
    return tokens


def decode_tokens(tokens: list[int]) -> str:
    """将 token 序列解码为可读字符串"""
    chars = []
    for t in tokens:
        if t == PAD_ID:
            continue
        elif t == BOS_ID:
            continue
        elif t == EOS_ID:
            break
        elif t == SEP_ID:
            chars.append(">")
        else:
            chars.append(str(t - DIGIT_OFFSET))
    return "".join(chars)


def tokens_to_numbers(tokens: list[int]) -> list[int]:
    """从 token 序列提取出所有数字"""
    text = decode_tokens(tokens)
    parts = text.split(">")
    numbers = []
    for p in parts:
        p = p.strip()
        if p and p.isdigit():
            numbers.append(int(p))
    return numbers


# ═══════════════════════════════════════════════════════════
#  模型配置
# ═══════════════════════════════════════════════════════════

@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128       # 嵌入维度
    n_heads: int = 4         # 注意力头数
    n_layers: int = 6        # Transformer 层数
    d_ff: int = 512          # FFN 中间维度
    dropout: float = 0.1
    max_seq_len: int = 512   # 最大序列长度 (RoPE 预计算)
    rope_base: float = 10000.0


# ═══════════════════════════════════════════════════════════
#  RMSNorm (兼容 PyTorch < 2.4)
# ═══════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


# ═══════════════════════════════════════════════════════════
#  RoPE (旋转位置编码)
# ═══════════════════════════════════════════════════════════

class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (Su et al., 2021)
    编码相对位置信息, 天然支持序列长度外推
    """
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        # 预计算到 max_seq_len
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype,
                         device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int):
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    """将 RoPE 应用到 q, k 上"""
    # cos, sin: (T, head_dim) -> (1, 1, T, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


# ═══════════════════════════════════════════════════════════
#  Multi-Head Causal Self-Attention
# ═══════════════════════════════════════════════════════════

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos, sin):
        B, T, C = x.shape
        h = self.n_heads
        d = self.head_dim

        q = self.q_proj(x).view(B, T, h, d).transpose(1, 2)  # (B, h, T, d)
        k = self.k_proj(x).view(B, T, h, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, h, d).transpose(1, 2)

        # 应用 RoPE
        q, k = apply_rope(q, k, cos, sin)

        # Scaled Dot-Product Attention with causal mask
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)

        # Causal mask: 只能看到当前位置和之前的
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn_weights.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_drop(attn_weights)

        out = torch.matmul(attn_weights, v)  # (B, h, T, d)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


# ═══════════════════════════════════════════════════════════
#  SwiGLU Feed-Forward Network
# ═══════════════════════════════════════════════════════════

class SwiGLUFFN(nn.Module):
    """
    SwiGLU (Shazeer, 2020) — LLaMA / Qwen 等主流模型的标配 FFN
    比普通 GELU FFN 参数效率更高
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up   = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


# ═══════════════════════════════════════════════════════════
#  Transformer Block
# ═══════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor, cos, sin) -> torch.Tensor:
        # Pre-Norm 残差连接
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ═══════════════════════════════════════════════════════════
#  CountingTransformer — 主模型
# ═══════════════════════════════════════════════════════════

class CountingTransformer(nn.Module):
    def __init__(self, config: ModelConfig = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        # Token Embedding (无绝对位置编码, 全靠 RoPE)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=PAD_ID)

        # RoPE
        head_dim = config.d_model // config.n_heads
        self.rope = RotaryEmbedding(head_dim, config.max_seq_len, config.rope_base)

        # Transformer 层
        self.layers = nn.ModuleList([
            TransformerBlock(config.d_model, config.n_heads, config.d_ff, config.dropout)
            for _ in range(config.n_layers)
        ])

        # 输出
        self.out_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight Tying: embedding 和 lm_head 共享权重 → 减少参数, 提升泛化
        self.lm_head.weight = self.tok_emb.weight

        # 初始化
        self.apply(self._init_weights)
        self._param_count = sum(p.numel() for p in self.parameters())

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    @property
    def num_params(self) -> int:
        return self._param_count

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor = None):
        """
        input_ids: (B, T) token ids
        targets:   (B, T) 下一个 token 的 id (用于计算 loss)
        """
        B, T = input_ids.shape

        # Embedding
        h = self.tok_emb(input_ids)

        # RoPE cos/sin
        cos, sin = self.rope(T)
        cos, sin = cos.to(h.device), sin.to(h.device)

        # Transformer layers
        for layer in self.layers:
            h = layer(h, cos, sin)

        h = self.out_norm(h)
        logits = self.lm_head(h)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=PAD_ID,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_ids: list[int], max_new_tokens: int = 300,
                 temperature: float = 0.0) -> list[int]:
        """
        自回归生成
        prompt_ids: 编码后的 prompt token list
        temperature: 0 = greedy, >0 = sampling
        """
        self.eval()
        device = next(self.parameters()).device
        tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        for _ in range(max_new_tokens):
            logits, _ = self(tokens)
            next_logits = logits[:, -1, :]  # 最后一个位置

            if temperature <= 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

            tokens = torch.cat([tokens, next_token], dim=1)

            if next_token.item() == EOS_ID:
                break

        return tokens[0].tolist()


# ═══════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════

class CountingDataset(Dataset):
    """
    将文本序列转为 (input_ids, target_ids) 对
    target 是 input 右移一位 (标准 LM 训练方式)
    """
    def __init__(self, sequences: list[str], max_len: int = 128):
        self.samples = []
        self.max_len = max_len
        skipped = 0

        for seq in sequences:
            tokens = encode_sequence(seq)
            if len(tokens) > max_len + 1:
                skipped += 1
                continue
            self.samples.append(tokens)

        if skipped > 0:
            print(f"  [Dataset] 跳过 {skipped} 条过长序列 (>{max_len} tokens)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        tokens = self.samples[idx]
        input_ids = tokens[:-1]   # 去掉最后一个
        target_ids = tokens[1:]   # 去掉第一个

        # Padding
        pad_len = self.max_len - len(input_ids)
        if pad_len > 0:
            input_ids  = input_ids  + [PAD_ID] * pad_len
            target_ids = target_ids + [PAD_ID] * pad_len

        return (
            torch.tensor(input_ids,  dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )


# ═══════════════════════════════════════════════════════════
#  快速验证
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  模型结构验证")
    print("=" * 55)

    config = ModelConfig()
    model = CountingTransformer(config)
    print(f"\n  模型参数量: {model.num_params:,}")
    print(f"  d_model={config.d_model}, n_heads={config.n_heads}, "
          f"n_layers={config.n_layers}, d_ff={config.d_ff}")
    print(f"  Vocab: {config.vocab_size} tokens")
    print(f"  位置编码: RoPE (base={config.rope_base})")

    # 测试 encode/decode
    test_seq = "42>43>44>45>46>47>48>49>50>51>52"
    tokens = encode_sequence(test_seq)
    decoded = decode_tokens(tokens)
    print(f"\n  编码测试: '{test_seq}'")
    print(f"  Token IDs: {tokens}")
    print(f"  解码还原: '{decoded}'")
    assert decoded == test_seq, "编码/解码不一致!"

    # 测试 forward
    x = torch.tensor([tokens[:-1]])
    y = torch.tensor([tokens[1:]])
    logits, loss = model(x, y)
    print(f"\n  Forward 测试: logits shape = {logits.shape}, loss = {loss.item():.4f}")

    # 测试 generate (未训练, 输出随机)
    prompt = encode_prompt(42)
    print(f"\n  Prompt tokens: {prompt}")
    out = model.generate(prompt, max_new_tokens=20)
    print(f"  Generate (未训练): '{decode_tokens(out)}'")

    print("\n  ✓ 所有检查通过!")
    print("=" * 55)
