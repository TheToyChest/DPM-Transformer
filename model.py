from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DPMConfig:
    vocab_size: int = 50257
    seq_len: int = 512
    embed_dim: int = 512
    num_layers: int = 12
    num_heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.1
    attn_dropout: float = 0.0

    # Operator toggles: 'dpm' or 'softmax'
    attn_mode: str = "dpm"
    loss_mode: str = "dpm"

    # DPM kernel hyperparameters (Pre-LN SwiGLU v2)
    score_bias_init: float = 1.75
    loss_bias_init: float = 2.75
    z_sa: int = 6          # s = r^2 -> effective polynomial: a*r^4 + b*r^12
    z_loss: int = 8        # s = r^2 + eps -> effective polynomial: a*r^4 + b*r^16
    attn_floor: float = 0.0
    loss_floor: float = 1e-6
    logits_clamp: float = 50.0


def int_pow_from_sq(s: torch.Tensor, s_sq: torch.Tensor, z: int) -> torch.Tensor:
    """Computes s**z via binary exponentiation, reusing s_sq = s * s."""
    if z == 2:
        return s_sq
    if z == 3:
        return s_sq * s

    res = s if (z & 1) else None
    base = s_sq
    exp = z >> 1
    while exp > 0:
        if exp & 1:
            res = base if res is None else res * base
        exp >>= 1
        if exp > 0:
            base = base * base
    return res


class SwiGLUFFN(nn.Module):
    def __init__(self, embed_dim: int, ffn_dim: int, dropout: float = 0.1, multiple_of: int = 64):
        super().__init__()
        hidden_dim = int(2 * ffn_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w12 = nn.Linear(embed_dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(gate) * up))


class SelfAttention(nn.Module):
    def __init__(self, cfg: DPMConfig):
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.embed_dim // cfg.num_heads

        self.W_q = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.W_k = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.W_v = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)
        self.W_o = nn.Linear(cfg.embed_dim, cfg.embed_dim, bias=False)

        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.attn_dropout = nn.Dropout(cfg.attn_dropout)

        # Rotary Positional Embeddings (RoPE)
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        t = torch.arange(cfg.seq_len)
        freqs = torch.outer(t, inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        self.register_buffer("rope_cos", emb.cos()[None, None, :, :])
        self.register_buffer("rope_sin", emb.sin()[None, None, :, :])

        if cfg.attn_mode == "dpm":
            self.score_bias = nn.Parameter(torch.tensor(cfg.score_bias_init))
            self.poly_a = nn.Parameter(torch.tensor(1.0))
            self.poly_b = nn.Parameter(torch.tensor(1.0))
            c_mask = torch.tril(torch.ones(cfg.seq_len, cfg.seq_len)).view(1, 1, cfg.seq_len, cfg.seq_len)
            self.register_buffer("causal_mask", c_mask)
            self.last_sparsity = torch.tensor(0.0)

    @staticmethod
    def _rotate_interleaved(t: torch.Tensor) -> torch.Tensor:
        x1 = t[..., 0::2]
        x2 = t[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).reshape(t.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        Q = self.q_norm(self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        K = self.k_norm(self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        V = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[:, :, :T, :]
        sin = self.rope_sin[:, :, :T, :]
        Q = (Q * cos) + (self._rotate_interleaved(Q) * sin)
        K = (K * cos) + (self._rotate_interleaved(K) * sin)

        if self.cfg.attn_mode == "dpm":
            causal_mask = self.causal_mask[:, :, :T, :T]
            thermal_div = max(8.0, math.sqrt(self.head_dim))
            scores = torch.matmul(Q, K.transpose(-2, -1)) / thermal_div

            with torch.autocast(device_type=x.device.type, enabled=False):
                scores_f32 = scores.float().masked_fill(causal_mask == 0, -1e4) + self.score_bias

                valid_count = causal_mask.sum() * B * self.num_heads
                self.last_sparsity = ((scores_f32 <= 0) & (causal_mask == 1)).float().sum() / valid_count * 100.0

                r = F.relu(scores_f32.masked_fill(causal_mask == 0, 0.0))
                s = (r * r) + self.cfg.attn_floor
                s_sq = s * s
                s_z = int_pow_from_sq(s, s_sq, self.cfg.z_sa)

                a = F.softplus(self.poly_a)
                b = F.softplus(self.poly_b)
                attn_raw = ((a * s_sq) + (b * s_z)).masked_fill(causal_mask == 0, 0.0)

                attn = (attn_raw / attn_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(V.dtype)

            if self.cfg.attn_dropout > 0.0:
                attn = self.attn_dropout(attn)
            attn_out = torch.matmul(attn, V)
        else:
            drop_p = self.cfg.attn_dropout if self.training else 0.0
            attn_out = F.scaled_dot_product_attention(Q, K, V, dropout_p=drop_p, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(attn_out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: DPMConfig):
        super().__init__()
        self.ln1 = nn.RMSNorm(cfg.embed_dim)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.RMSNorm(cfg.embed_dim)
        self.ffn = SwiGLUFFN(cfg.embed_dim, cfg.ffn_dim, dropout=cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class DPMTransformer(nn.Module):
    def __init__(self, cfg: DPMConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.ln_f = nn.RMSNorm(cfg.embed_dim)
        self.vocab_proj = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.vocab_proj.weight = self.token_embed.weight

        if cfg.loss_mode == "dpm":
            self.loss_poly_a = nn.Parameter(torch.tensor(1.0))
            self.loss_poly_b = nn.Parameter(torch.tensor(1.0))
            self.loss_bias = nn.Parameter(torch.tensor(cfg.loss_bias_init))

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * cfg.num_layers)
        for name, p in self.named_parameters():
            if name.endswith("W_o.weight") or name.endswith("w3.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor):
        x = self.dropout(self.token_embed(x))
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        return self.vocab_proj(x), x


@torch.compile(mode="default")
def fused_dpl_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    poly_a: torch.Tensor,
    poly_b: torch.Tensor,
    loss_bias: torch.Tensor,
    z_loss: int = 8,
    loss_floor: float = 1e-6,
    logits_clamp: float = 50.0,
) -> torch.Tensor:
    """Decoupled Polynomial Loss (DPL) with overflow-safe maximum rescaling."""
    logits_f32 = logits.float().clamp(min=-logits_clamp, max=logits_clamp) + loss_bias
    r = F.relu(logits_f32)
    s = (r * r) + loss_floor

    s_max = s.detach().amax(dim=-1, keepdim=True).clamp(min=1.0)
    s_norm = s / s_max

    a = F.softplus(poly_a)
    b = F.softplus(poly_b)
    z = float(z_loss)
    activations = (a * (s_max ** (2.0 - z)) * (s_norm ** 2.0)) + (b * (s_norm ** z))

    probs = activations / activations.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    log_probs = torch.log(probs.clamp(min=1e-9))
    return F.nll_loss(log_probs.view(-1, logits.size(-1)), targets.view(-1))


@torch.no_grad()
def generate_text(
    model: DPMTransformer,
    enc,
    prompt: str = "The universe is continuously expanding, and",
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    repetition_penalty: float = 1.2,
    top_k: int = 50,
) -> str:
    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    cfg = base_model.cfg
    device = next(base_model.parameters()).device
    base_model.eval()

    context = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits_out, _ = base_model(context[:, -cfg.seq_len:])
        logits = logits_out[0, -1, :].float().clamp(min=-cfg.logits_clamp, max=cfg.logits_clamp)

        if repetition_penalty != 1.0:
            for tok in set(context[0].tolist()):
                logits[tok] = logits[tok] * repetition_penalty if logits[tok] < 0 else logits[tok] / repetition_penalty

        if temperature <= 0:
            next_token = torch.argmax(logits).view(1, 1)
            context = torch.cat((context, next_token), dim=1)
            continue

        if cfg.loss_mode == "dpm":
            r = F.relu(logits + base_model.loss_bias)
            s = (r * r) + cfg.loss_floor
            s_max = s.amax(dim=-1, keepdim=True).clamp(min=1.0)
            s_norm = s / s_max

            a = F.softplus(base_model.loss_poly_a)
            b = F.softplus(base_model.loss_poly_b)
            z = float(cfg.z_loss)
            activations = (a * (s_max ** (2.0 - z)) * (s_norm ** 2.0)) + (b * (s_norm ** z))

            if top_k > 0:
                _, topk_idx = torch.topk(activations, min(top_k, activations.size(-1)))
                mask = torch.zeros_like(activations, dtype=torch.bool)
                mask[topk_idx] = True
                activations = activations.masked_fill(~mask, 0.0)

            probs = activations / activations.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = float("-inf")
            probs = F.softmax(logits, dim=-1)

        next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
        context = torch.cat((context, next_token), dim=1)

    return enc.decode(context[0].tolist())