import torch
from einops import einsum, rearrange
from jaxtyping import Float
from torch import nn, Tensor


def my_init(w: torch.Tensor) -> torch.Tensor:
    assert w.ndim == 2
    std = (2 / (w.shape[0] + w.shape[1])) ** 0.5
    nn.init.trunc_normal_(w, std=std, a=-3*std, b=3*std)
    return w

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = torch.empty((out_features, in_features), device=device, dtype=dtype)
        self.weight = nn.Parameter(my_init(w))

    def forward(self, x: torch.Tensor):
        return einsum(self.weight, x, 'do di, ... di -> ... do')

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        w = torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        nn.init.trunc_normal_(w, std=1, a=-3, b=3)
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor):
        return self.weight[x]

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor):
        in_dtype = x.dtype
        x = x.to(torch.float32)
        res = (x * self.weight) / torch.sqrt(torch.mean(torch.square(x) + self.eps, dim=-1, keepdim=True))
        return res.to(in_dtype)

def silu(x: torch.Tensor):
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if d_ff is None:
            perfect_d_ff = d_model * 8 // 3
            # has to be multiple of 64
            d_ff = perfect_d_ff - perfect_d_ff % 64
            if perfect_d_ff % 64 >= 32:
                d_ff += 1
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x: torch.Tensor):
        up_1 = self.w1(x)
        up_3 = self.w3(x)
        up_result = silu(up_1) * up_3
        down_result = self.w2(up_result)
        return down_result

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('thetas',
                             torch.arange(max_seq_len, device=device, dtype=dtype)[:, None] *
                             torch.pow(theta, -(2 * torch.arange(d_k // 2, device=device, dtype=dtype)[None, :]) / d_k),
                             persistent=False)
        self.register_buffer('cos', torch.cos(self.thetas), persistent=False)
        self.register_buffer('sin', torch.sin(self.thetas), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        rx = rearrange(x, '... (d l) -> ... d l', l=2)

        out = torch.empty_like(rx)
        out[..., 0] = cos * rx[..., 0] - sin * rx[..., 1]
        out[..., 1] = sin * rx[..., 0] + cos * rx[..., 1]
        return rearrange(out, '... d l -> ... (d l)')

def softmax(x: torch.Tensor, dim=-1):
    x_max = torch.max(x, dim=dim, keepdim=True)[0]
    z = torch.exp(x - x_max)
    return z / torch.sum(z, dim=dim, keepdim=True)

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Float[Tensor, " ... queries keys"] | None = None,
):
    if mask is None:
        mask = torch.tril(torch.ones((Q.shape[-2], K.shape[-2]), device=Q.device, dtype=Q.dtype)).bool()
    mask = torch.where(
        mask,
        0,
        -torch.inf
    )
    scale = 1 / (Q.shape[-1] ** 0.5)
    attn_probs = softmax(einsum(Q, K, '... queries d_k, ... keys d_k -> ... queries keys') * scale + mask, dim=-1)
    return einsum(attn_probs, V, '... queries values, ... values d_v -> ... queries d_v')

class CausalMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d_k = d_model // num_heads
        self.d_k = d_k
        self.q_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.k_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.v_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.output_proj = Linear(d_model, num_heads * d_k, device, dtype)

    def forward(self, x: Float[Tensor, " ... seq_len d_model"]) -> Float[Tensor, " ... seq_len d_model"]:
        Q = rearrange(self.q_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        K = rearrange(self.k_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        V = rearrange(self.v_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        O = scaled_dot_product_attention(Q, K, V)
        return self.output_proj(rearrange(O, '... h seq_len d_k -> ... seq_len (h d_k)'))

class CausalMultiHeadAttentionRoPE(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float, max_seq_len: int, device=None, dtype=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        d_k = d_model // num_heads
        self.d_k = d_k
        self.q_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.k_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.v_proj = Linear(num_heads * d_k, d_model, device, dtype)
        self.output_proj = Linear(d_model, num_heads * d_k, device, dtype)
        self.rope = RoPE(theta, d_k, max_seq_len, device, dtype)

    def forward(self, x: Float[Tensor, " ... seq_len d_model"], token_positions: torch.Tensor) -> Float[Tensor, " ... seq_len d_model"]:
        Q = rearrange(self.q_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        K = rearrange(self.k_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        # apply rope
        Q = self.rope(Q, token_positions)
        K = self.rope(K, token_positions)

        V = rearrange(self.v_proj(x), '... seq_len (h d_k) -> ... h seq_len d_k', d_k=self.d_k)
        O = scaled_dot_product_attention(Q, K, V)
        return self.output_proj(rearrange(O, '... h seq_len d_k -> ... seq_len (h d_k)'))

class TransformerBlock(nn.Module):
    def __init__(self,
                 d_model: int,
                 num_heads: int,
                 d_ff: int,
                 max_seq_len: int,
                 theta: float,
                 device=None,
                 dtype=None,
                 *args,
                 **kwargs
                 ):
        super().__init__(*args, **kwargs)
        self.attn = CausalMultiHeadAttentionRoPE(d_model, num_heads, theta, max_seq_len, device, dtype)
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: Float[Tensor, " ... seq_len d_model"]):
        token_positions = torch.arange(x.shape[-2])
        x += self.attn(self.ln1(x), token_positions)
        x += self.ffn(self.ln2(x))
        return x

class TransformerLM(nn.Module):
    def __init__(self,
                 vocab_size: int,
                 context_length: int,
                 d_model: int,
                 num_layers: int,
                 num_heads: int,
                 d_ff: int,
                 rope_theta: float,
                 device=None,
                 dtype=None,
                 *args,
                 **kwargs
                 ):
        super().__init__(*args, **kwargs)
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList(TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta, device, dtype) for _ in range(num_layers))
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device, dtype)

    def forward(self, x: torch.Tensor):
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x
