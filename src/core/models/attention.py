import torch
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self, n_embed, head_size, block_size):
        super().__init__()
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        output = wei @ v
        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, n_embed, head_size, block_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(n_embed=n_embed, head_size=head_size, block_size=block_size) for _ in range(num_heads)])
        self.output_matrix = nn.Linear(num_heads * head_size, n_embed)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        concat = torch.concat([h(x) for h in self.heads], dim=-1)
        out = self.output_matrix(concat)
        return self.dropout(out)

class MultiHeadLatentAttention(nn.Module):
    def __init__(self, n_embed, num_heads, q_latent_dim=96, kv_latent_dim=64, block_size=256):
        super().__init__()
        self.d_model = n_embed 
        self.num_heads = num_heads
        self.q_latent_dim = q_latent_dim
        self.kv_latent_dim = kv_latent_dim
        self.head_dim = n_embed // num_heads

        self.W_DQ = nn.Linear(n_embed, q_latent_dim, bias=False)

        # Precomputed matrix multiplication
        self.W_QK = nn.Linear(q_latent_dim, num_heads * kv_latent_dim, bias=False)
        self.W_DKV = nn.Linear(n_embed, kv_latent_dim, bias=False)
        self.W_UV = nn.Linear(kv_latent_dim, num_heads * self.head_dim, bias=False)
        self.WO = nn.Linear(num_heads * self.head_dim, n_embed, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B,T,C = x.shape

        C_Q = self.W_DQ(x)
        C_KV = self.W_DKV(x)

        q_abs = self.W_QK(C_Q).view(B, T, self.num_heads, self.kv_latent_dim).transpose(1, 2)

        # (B, 1, T, L) so that it is shared by all the heads
        C_KV_h = C_KV.unsqueeze(1)

        wei = q_abs @ C_KV_h.transpose(-2, -1) * self.head_dim ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)

        V = self.W_UV(C_KV).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        out = wei @ V
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.WO(out)
