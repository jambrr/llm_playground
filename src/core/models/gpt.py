import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

from .attention import MultiHeadAttention, MultiHeadLatentAttention

@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embed: int = 384
    dropout: float = 0.2
    q_latent_dim: int = 96
    kv_latent_dim: int = 64
    attention: str = "mha" # or mla

    def __post_init__(self):
        # Each head gets an equal slice of the embedding
        assert self.n_embed % self.n_head == 0, "n_embed must be divisible by n_head"

class FeedForward(nn.Module):
    def __init__(self, n_embed, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.attention == "mla":
            self.sa = MultiHeadLatentAttention(
                config.n_embed, config.n_head,
                q_latent_dim=config.q_latent_dim,
                kv_latent_dim=config.kv_latent_dim,
                block_size=config.block_size,
            )
        elif config.attention == "mha":
            head_size = config.n_embed // config.n_head
            self.sa = MultiHeadAttention(config.n_head, config.n_embed, head_size, config.block_size)
        else:
            raise ValueError(f"Unknown attention type: {config.attention!r} (use 'mha' or 'mla')")

        self.ffn = FeedForward(config.n_embed, config.dropout)
        self.ln1 = nn.LayerNorm(config.n_embed)
        self.ln2 = nn.LayerNorm(config.n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    # def __init__(self, n_embed, num_heads, head_size, block_size, vocab_size, n_layer, dropout_rate, device="cpu"):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(self.config.vocab_size, self.config.n_embed)
        self.position_embedding_table = nn.Embedding(self.config.block_size, self.config.n_embed)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(self.config.n_layer)])
        self.ln_f = nn.LayerNorm(self.config.n_embed)
        self.lm_head = nn.Linear(self.config.n_embed, self.config.vocab_size)
        self.block_size = self.config.block_size

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        #print(idx.shape)
        B, T = idx.shape
        token_embed = self.token_embedding_table(idx)
        # Create the positions on the same device as the input, so the model works on CPU, MPS or CUDA
        pos_embed = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = token_embed + pos_embed
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
