"""
Tiny GPT from scratch - Real Estate Domain Language Model
Based on rasbt/LLMs-from-scratch concepts
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ByteTokenizer:
    """Simple byte-level tokenizer mapping bytes 0..255 to ids.
    Deterministic and no external vocab file required.
    """
    def __init__(self):
        self.vocab_size = 256

    def encode(self, text: str):
        """Encode text string to list of byte ids."""
        data = text.encode('utf-8', errors='ignore')
        return list(data)

    def decode(self, ids):
        """Decode list of byte ids to text string."""
        return bytes(ids).decode('utf-8', errors='ignore')


class SelfAttention(nn.Module):
    """Multi-head self-attention with causal masking."""
    def __init__(self, n_embd, n_head, attn_dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        
        self.query = nn.Linear(n_embd, n_embd)
        self.key = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.out = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_dropout)
        
    def forward(self, x):
        """
        Args:
            x: (B, T, C) batch, sequence length, embedding dimension
        Returns:
            (B, T, C) attention output
        """
        B, T, C = x.size()
        
        # Linear projections
        q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, n_head, T, T)
        
        # Causal mask - prevent attending to future positions
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn = torch.softmax(attn_scores, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Weighted sum
        y = attn @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(y)


class FeedForward(nn.Module):
    """Feed-forward network with GELU activation."""
    def __init__(self, n_embd, ff_mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd * ff_mult),
            nn.GELU(),
            nn.Linear(n_embd * ff_mult, n_embd),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Transformer block: LayerNorm -> Attention -> Residual, LayerNorm -> FF -> Residual."""
    def __init__(self, n_embd, n_head, ff_mult=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, attn_dropout=dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, ff_mult, dropout)
    
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    """Tiny GPT Language Model."""
    def __init__(self, vocab_size=256, n_embd=128, n_layer=4, n_head=4, block_size=256, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.block_size = block_size
        
        # Token and positional embeddings
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))
        self.drop = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, ff_mult=4, dropout=dropout)
            for _ in range(n_layer)
        ])
        
        # Final layer norm and output head
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Weight initialization
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, idx):
        """
        Args:
            idx: (B, T) token indices
        Returns:
            logits: (B, T, vocab_size) predictions
        """
        b, t = idx.size()
        assert t <= self.block_size, f"Sequence length {t} exceeds block_size {self.block_size}"
        
        # Embeddings
        tok_emb = self.token_emb(idx)  # (B, T, C)
        pos = self.pos_emb[:, :t, :]    # (1, T, C)
        x = self.drop(tok_emb + pos)
        
        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        
        # Output layer
        x = self.ln_f(x)
        logits = self.head(x)  # (B, T, vocab_size)
        return logits
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100, temperature=1.0, top_k=None):
        """
        Generate text tokens autoregressively.
        
        Args:
            idx: (B, T) starting token indices
            max_new_tokens: number of new tokens to generate
            temperature: controls randomness (> 1 more random, < 1 more deterministic)
            top_k: if not None, only sample from top-k most likely tokens
        Returns:
            idx: (B, T+max_new_tokens) generated tokens
        """
        for _ in range(max_new_tokens):
            # Condition on last block_size tokens
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            
            # Top-k sampling
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                min_v = v[:, -1].unsqueeze(1)
                logits = torch.where(logits < min_v, torch.full_like(logits, -1e10), logits)
            
            # Sample from distribution
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        
        return idx
