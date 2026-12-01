"""
Extended Neural Architectures for Project 5 Research & Interactive Demo.
Includes:
1. DeepMNISTCNN: Parameter-efficient 2D CNN with BatchNorm, MaxPool, Dropout for full MNIST.
2. CleanVanillaRNN: Variable-length bucketed RNN baseline without fixed padding distortion.
3. BiGRULanguageID: 2-layer Bidirectional GRU sequence classifier for 5-language identification.
4. SelfAttentionLanguageID: Transformer Encoder (Positional Encoding + Multi-Head Self-Attention)
   bridging Question 6 (Attention) with Question 4 (Language Identification).
5. EnhancedCharGPT: Upgraded character-level GPT with Learned Positional Embeddings,
   Multi-Head Causal Self-Attention, Pre-LayerNorm, GELU FFN, and Temperature/Top-k sampling.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepMNISTCNN(nn.Module):
    """
    Compact, translation-resilient 2D Convolutional Network (~66K parameters vs ~235K in Q3 MLP).
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 14x14 -> 7x7
            nn.Conv2d(32, 32, kernel_size=3, padding=0),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),                  # 7x7 -> 5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 5 * 5, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
        elif x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))


class CleanVanillaRNN(nn.Module):
    """
    Same mathematical formulation as CS188 LanguageIDModel, compatible with GPU/CPU tensors.
    Input xs: shape (L, B, num_chars) or list of L tensors of shape (B, num_chars).
    """

    def __init__(self, num_chars: int = 47, hidden_size: int = 256, num_classes: int = 5):
        super().__init__()
        self.w_x = nn.Linear(num_chars, hidden_size)
        self.w_h = nn.Linear(hidden_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, num_classes)

    def forward(self, xs) -> torch.Tensor:
        if isinstance(xs, list):
            xs = torch.stack(xs, dim=0)
        h = F.relu(self.w_x(xs[0]))
        for i in range(1, xs.size(0)):
            h = F.relu(self.w_x(xs[i]) + self.w_h(h))
        return self.output_layer(h)


class BiGRULanguageID(nn.Module):
    """
    Bidirectional Gated Recurrent Unit (BiGRU) for word-level language identification.
    Mitigates vanishing gradients on longer words and captures both prefix and suffix morphology.
    """

    def __init__(self, num_chars: int = 47, emb_dim: int = 96, hidden_size: int = 128, num_classes: int = 5):
        super().__init__()
        self.input_proj = nn.Linear(num_chars, emb_dim)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.15,
            batch_first=False,
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden_size * 4, num_classes)

    def forward(self, xs) -> torch.Tensor:
        if isinstance(xs, list):
            xs = torch.stack(xs, dim=0)  # (L, B, C)
        emb = F.gelu(self.input_proj(xs))
        out, h_n = self.gru(emb)  # out: (L, B, 2*H), h_n: (4, B, H)
        last_bi = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # (B, 2*H)
        mean_pool = out.mean(dim=0)                      # (B, 2*H)
        feat = self.dropout(torch.cat([last_bi, mean_pool], dim=-1))
        return self.classifier(feat)


class MultiHeadSelfAttentionEncoderBlock(nn.Module):
    """
    Bidirectional Transformer Encoder block for sequence classification (Language ID).
    Stores last attention probabilities in `self.last_attn` for visualization.
    """

    def __init__(self, d_model: int = 128, n_head: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.last_attn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, nh, T, hs)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = F.softmax(scores, dim=-1)
        self.last_attn = att.detach()
        att = self.attn_drop(att)

        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.resid_drop(self.proj(y))
        x = x + self.mlp(self.ln2(x))
        return x


class SelfAttentionLanguageID(nn.Module):
    """
    Transformer Self-Attention Classifier directly applying Question 6's Attention concept
    (augmented with Positional Embeddings and Multi-Head projections) to Question 4's task.
    """

    def __init__(self, num_chars: int = 47, d_model: int = 96, n_head: int = 4, n_layer: int = 2,
                 max_len: int = 32, num_classes: int = 5, dropout: float = 0.15):
        super().__init__()
        self.max_len = max_len
        self.char_proj = nn.Linear(num_chars, d_model)
        self.local_ngram = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            MultiHeadSelfAttentionEncoderBlock(d_model=d_model, n_head=n_head, dropout=dropout)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, xs) -> torch.Tensor:
        if isinstance(xs, list):
            xs = torch.stack(xs, dim=0)  # (L, B, C)
        x = xs.transpose(0, 1)  # (B, L, C)
        B, L, _ = x.size()
        positions = torch.arange(L, device=x.device).clamp(max=self.max_len - 1)
        h = self.char_proj(x)
        h = h + F.gelu(self.local_ngram(h.transpose(1, 2)).transpose(1, 2)) + self.pos_emb(positions)[None, :, :]
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        mean_pool = h.mean(dim=1)
        max_pool = h.max(dim=1).values
        return self.classifier(torch.cat([mean_pool, max_pool], dim=-1))


class MultiHeadCausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention for EnhancedCharGPT.
    Saves `self.last_attn` of shape (B, n_head, T, T) for heatmap inspection.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )
        self.last_attn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(scores, dim=-1)
        self.last_attn = att.detach()
        att = self.attn_drop(att)

        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class EnhancedTransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadCausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class EnhancedCharGPT(nn.Module):
    """
    Upgraded Character-Level GPT addressing the architectural simplifications in CS188 Q7:
    - Adds Learned Positional Embeddings (pos_emb)
    - Upgrades Single-Head Attention -> Multi-Head Causal Self-Attention
    - Uses Pre-LN + 4x expansion GELU FFN + Dropout
    - Implements Temperature scaling and Top-k sampling in `generate()`
    """

    def __init__(self, vocab_size: int, block_size: int = 64, n_embd: int = 128,
                 n_head: int = 4, n_layer: int = 4, dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            EnhancedTransformerBlock(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.size()
        assert T <= self.block_size, f"Sequence length {T} exceeds block_size {self.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

    def get_loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self(idx)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 200,
                 temperature: float = 0.8, top_k: int | None = 20) -> torch.Tensor:
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size:]
            logits = self(idx_cond)[:, -1, :]
            if temperature <= 1e-5:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    v, _ = torch.topk(logits, k)
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        if was_training:
            self.train()
        return idx


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
