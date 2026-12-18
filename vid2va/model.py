import torch
import torch.nn as nn


class AttentivePooling(nn.Module):
    """Single-query attentive pooling over variable-length segment sequences."""

    def __init__(self, d_model: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None):
        # x: [B, T, D], padding_mask: [B, T] (True = padded / invalid)
        logits = self.attn(x).squeeze(-1)  # [B, T]
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, float('-inf'))
        weights = torch.softmax(logits, dim=-1)  # [B, T]
        # Guard against all-masked edge cases
        weights = torch.nan_to_num(weights, nan=0.0)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # [B, D]
        return pooled, weights


class RegressionHead(nn.Module):
    """2-layer MLP regression head with tanh output constrained to [-1, 1]."""

    def __init__(self, d_model: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(h)).squeeze(-1)


class Vid2VA(nn.Module):
    """Lightweight Video-to-Valence-Arousal model with Dual-Query Attentive Pooling.

    Input:  segment features [B, T, input_dim] + padding_mask [B, T] (True = pad)
    Output: dict(valence=[B], arousal=[B], attn_v=[B, T], attn_a=[B, T])
    """

    def __init__(
        self,
        input_dim: int = 1024,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        input_dropout: float = 0.3,
        transformer_dropout: float = 0.2,
        head_hidden_dim: int = 128,
        head_dropout: float = 0.2,
        max_segments: int = 32,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.max_segments = max_segments

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(input_dropout),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_segments, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Dual-Query Attentive Pooling: separate temporal attention for V and A
        self.attn_pool_v = AttentivePooling(d_model, hidden_dim=head_hidden_dim, dropout=head_dropout)
        self.attn_pool_a = AttentivePooling(d_model, hidden_dim=head_hidden_dim, dropout=head_dropout)

        # Decoupled dual regression heads
        self.head_v = RegressionHead(d_model, hidden_dim=head_hidden_dim, dropout=head_dropout)
        self.head_a = RegressionHead(d_model, hidden_dim=head_hidden_dim, dropout=head_dropout)

    def forward(self, features: torch.Tensor, padding_mask: torch.Tensor | None = None):
        # features: [B, T, input_dim]
        B, T, _ = features.shape
        if T > self.max_segments:
            features = features[:, :self.max_segments, :]
            if padding_mask is not None:
                padding_mask = padding_mask[:, :self.max_segments]
            T = self.max_segments

        x = self.input_proj(features) + self.pos_embed[:, :T, :]
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.final_norm(x)

        h_v, attn_v = self.attn_pool_v(x, padding_mask=padding_mask)
        h_a, attn_a = self.attn_pool_a(x, padding_mask=padding_mask)

        v_hat = self.head_v(h_v)
        a_hat = self.head_a(h_a)
        return {
            'valence': v_hat,
            'arousal': a_hat,
            'attn_v': attn_v,
            'attn_a': attn_a,
        }
