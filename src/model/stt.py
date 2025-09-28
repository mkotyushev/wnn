import torch
import torch.nn as nn

from src.model.rpe import RotaryPositionalEmbeddings
from src.data.constants import N_SENSORS


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=1024, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TemporalAttentionBlock(nn.Module):
    """Self-attention along time within each sensor."""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.rpe = RotaryPositionalEmbeddings(dim=d_model//n_heads, max_seq_len=1024, base=10000)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff=4*d_model, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, input_mask: torch.BoolTensor = None):
        # x: [B, T, N, d]
        B, T, N, d = x.shape

        # Reshape to attend only between time steps within each sensor
        z = x.reshape(B*N, T, d)  # (B*N, T, d)

        # Apply temporal positional encoding
        k = z.view(B*N, T, -1, d // self.attn.num_heads)
        k = self.rpe(k)
        k = k.view(B*N, T, d)

        # Make mask
        attn_mask = None
        if input_mask is not None:
            # input_mask: [B, T, N]
            # attn_mask: [B*N, T, T], True for positions not allowed to attend
            # so we exclude the entire cols in the attn_mask
            attn_mask = input_mask.permute(0, 2, 1)
            attn_mask = attn_mask.reshape(B*N, T)
            attn_mask = attn_mask.unsqueeze(1)
            attn_mask = attn_mask.expand(B*N, T, T)
            attn_mask = attn_mask.repeat(self.attn.num_heads, 1, 1)  # (B*N*num_heads, T, T)
        else:
            # Causal mask for temporal attention
            attn_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)

        z2, _ = self.attn(k, k, z, need_weights=False, attn_mask=attn_mask)
        z = self.ln1(z + z2)
        z2 = self.ff(z)
        z = self.ln2(z + z2)
        z = z.view(B, T, N, d)  # [B, T, N, d]

        return z


class SpatialAttentionBlock(nn.Module):
    """Self-attention across sensors within each time step"""
    def __init__(self, d_model, n_heads, sensors_emb, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.sensors_emb = sensors_emb  # (1, N, d)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff=4*d_model, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, input_mask: torch.BoolTensor = None):
        # x: [B, T, N, d]
        B, T, N, d = x.shape

        # Reshape to attend only between spatial sensors within each time step
        z = x.transpose(1, 2)  # [B, N, T, d]
        z = z.reshape(B*T, N, d)  # (B*T, N, d)

        # Apply spatial positional embedding
        z = z + self.sensors_emb  # (B*T, N, d)

        # Make mask
        attn_mask = None
        if input_mask is not None:
            # input_mask: [B, T, N]
            # attn_mask: [B*T, N, N], True for positions not allowed to attend
            # so we exclude the entire cols in the attn_mask
            attn_mask = input_mask.reshape(B*T, N)
            attn_mask = attn_mask.unsqueeze(1)
            attn_mask = attn_mask.expand(B*T, N, N)
            attn_mask = attn_mask.repeat(self.attn.num_heads, 1, 1)  # (B*T*num_heads, N, N)
        else:
            # For spatial attention, we do not apply causal masking
            pass

        z2, _ = self.attn(z, z, z, need_weights=False, attn_mask=attn_mask)
        z = self.ln1(z + z2)
        z2 = self.ff(z)
        z = self.ln2(z + z2)
        z = z.view(B, T, N, d)  # [B, T, N, d]

        return z


class STBlock(nn.Module):
    def __init__(self, d_model, n_heads, sensors_emb, dropout=0.1):
        super().__init__()
        self.temporal = TemporalAttentionBlock(d_model, n_heads, dropout)
        self.spatial  = SpatialAttentionBlock(d_model, n_heads, sensors_emb, dropout)

    def forward(self, x, input_mask: torch.BoolTensor = None):
        x = self.temporal(x, input_mask)
        x = self.spatial(x, input_mask)
        return x
    

class STTransformer(nn.Module):
    """
    Spatial-Temporal Transformer for multivariate time series.
    """
    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()

        # TODO: make better input embeddings 
        # e.g. multi-resolution time convolutions 
        # (pay attention to masking)

        self.val_proj = nn.Linear(1, d_model)
        self.bos_emb = nn.Parameter(torch.randn(1, 1, 1, d_model))
        self.mask_emb = nn.Parameter(torch.randn(1, 1, 1, d_model))
        self.sensors_emb = nn.Parameter(torch.randn(1, N_SENSORS, d_model))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            STBlock(d_model, n_heads, self.sensors_emb, dropout)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self.stm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.tc_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.FloatTensor, input_mask: torch.BoolTensor = None) -> torch.FloatTensor:
        """
        x: [B, T, N] input time series
        input_mask: [B, T, N] input mask
            If provided, True for positions not allowed to attend
        """
        B, _, N = x.shape

        # Input embedding
        x = x.unsqueeze(-1)  # [B, T, N, 1]
        x = self.val_proj(x)  # [B, T, N, d]
        x = self.dropout(x)

        if input_mask is None:
            # TC
            # Append BOS token
            bos = self.bos_emb.expand(B, -1, N, -1)  # [B, 1, N, d]
            x = torch.cat([bos, x], dim=1)  # [B, T+1, N, d]
        else:
            # STM
            # Replace masked values with mask embedding
            mask_emb = self.mask_emb.expand(B, x.size(1), N, -1)  # [B, T+1, N, d]
            x = torch.where(input_mask.unsqueeze(-1), mask_emb, x)  # [B, T+1, N, d]

        # Stacked ST blocks
        for block in self.blocks:
            x = block(x, input_mask)

        # Output head
        x = self.norm(x)
        if input_mask is None:
            # Outputs are 1-step-ahead predictions
            x = self.tc_head(x).squeeze(-1)    # [B, T+1, N]
        else:
            # Outputs are auto-encoding predictions
            x = self.stm_head(x).squeeze(-1)  # [B, T, N]

        return x
