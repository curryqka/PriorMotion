# SPDX-License-Identifier: Apache-2.0
"""Vector prior encoding (VpE) and prior cross-attention (PCA) building blocks."""
import torch
import torch.nn as nn


class SimplePositionEncoding(nn.Module):
    """Learnable row/column positional encoding for the BEV grid; returns (bs, 2*num_feats, h, w)."""

    def __init__(self, num_feats, row_num_embed=50, col_num_embed=50):
        super().__init__()
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)

    def forward(self, mask):
        h, w = mask.shape[-2:]
        x_embed = self.col_embed(torch.arange(w, device=mask.device))
        y_embed = self.row_embed(torch.arange(h, device=mask.device))
        pos = torch.cat((x_embed.unsqueeze(0).repeat(h, 1, 1),
                         y_embed.unsqueeze(1).repeat(1, w, 1)), dim=-1)
        return pos.permute(2, 0, 1).unsqueeze(0).repeat(mask.shape[0], 1, 1, 1)


class SineContinuousPositionalEncoding(nn.Module):
    """Sinusoidal encoding of continuous coordinates: (B, N, D) -> (B, N, D*num_feats)."""

    def __init__(self, num_feats, temperature=10000):
        super().__init__()
        self.num_feats = num_feats
        self.temperature = temperature

    def forward(self, x):
        B, N, D = x.shape
        dim_t = torch.arange(self.num_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)
        pos_x = x[..., None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=3)
        return pos_x.view(B, N, D * self.num_feats)


class MaskedCrossAttention(nn.Module):
    """PCA: BEV features (query) attend to instance tokens (key/value); padded tokens are masked."""

    def __init__(self, embed_dims=256, num_heads=8, dropout=0.0):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dims, eps=1e-5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, query_pos, spatial_shapes):
        residual = query
        query = query + query_pos
        bs = query.shape[0]
        key_padding_mask = (
            torch.arange(spatial_shapes.max(), device=spatial_shapes.device).unsqueeze(0).repeat(bs, 1)
            >= spatial_shapes.unsqueeze(1)
        )
        attn_output, _ = self.multihead_attn(query=query, key=key, value=value, key_padding_mask=key_padding_mask)
        return residual + self.dropout(attn_output)


class VpE(nn.Module):
    """Vector prior encoding (paper Eq. 5): num_grid points sampled along each instance trajectory
    (sinusoidal encoding) + one-hot category + LSTM over the per-frame displacement sequence,
    projected to one token per instance and refined by a Transformer encoder (ISA)."""

    def __init__(self, out_seq_len=20, num_grid=20, cat_num=5, d_m=16,
                 dmodel=256, hidden_dim=2048, nheads=8, nlayers=6):
        super().__init__()
        self.pos_encoder = SineContinuousPositionalEncoding(num_feats=16, temperature=1000)
        self.lstm = nn.LSTM(input_size=2, hidden_size=d_m, num_layers=1, batch_first=True)
        self.map_embedding = nn.Linear(num_grid * 32 + cat_num + out_seq_len * d_m, dmodel)
        layer = nn.TransformerEncoderLayer(d_model=dmodel, nhead=nheads, dim_feedforward=hidden_dim,
                                           dropout=0.1, layer_norm_eps=1e-5, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=nlayers)

    def forward(self, traj_list, disp_seq_list, onehot_list, device=None):
        feats = []
        for traj, dseq, oh in zip(traj_list, disp_seq_list, onehot_list):
            n = traj.shape[0]
            pos = self.pos_encoder(torch.as_tensor(traj, dtype=torch.float32, device=device))
            h, _ = self.lstm(torch.as_tensor(dseq, dtype=torch.float32, device=device))
            feat = torch.cat([pos.reshape(n, -1),
                              torch.as_tensor(oh, dtype=torch.float32, device=device),
                              h.reshape(n, -1)], dim=-1)
            feats.append(self.transformer_encoder(self.map_embedding(feat).unsqueeze(0)).squeeze(0))
        return feats
