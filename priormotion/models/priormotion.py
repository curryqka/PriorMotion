# SPDX-License-Identifier: Apache-2.0
# Note: this module depends at runtime on AGPL-3.0-or-later primitives in
# priormotion.models.motionnet_blocks (derived from MERL MotionNet). See LICENSE.
"""PriorMotion: generative class-agnostic motion prediction with raster-vector motion field priors.

Training uses the future branch: scene GT (and, with RVpE, the raster/vector priors) is encoded
into a future posterior that replaces the observation prior when sampling the latent. Inference
samples from the observation prior only, so the RVpE modules are training-time components.
"""
from collections import OrderedDict
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

from priormotion.models.motionnet_blocks import HEIGHT_FEAT, STPN, CellClassification, StateEstimation
from priormotion.models.prior_encoders import MaskedCrossAttention, SimplePositionEncoding, VpE

CAT_NUM = 5


class RpE(nn.Module):
    """Raster prior encoding (paper Eq. 2-4). Local branch: 1x1 3D conv on the motion field folded
    over time plus 1x1 2D conv on [C, S]; global branch: downsampled motion field -> temporal
    self-attention (TSA) -> add [C, S] -> spatial self-attention (SSA). rho fuses the two branches."""

    def __init__(self, out_seq_len=20, channels=32, global_size=32, nheads=4):
        super().__init__()
        self.out_seq_len = out_seq_len
        self.global_size = global_size
        self.channels = channels
        self.local_m = nn.Conv3d(2, 8, 1)
        self.local_m_proj = nn.Conv2d(8 * out_seq_len, channels, 1)
        self.local_cs = nn.Conv2d(CAT_NUM + 2, channels, 1)
        self.local_fuse = nn.Conv2d(channels * 2, channels, 1)
        self.global_m_proj = nn.Conv3d(2, channels, 1)
        self.tsa = nn.MultiheadAttention(channels, nheads, batch_first=True)
        self.global_cs = nn.Conv2d(CAT_NUM + 2, channels, 1)
        self.ssa = nn.MultiheadAttention(channels, nheads, batch_first=True)
        self.global_out = nn.Conv2d(channels, channels, 1)
        self.rho = nn.Parameter(torch.tensor(0.5))

    def forward(self, scene_gt):
        B, _, H, W = scene_gt.shape
        T = self.out_seq_len
        c = scene_gt[:, :CAT_NUM]
        m = scene_gt[:, CAT_NUM:CAT_NUM + 2 * T].view(B, T, 2, H, W)
        s = scene_gt[:, CAT_NUM + 2 * T:]

        fm = self.local_m(m.permute(0, 2, 1, 3, 4))           # (B,8,T,H,W)
        fm = self.local_m_proj(fm.reshape(B, 8 * T, H, W))    # fold time into channels (Eq. 2)
        fcs = self.local_cs(torch.cat([c, s], dim=1))
        f_local = self.local_fuse(torch.cat([fm, fcs], dim=1))

        G = self.global_size
        mg = F.adaptive_avg_pool2d(m.reshape(B * T, 2, H, W), G).view(B, T, 2, G, G)
        g = self.global_m_proj(mg.permute(0, 2, 1, 3, 4)).reshape(B, self.channels, T, G, G)
        tokens = g.permute(0, 3, 4, 2, 1).reshape(B * G * G, T, self.channels)
        tokens, _ = self.tsa(tokens, tokens, tokens)
        f_gm = tokens.mean(dim=1).view(B, G, G, self.channels).permute(0, 3, 1, 2)
        f_gcs = f_gm + self.global_cs(F.adaptive_avg_pool2d(torch.cat([c, s], dim=1), G))
        seq = f_gcs.flatten(2).permute(0, 2, 1)               # (B, G*G, C)
        seq, _ = self.ssa(seq, seq, seq, need_weights=False)
        f_global = self.global_out(seq.permute(0, 2, 1).view(B, self.channels, G, G))
        f_global = F.interpolate(f_global, size=(H, W), mode="bilinear", align_corners=False)

        rho = torch.sigmoid(self.rho)
        return rho * f_global + (1 - rho) * f_local


class MotionPredictionV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.conv1_5 = nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 2, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(64)
        self.bn1_5 = nn.BatchNorm2d(32)

    def forward(self, x):
        b, seq, c, h, w = x.size()
        x = x.view(b * seq, c, h, w)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.interpolate(x, scale_factor=(2, 2))
        x = F.relu(self.bn1_5(self.conv1_5(x)))
        x = F.interpolate(x, scale_factor=(2, 2))
        return self.conv2(x)


class ConvFuser(nn.Sequential):
    def __init__(self, in_channels: List[int], out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(sum(in_channels), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        return super().forward(torch.cat(inputs, dim=1))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2, bias=bias)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class Bottleneck(nn.Module):
    """Residual bottleneck block (same in/out channels)."""

    def __init__(self, in_channels, kernel_size=3, dropout=0.0):
        super().__init__()
        mid = in_channels // 2
        self.layers = nn.Sequential(OrderedDict([
            ('conv_down_project', nn.Conv2d(in_channels, mid, kernel_size=1, bias=False)),
            ('abn_down_project', nn.Sequential(nn.BatchNorm2d(mid), nn.ReLU(inplace=True))),
            ('conv', nn.Conv2d(mid, mid, kernel_size=kernel_size, bias=False, padding=kernel_size // 2)),
            ('abn', nn.Sequential(nn.BatchNorm2d(mid), nn.ReLU(inplace=True))),
            ('conv_up_project', nn.Conv2d(mid, in_channels, kernel_size=1, bias=False)),
            ('abn_up_project', nn.Sequential(nn.BatchNorm2d(in_channels), nn.ReLU(inplace=True))),
            ('dropout', nn.Dropout2d(p=dropout)),
        ]))

    def forward(self, x):
        return self.layers(x) + x


class SpatialGRU(nn.Module):
    """Convolutional GRU over (B, T, C, H, W)."""

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.conv_update = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size=3, bias=True, padding=1)
        self.conv_reset = nn.Conv2d(input_size + hidden_size, hidden_size, kernel_size=3, bias=True, padding=1)
        self.conv_state_tilde = ConvBlock(input_size + hidden_size, hidden_size, kernel_size=3, bias=False)

    def forward(self, x, state=None):
        assert x.dim() == 5, 'input must be BxTxCxHxW'
        b, timesteps, c, h, w = x.size()
        assert c == self.input_size, f'feature sizes must match, got input {c}'
        state = torch.zeros(b, self.hidden_size, h, w, device=x.device) if state is None else state
        outputs = []
        for t in range(timesteps):
            state = self.gru_cell(x[:, t], state)
            outputs.append(state)
        return torch.stack(outputs, dim=1)

    def gru_cell(self, x, state):
        x_and_state = torch.cat([x, state], dim=1)
        update_gate = torch.sigmoid(self.conv_update(x_and_state))
        reset_gate = torch.sigmoid(self.conv_reset(x_and_state))
        state_tilde = self.conv_state_tilde(torch.cat([x, (1.0 - reset_gate) * state], dim=1))
        return (1.0 - update_gate) * state + update_gate * state_tilde


class FuturePrediction(nn.Module):
    """SGRU autoregressive feature generation: input (b, n_future, c, h, w), hidden state (b, c, h, w)."""

    def __init__(self, in_channels, latent_dim, n_gru_blocks=3, n_res_layers=3):
        super().__init__()
        self.spatial_grus = nn.ModuleList()
        self.res_blocks = nn.ModuleList()
        for i in range(n_gru_blocks):
            self.spatial_grus.append(SpatialGRU(latent_dim if i == 0 else in_channels, in_channels))
            self.res_blocks.append(nn.Sequential(*[Bottleneck(in_channels) for _ in range(n_res_layers)]))

    def forward(self, x, hidden_state):
        for gru, res in zip(self.spatial_grus, self.res_blocks):
            x = gru(x, hidden_state)
            b, n_future, c, h, w = x.shape
            x = res(x.view(b * n_future, c, h, w)).view(b, n_future, c, h, w)
        return x


class SimpleVAE(nn.Module):
    """Spatial latent encoder: stride-2 conv stack, 1x1 convs for mu / log_var."""

    def __init__(self, in_channels: int, latent_dim: int, hidden_dims: List[int],
                 min_log_sigma: float = -5., max_log_sigma: float = 5.) -> None:
        super().__init__()
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma
        modules = []
        for h_dim in hidden_dims:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, h_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(h_dim),
                nn.LeakyReLU()))
            in_channels = h_dim
        self.encoder = nn.Sequential(*modules)
        self.conv_mu = nn.Conv2d(hidden_dims[-1], latent_dim, kernel_size=1)
        self.conv_var = nn.Conv2d(hidden_dims[-1], latent_dim, kernel_size=1)

    def forward(self, x):
        h = self.encoder(x)
        mu = self.conv_mu(h)
        log_var = torch.clamp(self.conv_var(h), self.min_log_sigma, self.max_log_sigma)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * log_var)
        return z, mu, log_var


class PriorMotion(nn.Module):
    """PriorMotion with the DSpG generator and (optionally) the RVpE training priors.

    forward(bevs) samples from the observation prior (inference). forward(bevs, scene_gt,
    instance_info) is the training path: the future posterior is conditioned on scene GT, and
    with use_rvpe on the raster (RpE) and vector (VpE + PCA) priors fused as in Eq. 7.
    """

    def __init__(self, out_seq_len=20, motion_category_num=2, height_feat_size=HEIGHT_FEAT,
                 use_rvpe=True, num_grid=20, use_checkpoint=True):
        super().__init__()
        self.out_seq_len = out_seq_len
        self.use_rvpe = use_rvpe
        self.use_checkpoint = use_checkpoint
        vae_hidden = [32, 64, 128, 256]                        # 16x16 latent for a 256x256 BEV

        self.stpn = STPN(height_feat_size=height_feat_size)
        self.cell_classify = CellClassification()
        self.motion_pred = MotionPredictionV2()
        self.state_classify = StateEstimation(motion_category_num=motion_category_num)

        self.present_distrubution = SimpleVAE(in_channels=32, latent_dim=32, hidden_dims=vae_hidden)
        self.future_distrubution = SimpleVAE(in_channels=32 + CAT_NUM + 2 * out_seq_len + 2, latent_dim=32,
                                             hidden_dims=vae_hidden)
        self.future_prediction = FuturePrediction(in_channels=32 * 4, latent_dim=32 * 4)

        if use_rvpe:
            self.rpe = RpE(out_seq_len=out_seq_len)
            self.vpe = VpE(out_seq_len=out_seq_len, num_grid=num_grid, cat_num=CAT_NUM,
                           dmodel=32, hidden_dim=256, nheads=4)
            self.bev_pos_encoding = SimplePositionEncoding(num_feats=16, row_num_embed=256, col_num_embed=256)
            self.pca = MaskedCrossAttention(embed_dims=32, num_heads=8, dropout=0.2)
            self.prior_fuser = ConvFuser(in_channels=[32, 32, 32], out_channels=32)

    def _rvpe_fuse(self, x, scene_gt, instance_info):
        """B_prior = fuser([B, P_R, PCA(q=B, kv=P_V)]) (Eq. 7). PCA is zero when a sample has fewer than two instances."""
        B = x.size(0)
        p_r = self.rpe(scene_gt)
        pca_map = torch.zeros_like(x)
        if instance_info is not None:
            traj, disp_seq, onehot = instance_info
            if all(t.shape[0] >= 2 for t in traj):
                ins_feat = self.vpe(traj, disp_seq, onehot, device=x.device)
                shapes = torch.tensor([f.shape[0] for f in ins_feat], device=x.device)
                max_n = int(shapes.max())
                ins_feat = torch.stack([torch.cat([f, f.new_zeros(max_n - f.shape[0], f.shape[1])]) for f in ins_feat])
                bev = x.flatten(2).permute(0, 2, 1)
                bev_pos = self.bev_pos_encoding(torch.zeros(B, 256, 256, device=x.device)).flatten(2).permute(0, 2, 1)
                pca_out = self.pca(bev, ins_feat, ins_feat, query_pos=bev_pos, spatial_shapes=shapes)
                pca_map = pca_out.permute(0, 2, 1).reshape(B, 32, 256, 256)
        return self.prior_fuser([x, p_r, pca_map])

    def forward(self, bevs, scene_gt=None, instance_info=None):
        bevs = bevs.permute(0, 1, 4, 2, 3)                    # (batch, seq, z, h, w)
        x, x_6, _ = self.stpn(bevs)

        z, present_mu, present_log_sigma = self.present_distrubution(x)
        vae_dict = None
        if scene_gt is not None:
            feat = self._rvpe_fuse(x, scene_gt, instance_info) if self.use_rvpe else x
            z, future_mu, future_log_sigma = self.future_distrubution(torch.cat([feat, scene_gt], dim=1))
            vae_dict = {'present_mu': present_mu, 'present_log_sigma': present_log_sigma,
                        'future_mu': future_mu, 'future_log_sigma': future_log_sigma}

        _, _, gauss_h, gauss_w = z.shape
        sample = z.unsqueeze(1).repeat(1, self.out_seq_len, 4, 4, 4)
        if self.use_checkpoint and self.training:
            # the T=20 SGRU unroll needs >40 GB of activations; recompute in backward instead
            disp_feat = cp.checkpoint(self.future_prediction, sample, x_6, use_reentrant=False)
        else:
            disp_feat = self.future_prediction(sample, x_6)

        bev = z.repeat(1, 1, x.size(-2) // gauss_h, x.size(-1) // gauss_w) + x
        cell_class_pred = self.cell_classify(bev)
        state_class_pred = self.state_classify(bev)
        disp = self.motion_pred(disp_feat).view(-1, 2, x.size(-2), x.size(-1))
        return disp, cell_class_pred, state_class_pred, vae_dict
