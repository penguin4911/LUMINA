"""
models/lumina.py  (LUMINA_0622_revised)

변경 사항 (0622 대비):
    - BrainNet의 초기 node embedding이 x_glasso/x_mi full row가 아닌
      ROI feature (hemisphere + network + subregion) +
      per-node connectivity summary stats (mean/std of glasso and MI rows) 로 변경됨.
    - 덕분에 num_nodes에 embedding 크기가 의존하지 않아
      100/200/300/400 ROI 해상도를 동일 모델 구조로 지원 가능.
    - x_glasso, x_mi는 더 이상 forward에 직접 전달되지 않으며,
      Laplacian 구성과 per-node stats 계산(전처리 시점)에만 사용됨.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.layers import NeuroGraphBlock, NodeAttentionPooling


class BrainNet(nn.Module):
    def __init__(self, roi_feat_dim, hidden_dim=64, num_layers=1, num_classes=2,
                 dropout=0.3, meta_dim=0):
        """
        Parameters
        ----------
        roi_feat_dim : int
            roi_encoder.build_roi_features() 가 반환하는 feature 차원
            + 4 (connectivity stats: mean/std of glasso and MI rows)
        hidden_dim   : int
        num_layers   : int
        num_classes  : int
        dropout      : float
        meta_dim     : int
            피험자 메타데이터 차원 (AGE, SEX, FIQ 등). 0이면 메타 미사용.
        """
        super().__init__()
        self.embedding = nn.Linear(roi_feat_dim, hidden_dim)
        self.layers = nn.ModuleList([
            NeuroGraphBlock(hidden_dim, dropout=dropout - 0.1)
            for _ in range(num_layers)
        ])
        self.pooling = NodeAttentionPooling(hidden_dim)

        # 메타데이터 인코더: pooling 이후 concat
        self.meta_dim = meta_dim
        if meta_dim > 0:
            meta_hidden = hidden_dim // 2
            self.meta_proj = nn.Sequential(
                nn.Linear(meta_dim, meta_hidden),
                nn.SiLU(),
            )
            classifier_in = hidden_dim + meta_hidden
        else:
            self.meta_proj = None
            classifier_in = hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, roi_feats, conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                meta=None):
        """
        Parameters
        ----------
        roi_feats  : (N, roi_feat_dim_base) or (B, N, roi_feat_dim_base)
        conn_stats : (B, N, 4)
        l_*        : (B, N, N)  Laplacian 6종
        meta       : (B, meta_dim) or None  — 피험자 메타데이터 (정규화 완료 상태)
        """
        B = conn_stats.size(0)

        # roi_feats broadcast: (N, D) → (B, N, D)
        if roi_feats.dim() == 2:
            roi_feats = roi_feats.unsqueeze(0).expand(B, -1, -1)

        # ROI feature + connectivity stats 결합 후 embedding
        x = torch.cat([roi_feats, conn_stats], dim=-1)  # (B, N, roi_feat_dim)
        x = self.embedding(x)                            # (B, N, hidden_dim)

        all_view_weights = []
        for layer in self.layers:
            x, v_weights = layer(x, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m)
            all_view_weights.append(v_weights)
        stacked_view_weights = torch.stack(all_view_weights, dim=1)  # (B, L, 6)

        feat, node_weights = self.pooling(x)  # (B, hidden_dim)

        # 메타데이터 concat (있을 경우)
        if self.meta_proj is not None and meta is not None:
            meta_feat = self.meta_proj(meta)          # (B, meta_hidden)
            feat = torch.cat([feat, meta_feat], dim=-1)  # (B, hidden_dim + meta_hidden)

        # latent 추출 (XAI용): classifier 마지막 layer 직전까지
        latent = feat
        for i in range(len(self.classifier) - 1):
            latent = self.classifier[i](latent)

        out = self.classifier[-1](latent)
        return out, latent, stacked_view_weights, node_weights


class BrainNetWrapper(nn.Module):
    """Captum IntegratedGradients 용 wrapper.
    conn_stats (per-node connectivity summary)에 대해 attribution을 계산합니다.
    roi_feats, Laplacian, meta는 고정 인자로 처리합니다.
    """
    def __init__(self, original_model, roi_feats, fixed_laplacians, fixed_meta=None):
        """
        roi_feats        : (N, roi_feat_dim_base) — GPU 텐서
        fixed_laplacians : tuple of 6 Laplacian tensors (l_ps_g, ..., l_pd_m)
        fixed_meta       : (B, meta_dim) GPU 텐서 또는 None
        """
        super().__init__()
        self.model = original_model
        self.register_buffer("roi_feats", roi_feats)
        self.fixed_laplacians = fixed_laplacians
        self.fixed_meta = fixed_meta

    def forward(self, conn_stats):
        B = conn_stats.size(0)
        # IG가 내부적으로 배치를 n_steps배로 불리므로 Laplacian/meta도 repeat으로 맞춤
        orig_B = self.fixed_laplacians[0].size(0)
        n_repeat = B // orig_B
        expanded_laps = tuple(l.repeat(n_repeat, 1, 1) for l in self.fixed_laplacians)
        expanded_meta = self.fixed_meta.repeat(n_repeat, 1) if self.fixed_meta is not None else None
        out, _, _, _ = self.model(
            self.roi_feats, conn_stats, *expanded_laps, meta=expanded_meta
        )
        return out
