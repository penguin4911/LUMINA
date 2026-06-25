"""
utils/xai.py  (LUMINA_0622_revised)

변경 사항 (0622 대비):
    - x_glasso/x_mi 대신 conn_stats (per-node summary stats)에 대해 IG attribution 계산
    - BrainNetWrapper가 roi_feats와 Laplacian을 고정 인자로 받는 구조로 변경됨

저장 내용 (xai_diagnostics.npy, dict):
    {filename: {
        'true_label', 'pred_label',
        'view_weights',           # (num_layers, 6) — 레이어별 6개 뷰 가중치
        'node_attention',         # (num_nodes,) — 노드별 중요도
        'integrated_grads_conn',  # (num_nodes, 4) — conn_stats에 대한 IG
        'original_conn_stats',    # (num_nodes, 4) — [mean_g, std_g, mean_m, std_m]
    }}
"""

import os
import numpy as np
import torch

try:
    from captum.attr import IntegratedGradients
except ImportError:
    raise ImportError("Captum이 필요합니다: pip install captum")

from models.lumina import BrainNetWrapper
from utils.helpers import normalize_meta


def extract_xai_diagnostics(model, roi_feats, val_loader, device, save_path,
                            meta_means=None, meta_stds=None):
    """
    Parameters
    ----------
    model       : 학습 완료된 BrainNet (eval 모드 권장)
    roi_feats   : (N, roi_feat_dim_base) GPU 텐서 — 배치마다 동일
    val_loader  : validation DataLoader
    device      : torch.device
    save_path   : xai_diagnostics.npy를 저장할 디렉토리
    meta_means  : (meta_dim,) numpy array — imputation 평균
    meta_stds   : (meta_dim,) numpy array — 정규화 std
    """
    model.eval()
    results = {}

    for batch in val_loader:
        conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m, labels, meta, paths = batch

        conn_stats = conn_stats.to(device)
        l_ps_g, l_ns_g = l_ps_g.to(device), l_ns_g.to(device)
        l_pd_g, l_nd_g = l_pd_g.to(device), l_nd_g.to(device)
        l_ps_m, l_pd_m = l_ps_m.to(device), l_pd_m.to(device)
        labels = labels.to(device)
        meta_norm = normalize_meta(meta, meta_means, meta_stds, device) if meta_means is not None else None

        with torch.no_grad():
            outputs, _, view_weights, node_weights = model(
                roi_feats, conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                meta=meta_norm
            )
        _, preds = torch.max(outputs, 1)

        # BrainNetWrapper: conn_stats만 변하는 입력, 나머지(meta 포함)는 고정
        fixed_laps = (l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m)
        wrapper = BrainNetWrapper(model, roi_feats, fixed_laps, fixed_meta=meta_norm).to(device).eval()
        ig = IntegratedGradients(wrapper)

        conn_stats.requires_grad_(True)
        attributions = ig.attribute(
            inputs=conn_stats,
            target=preds,
            n_steps=20,
        )
        conn_stats.requires_grad_(False)
        attr_conn_np = attributions.detach().cpu().numpy()  # (B, N, 4)

        v_w = view_weights.detach().cpu().numpy()
        n_w = node_weights.detach().cpu().numpy()

        for i, p in enumerate(paths):
            results[os.path.basename(p)] = {
                'true_label':            labels[i].item(),
                'pred_label':            preds[i].item(),
                'view_weights':          v_w[i],          # (L, 6)
                'node_attention':        n_w[i],           # (N,)
                'integrated_grads_conn': attr_conn_np[i],  # (N, 4)
                'original_conn_stats':   conn_stats[i].cpu().numpy(),  # (N, 4)
            }

    out_file = os.path.join(save_path, "xai_diagnostics.npy")
    np.save(out_file, results)
    print(f"[XAI] 결과 저장 완료: {out_file}")
    return results
