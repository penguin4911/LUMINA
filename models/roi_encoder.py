"""
models/roi_encoder.py

roi_info.csv를 읽어 (N, roi_feat_dim) 크기의 ROI feature 텐서를 생성합니다.
인코딩:
    - hemisphere : binary  1 dim
    - network    : one-hot 7 dim  (Vis, SomMot, DorsAttn, SalVentAttn, Limbic, Cont, Default)
    - subregion  : one-hot  dim  (CSV에 존재하는 고유 subregion 수)

반환 텐서는 학습 시작 전 한 번만 만들어 GPU에 올리고,
배치마다 expand해서 BrainNet에 전달합니다.
"""

import pandas as pd
import torch
import torch.nn.functional as F

# 7 네트워크 순서 고정 (one-hot 인덱스 일관성 유지)
NETWORK_ORDER = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def build_roi_features(roi_csv_path: str) -> tuple[torch.Tensor, dict]:
    """
    Parameters
    ----------
    roi_csv_path : str
        generate_roi_info.py 가 생성한 roi_info.csv 경로

    Returns
    -------
    roi_feats : torch.Tensor  shape (N, roi_feat_dim)
        roi_feat_dim = 1 (hemisphere) + 7 (network) + num_subregions (subregion)
    meta : dict
        {'roi_feat_dim': int, 'subregion_vocab': list[str]}
        XAI나 디버깅에 활용
    """
    df = pd.read_csv(roi_csv_path)
    df = df[df["roi_index"] > 0]  # 배경(index 0) 제거
    df = df.sort_values("roi_index").reset_index(drop=True)  # 0-indexed 순서 보장
    N = len(df)

    # 1. Hemisphere  (Left=0, Right=1)
    hemi = torch.tensor(
        (df["hemisphere"] == "Right").astype(float).values,
        dtype=torch.float
    ).unsqueeze(1)  # (N, 1)

    # 2. Network one-hot  (7 dim, 고정 순서)
    net_indices = df["network"].map(
        {name: i for i, name in enumerate(NETWORK_ORDER)}
    ).fillna(0).astype(int).values
    net_onehot = F.one_hot(
        torch.tensor(net_indices, dtype=torch.long),
        num_classes=len(NETWORK_ORDER)
    ).float()  # (N, 7)

    # 3. Subregion one-hot  (가변 dim)
    df["subregion"] = df["subregion"].fillna("Unknown")  # NaN → "Unknown"
    subregion_vocab = sorted(df["subregion"].unique().tolist())
    sub2idx = {s: i for i, s in enumerate(subregion_vocab)}
    sub_indices = df["subregion"].map(sub2idx).fillna(0).astype(int).values
    sub_onehot = F.one_hot(
        torch.tensor(sub_indices, dtype=torch.long),
        num_classes=len(subregion_vocab)
    ).float()  # (N, num_subregions)

    roi_feats = torch.cat([hemi, net_onehot, sub_onehot], dim=1)  # (N, roi_feat_dim)

    meta = {
        "roi_feat_dim":    roi_feats.shape[1],
        "num_nodes":       N,
        "subregion_vocab": subregion_vocab,
        "network_order":   NETWORK_ORDER,
    }
    print(f"[ROI Encoder] N={N}, roi_feat_dim={roi_feats.shape[1]} "
          f"(1 hemi + 7 network + {len(subregion_vocab)} subregion)")
    return roi_feats, meta
