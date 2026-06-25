import os
import torch
import numpy as np
from models.lumina import BrainNet
from models.roi_encoder import build_roi_features
from configs.config import HIDDEN_DIM, NUM_LAYERS, DROPOUT, MODE, ROI_INFO_PATH
from configs.config import ASD_FEATURE_ROOT, ASD_PHENO_ROOT, ADHD_FEATURE_ROOT, ADHD_PHENO_ROOT, ADHD_SITES
from dataloaders.dataset import asd, adhd, META_COLS
from utils.helpers import compute_meta_stats, normalize_meta
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold


def analyze_brain(fold=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 2  # binary: TC vs ASD/ADHD

    print("=========================================================")
    print("🧠extracting🧠")
    print("=========================================================")

    # 1. ROI feature 로드 (train.py와 동일하게)
    roi_feats, roi_meta = build_roi_features(ROI_INFO_PATH)
    roi_feats = roi_feats.to(device)
    roi_feat_dim = roi_meta["roi_feat_dim"] + 4  # +4: conn_stats (mean/std × 2)
    meta_dim = len(META_COLS)

    # 2. 모델 아키텍처 생성
    model = BrainNet(
        roi_feat_dim=roi_feat_dim,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_classes=num_classes,
        dropout=DROPOUT,
        meta_dim=meta_dim,
    ).to(device)

    # 3. 저장된 가중치 불러오기
    model_path = f"./results/models/fold{fold}/bestaccuracy.pth"
    if not os.path.exists(model_path):
        print(f"❌ 에러: {model_path} 파일을 찾을 수 없습니다.")
        print("해결책: train.py를 먼저 실행하세요.")
        return

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ fold{fold} bestaccuracy.pth 가중치 로드 완료.")

    # 4. 데이터 로드
    print("⏳ 환자 뇌 영상 데이터(Validation Set) 불러오는 중...")
    if MODE == "ADHD":
        raw_ds = adhd(ADHD_FEATURE_ROOT, ADHD_PHENO_ROOT, ADHD_SITES)
    else:
        raw_ds = asd(ASD_FEATURE_ROOT, ASD_PHENO_ROOT)

    all_paths  = np.array([s[0] for s in raw_ds.samples])
    all_labels = np.array([s[1] for s in raw_ds.samples])
    all_sites  = np.array([s[3] for s in raw_ds.samples])
    strat_keys = np.array([f"{site}_{label}" for site, label in zip(all_sites, all_labels)])

    # train.py와 동일한 split (n_splits=4, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(all_paths, strat_keys))
    train_indices, val_indices = splits[fold]

    # fold별 meta 정규화 통계 (training set 기준)
    meta_means, meta_stds = compute_meta_stats(raw_ds, train_indices)

    val_loader = DataLoader(Subset(raw_ds, val_indices), batch_size=32, shuffle=False)

    # 5. Attention 가중치 추출
    all_attentions = []
    print("🔍 모델 내부의 GNN Attention(집중도) 메커니즘을 분석 중입니다...")

    with torch.no_grad():
        for conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m, labels, meta, _ in val_loader:
            conn_stats = conn_stats.to(device)
            l_ps_g, l_ns_g = l_ps_g.to(device), l_ns_g.to(device)
            l_pd_g, l_nd_g = l_pd_g.to(device), l_nd_g.to(device)
            l_ps_m, l_pd_m = l_ps_m.to(device), l_pd_m.to(device)
            meta_norm = normalize_meta(meta, meta_means, meta_stds, device)

            _, _, _, node_weights = model(
                roi_feats, conn_stats,
                l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                meta=meta_norm,
            )
            all_attentions.append(node_weights.cpu().numpy())

    # 6. 전체 환자들의 중요도 평균 계산
    all_attentions = np.concatenate(all_attentions, axis=0)
    avg_attention = np.mean(all_attentions, axis=0)

    # 7. 정렬 및 출력
    n_nodes = avg_attention.shape[0]
    top_indices = np.argsort(avg_attention)[::-1][:n_nodes]

    print(f"\n=========top ROIs (fold{fold})=========")
    print("---------------------------------------------------------")
    print(" 순위 | Schaefer 400 노드 번호 | 중요도 점수 (Attention)")
    print("---------------------------------------------------------")
    for rank, idx in enumerate(top_indices[:20]):  # 상위 20개만 출력
        print(f" {rank+1:2d}위 |      Node Index [{idx:3d}]   |    {avg_attention[idx]:.4f}")
    print("---------------------------------------------------------")
    print("\n💡 해석 팁:")
    print("1. 중요도 점수가 높을수록 모델이 그 부위의 fMRI 연결성을 보고 자폐 여부를 판단했다는 뜻입니다.")
    print("2. 이 번호(0~399)는 Schaefer 400 아틀라스 기준입니다.")

    return avg_attention


if __name__ == "__main__":
    analyze_brain(fold=0)

