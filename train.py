import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

try:
    from captum.attr import IntegratedGradients
except ImportError:
    print("Captum is not installed. Please run: pip install captum")
    sys.exit(1)

from configs.config import (
    DEVICE, MODE, BATCH_SIZE, EPOCHS, HIDDEN_DIM, NUM_LAYERS,
    DROPOUT, LR, WD, KEEP_RATIO,
    SAVE_DIR, CSV_DIR, ROI_INFO_PATH,
    ASD_FEATURE_ROOT, ASD_PHENO_ROOT,
    ADHD_FEATURE_ROOT, ADHD_PHENO_ROOT, ADHD_SITES,
)
from utils.helpers import seed_everything, Tee, HeterogeneityPreservingLoss, compute_meta_stats, normalize_meta
from utils.xai import extract_xai_diagnostics
from dataloaders.dataset import asd, adhd, META_COLS
from models.lumina import BrainNet
from models.roi_encoder import build_roi_features


# ---------------------------------------------------------------------------
# 손실 함수
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_prob = F.log_softmax(inputs, dim=-1)
        prob = torch.exp(log_prob)
        return F.nll_loss(
            ((1 - prob) ** self.gamma) * log_prob,
            targets,
            weight=self.weight,
            reduction=self.reduction,
        )


# ---------------------------------------------------------------------------
# 유틸리티
# ---------------------------------------------------------------------------

def binarize(labels):
    """멀티클래스 레이블을 TC(0) vs 질환(1)으로 변환."""
    return [1 if y > 0 else 0 for y in labels]



# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------

def evaluate_and_save(model, roi_feats, val_loader, model_path, title_prefix, save_path,
                      meta_means=None, meta_stds=None):
    """학습된 가중치를 불러와 val_loader로 평가하고 결과를 CSV/txt로 저장."""
    if not os.path.exists(model_path):
        return
    print(f"\n--- Evaluating {title_prefix} ---")
    model.load_state_dict(torch.load(model_path))
    model.eval()

    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m, labels, meta, _ in val_loader:
            conn_stats = conn_stats.to(DEVICE)
            l_ps_g, l_ns_g = l_ps_g.to(DEVICE), l_ns_g.to(DEVICE)
            l_pd_g, l_nd_g = l_pd_g.to(DEVICE), l_nd_g.to(DEVICE)
            l_ps_m, l_pd_m = l_ps_m.to(DEVICE), l_pd_m.to(DEVICE)
            labels = labels.to(DEVICE)
            meta_norm = normalize_meta(meta, meta_means, meta_stds, DEVICE) if meta_means is not None else None

            outputs, _, _, _ = model(roi_feats, conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                                     meta=meta_norm)
            _, predicted = torch.max(outputs.data, 1)
            probs = F.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    cm_bin = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    print(f"Confusion Matrix:\n{cm_bin}")

    try:
        auroc = roc_auc_score(all_labels, all_probs)
        print(f"AUROC: {auroc:.4f}")
        with open(os.path.join(save_path, f"{title_prefix}_auroc.txt"), "w") as f:
            f.write(str(auroc))
    except Exception as e:
        print(f"Error calculating AUROC: {e}")

    report = classification_report(all_labels, all_preds, target_names=["TC", MODE], output_dict=True)
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(save_path, f"{title_prefix}_final_report.csv")
    )


# ---------------------------------------------------------------------------
# 메인 학습 루프
# ---------------------------------------------------------------------------

def main():
    seed_everything(4)
    print(f"Running LUMINA_revised (ROI-feature node embedding). Device: {DEVICE}")
    os.makedirs(CSV_DIR, exist_ok=True)

    # ROI feature: 학습 전 한 번만 로드, GPU에 상주
    roi_feats, roi_meta = build_roi_features(ROI_INFO_PATH)
    roi_feats = roi_feats.to(DEVICE)  # (N, roi_feat_dim_base)
    roi_feat_dim = roi_meta["roi_feat_dim"] + 4  # +4: conn_stats (mean/std × 2)
    meta_dim = len(META_COLS)  # AGE_AT_SCAN, SEX, FIQ
    print(f"ROI feature dim (base): {roi_meta['roi_feat_dim']}, total w/ conn_stats: {roi_feat_dim}")
    print(f"Meta dim: {meta_dim} ({META_COLS})")

    if MODE == "ADHD":
        raw_ds = adhd(ADHD_FEATURE_ROOT, ADHD_PHENO_ROOT, ADHD_SITES)
    else:
        raw_ds = asd(ASD_FEATURE_ROOT, ASD_PHENO_ROOT)

    all_paths  = np.array([s[0] for s in raw_ds.samples])
    all_labels = np.array([s[1] for s in raw_ds.samples])
    all_sites  = np.array([s[3] for s in raw_ds.samples])
    strat_keys = np.array([f"{site}_{label}" for site, label in zip(all_sites, all_labels)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold_idx, (train_indices, val_indices) in enumerate(skf.split(all_paths, strat_keys)):
        print(f"\n================ FOLD {fold_idx} ================")
        writer = SummaryWriter(log_dir=os.path.join("runs", f"fold{fold_idx}"))

        pd.DataFrame({'path': all_paths[val_indices]}).to_csv(
            os.path.join(CSV_DIR, f"fold{fold_idx}.csv"), index=False
        )

        current_save_dir = os.path.join(SAVE_DIR, f"fold{fold_idx}")
        os.makedirs(current_save_dir, exist_ok=True)
        sys.stdout = Tee(os.path.join(current_save_dir, f"training_log_Fold{fold_idx}.txt"))

        train_loader = DataLoader(Subset(raw_ds, train_indices), batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
        val_loader   = DataLoader(Subset(raw_ds, val_indices),   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        targets_train = all_labels[train_indices]
        num_classes   = 2  # binary: TC vs ASD/ADHD

        # fold별 메타데이터 imputation 통계 (training set 기준)
        meta_means, meta_stds = compute_meta_stats(raw_ds, train_indices)
        print(f"Meta means: {dict(zip(META_COLS, meta_means.round(3)))}")

        raw_weights      = len(train_indices) / (num_classes * np.bincount(targets_train, minlength=num_classes) + 1e-6)
        smoothed_weights = np.sqrt(raw_weights)
        class_weights    = torch.tensor(smoothed_weights, dtype=torch.float).to(DEVICE)

        model = BrainNet(
            roi_feat_dim=roi_feat_dim,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            num_classes=num_classes,
            dropout=DROPOUT,
            meta_dim=meta_dim,
        ).to(DEVICE)

        optimizer      = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        criterion      = FocalLoss(weight=class_weights, gamma=2.0)
        push_criterion = HeterogeneityPreservingLoss(margin=0.5).to(DEVICE)
        push_lambda    = 0.1
        scheduler      = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_final_acc = 0.0
        min_loss       = float('inf')

        for epoch in range(EPOCHS):
            model.train()
            total_loss = 0

            for conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m, labels, meta, _ in train_loader:
                conn_stats = conn_stats.to(DEVICE)
                l_ps_g, l_ns_g = l_ps_g.to(DEVICE), l_ns_g.to(DEVICE)
                l_pd_g, l_nd_g = l_pd_g.to(DEVICE), l_nd_g.to(DEVICE)
                l_ps_m, l_pd_m = l_ps_m.to(DEVICE), l_pd_m.to(DEVICE)
                labels = labels.to(DEVICE)
                meta_norm = normalize_meta(meta, meta_means, meta_stds, DEVICE)
                optimizer.zero_grad()

                outputs, latent, _, _ = model(roi_feats, conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                                              meta=meta_norm)
                ce_loss   = criterion(outputs, labels)
                push_loss = push_criterion(latent, labels)
                loss = ce_loss + push_lambda * push_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation
            model.eval()
            val_correct = val_total = 0
            val_ce_loss = val_push_loss = 0.0
            with torch.no_grad():
                for conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m, labels, meta, _ in val_loader:
                    conn_stats = conn_stats.to(DEVICE)
                    l_ps_g, l_ns_g = l_ps_g.to(DEVICE), l_ns_g.to(DEVICE)
                    l_pd_g, l_nd_g = l_pd_g.to(DEVICE), l_nd_g.to(DEVICE)
                    l_ps_m, l_pd_m = l_ps_m.to(DEVICE), l_pd_m.to(DEVICE)
                    labels = labels.to(DEVICE)
                    meta_norm = normalize_meta(meta, meta_means, meta_stds, DEVICE)

                    outputs, latent, _, _ = model(roi_feats, conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m,
                                                  meta=meta_norm)
                    val_ce_loss   += criterion(outputs, labels).item()
                    val_push_loss += push_criterion(latent, labels).item()

                    _, predicted = torch.max(outputs.data, 1)
                    val_total   += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            val_ce_loss   /= len(val_loader)
            val_push_loss /= len(val_loader)
            val_acc        = 100 * val_correct / val_total
            scheduler.step(val_ce_loss)

            writer.add_scalar('Loss/Train',    total_loss / len(train_loader), epoch)
            writer.add_scalar('Loss/Val_CE',   val_ce_loss,                    epoch)
            writer.add_scalar('Loss/Val_Push', val_push_loss,                  epoch)
            writer.add_scalar('Accuracy/Val',  val_acc,                        epoch)
            for name, param in model.named_parameters():
                writer.add_histogram(f'Weights/{name}', param.data, epoch)
                if param.grad is not None:
                    writer.add_histogram(f'Gradients/{name}', param.grad, epoch)

            print(f"Fold {fold_idx} | Epoch {epoch+1:03d}: "
                  f"Train Loss {total_loss/len(train_loader):.4f} | "
                  f"Val CE {val_ce_loss:.4f} | Val Push {val_push_loss:.4f} | Val Acc {val_acc:.2f}%")

            if val_acc > best_final_acc:
                best_final_acc = val_acc
                torch.save(model.state_dict(), os.path.join(current_save_dir, "bestaccuracy.pth"))
            if val_ce_loss < min_loss:
                min_loss = val_ce_loss
                torch.save(model.state_dict(), os.path.join(current_save_dir, "recentminimumloss.pth"))

        evaluate_and_save(model, roi_feats, val_loader, os.path.join(current_save_dir, "bestaccuracy.pth"),
                          "BESTACC", current_save_dir, meta_means, meta_stds)
        evaluate_and_save(model, roi_feats, val_loader, os.path.join(current_save_dir, "recentminimumloss.pth"),
                          "MINLOSS", current_save_dir, meta_means, meta_stds)

        print(f"\n--- Extracting XAI Diagnostics for Fold {fold_idx} ---")
        model.load_state_dict(torch.load(os.path.join(current_save_dir, "bestaccuracy.pth")))
        extract_xai_diagnostics(model, roi_feats, val_loader, DEVICE, current_save_dir,
                                meta_means=meta_means, meta_stds=meta_stds)

        del model, optimizer, criterion, scheduler
        writer.close()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
