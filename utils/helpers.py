import os
import sys
import random
import torch
import numpy as np

class Tee:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, 'w', encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self): 
        self.terminal.flush()
        self.log.flush()
    def close(self): 
        self.log.close()

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def mixup_data(x, y, alpha=1.0, use_cuda=True):
    if alpha > 0: 
        lam = np.random.beta(alpha, alpha)
    else: 
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).cuda() if use_cuda else torch.randperm(batch_size)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam, index

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

def compute_meta_stats(dataset, indices):
    """training set indices에서 메타데이터의 mean/std 계산 (NaN 제외)."""
    metas = np.array([dataset.samples[i][2] for i in indices])  # (N, meta_dim)
    means = np.nanmean(metas, axis=0)
    stds  = np.nanstd(metas, axis=0) + 1e-8
    return means, stds


def normalize_meta(meta_tensor, means, stds, device):
    """NaN → training mean으로 imputation 후 z-score 정규화."""
    meta_np = meta_tensor.cpu().numpy().copy()
    for col_idx in range(meta_np.shape[1]):
        nan_mask = np.isnan(meta_np[:, col_idx])
        meta_np[nan_mask, col_idx] = means[col_idx]
    meta_norm = (meta_np - means) / stds
    return torch.tensor(meta_norm, dtype=torch.float32).to(device)


class HeterogeneityPreservingLoss(torch.nn.Module):
    def __init__(self, margin=0.0):
        super(HeterogeneityPreservingLoss, self).__init__()
        self.margin = margin

    def forward(self, z, y):
        # Normalize embeddings
        z = torch.nn.functional.normalize(z, p=2, dim=1)
        
        # Compute cosine similarity matrix
        similarity_matrix = torch.matmul(z, z.T) # (B, B)
        
        # Create mask for negative pairs (y_i != y_j)
        y = y.unsqueeze(1)
        negative_mask = (y != y.T).float()
        
        # Push loss: max(0, sim - margin)
        loss = torch.clamp(similarity_matrix - self.margin, min=0.0)
        
        # Multiply by mask to zero out positive pairs and diagonal
        loss = loss * negative_mask
        
        num_negative_pairs = negative_mask.sum()
        if num_negative_pairs > 0:
            return loss.sum() / num_negative_pairs
        else:
            return torch.tensor(0.0, device=z.device, requires_grad=True)