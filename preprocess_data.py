import os
# [중요] 다중 프로세싱(Multiprocessing)과 Numpy 내부의 다중 스레딩(BLAS)이 충돌하여 CPU가 교착 상태(Deadlock)에 빠지는 것을 방지합니다.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import re
import glob
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.covariance import GraphicalLassoCV
from sklearn.feature_selection import mutual_info_regression
import warnings
from utils.helpers import seed_everything

# Ignore warnings from GraphicalLassoCV about max_iter
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def get_laplacian(A, mode='smooth'):
    """Compute normalized Laplacian given an adjacency matrix A."""
    np.fill_diagonal(A, 0)
    D = np.sum(A, axis=1) + 1e-6
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D))
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    if mode == 'smooth':
        return torch.from_numpy(np.eye(A.shape[0]) + A_norm).float()
    elif mode == 'diff':
        return torch.from_numpy(np.eye(A.shape[0]) - A_norm).float()

def precision_to_partial_correlation(precision):
    """Convert a precision matrix to a partial correlation matrix."""
    d = np.diag(precision)
    d_inv_sqrt = 1.0 / np.sqrt(d + 1e-8)
    partial_corr = -precision * np.outer(d_inv_sqrt, d_inv_sqrt)
    np.fill_diagonal(partial_corr, 1) # Diagonal is 1
    return partial_corr

from sklearn.metrics import mutual_info_score

def fast_mi_matrix(X, bins=10):
    """
    K-Nearest Neighbor 기반의 느린 mutual_info_regression 대신,
    1D Histogram Binning 기반의 초고속(수천 배 빠른) Mutual Information 매트릭스를 계산합니다.
    """
    n_samples, n_features = X.shape
    X_min = X.min(axis=0, keepdims=True)
    X_max = X.max(axis=0, keepdims=True)
    
    # 데이터를 0 ~ bins-1 정수로 빠르게 매핑
    X_scaled = (X - X_min) / (X_max - X_min + 1e-8)
    X_binned = np.clip((X_scaled * bins).astype(int), 0, bins - 1)
    
    mi_mat = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(i, n_features):
            if i == j:
                continue
            else:
                # 2D 배열을 1D 인덱스로 변환하여 C-level의 초고속 bincount 수행
                idx = X_binned[:, i] * bins + X_binned[:, j]
                c_xy = np.bincount(idx, minlength=bins*bins).reshape(bins, bins)
                mi = mutual_info_score(None, None, contingency=c_xy)
                mi_mat[i, j] = mi
                mi_mat[j, i] = mi
                
    # 대각 성분(자기 자신의 MI)은 그 행의 가장 큰 값으로 채움
    np.fill_diagonal(mi_mat, mi_mat.max(axis=0))
    return mi_mat

def preprocess_timeseries(X_ts):
    """
    Given X_ts of shape (NumNodes, TimePoints)
    Returns a dictionary of tensors.
    """
    num_nodes = X_ts.shape[0]
    
    # 1. Graphical Lasso
    X_ts_t = X_ts.T 
    
    # Standardize features
    X_ts_t = (X_ts_t - np.mean(X_ts_t, axis=0)) / (np.std(X_ts_t, axis=0) + 1e-8)
    
    from sklearn.covariance import GraphicalLasso
    # alpha를 0.1로 높여 더 희소한(Sparse) 그래프를 찾게 하고, 수렴 속도를 극대화 (max_iter 감소, tol 완화)
    glasso = GraphicalLasso(alpha=0.1, max_iter=30, tol=1e-3)
    try:
        glasso.fit(X_ts_t)
        precision = glasso.precision_
    except Exception:
        # 조용히 Pseudo-inverse로 Fallback
        cov = np.cov(X_ts)
        precision = np.linalg.pinv(cov)
        
    pcorr = precision_to_partial_correlation(precision)
    pcorr = np.nan_to_num(pcorr)
    
    A_pos_glasso = np.maximum(pcorr, 0)
    A_neg_glasso = np.maximum(-pcorr, 0)
    
    L_pos_smooth_glasso = get_laplacian(A_pos_glasso.copy(), mode='smooth')
    L_neg_smooth_glasso = get_laplacian(A_neg_glasso.copy(), mode='smooth')
    L_pos_diff_glasso   = get_laplacian(A_pos_glasso.copy(), mode='diff')
    L_neg_diff_glasso   = get_laplacian(A_neg_glasso.copy(), mode='diff')

    # 2. Mutual Information (초고속 병렬 대체 함수 적용)
    mi_matrix = fast_mi_matrix(X_ts_t, bins=10)
        
    # Make symmetric
    mi_matrix = (mi_matrix + mi_matrix.T) / 2
    
    # Normalize MI matrix to [0, 1]
    mi_max = np.max(mi_matrix)
    if mi_max > 0:
        mi_matrix = mi_matrix / mi_max
        
    A_pos_mi = mi_matrix
    L_pos_smooth_mi = get_laplacian(A_pos_mi.copy(), mode='smooth')
    L_pos_diff_mi   = get_laplacian(A_pos_mi.copy(), mode='diff')

    # Per-node connectivity summary stats: (N, 4)
    # [mean_glasso, std_glasso, mean_mi, std_mi]
    # full connectivity row(N×N) 대신 사용 → 해상도 독립적 node feature
    mean_g = pcorr.mean(axis=1, keepdims=True)
    std_g  = pcorr.std(axis=1, keepdims=True)
    mean_m = mi_matrix.mean(axis=1, keepdims=True)
    std_m  = mi_matrix.std(axis=1, keepdims=True)
    conn_stats = np.concatenate([mean_g, std_g, mean_m, std_m], axis=1)  # (N, 4)

    return {
        'conn_stats': torch.from_numpy(conn_stats).float(),
        'l_ps_g': L_pos_smooth_glasso,
        'l_ns_g': L_neg_smooth_glasso,
        'l_pd_g': L_pos_diff_glasso,
        'l_nd_g': L_neg_diff_glasso,
        'l_ps_m': L_pos_smooth_mi,
        'l_pd_m': L_pos_diff_mi,
        # XAI나 분석용으로 원본 행렬도 보존
        'x_glasso': torch.from_numpy(pcorr).float(),
        'x_mi':     torch.from_numpy(mi_matrix).float(),
    }

MIN_TIMEPOINTS = 100  # 이 길이 미만의 subject는 전처리에서 제외

def process_file(file_path, save_dir, is_asd=True):
    try:
        data_matrix = []
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                if line.startswith('#'): continue

                # 콤마나 탭을 공백으로 변환하여 CSV 형태도 완벽하게 지원
                line_cleaned = line.replace(',', ' ').replace('\t', ' ')
                parts = line_cleaned.strip().split()
                if not parts: continue

                row = []
                for x in parts:
                    try:
                        row.append(float(x))
                    except ValueError:
                        pass

                if len(row) > 0:
                    data_matrix.append(row)

        if not data_matrix:
            raise ValueError("No valid numeric data found in file.")

        # 가장 흔하게 나타나는 열(Column)의 개수 파악 (정상적인 데이터 행 걸러내기)
        from collections import Counter
        lengths = [len(r) for r in data_matrix]
        most_common_len = Counter(lengths).most_common(1)[0][0]

        # 열의 개수가 일치하는 정상적인 행만 남기기 (쓰레기 값이나 헤더 배제)
        filtered_matrix = [r for r in data_matrix if len(r) == most_common_len]

        data = np.array(filtered_matrix, dtype=np.float32)
        if data.size == 0:
            raise ValueError("Data array is empty after filtering.")

        X_ts = data.T  # Shape: (NumNodes, TimePoints)

        # 100 미만 timepoints → 제외
        if X_ts.shape[1] < MIN_TIMEPOINTS:
            return None  # None: skip (not an error)

        X_ts = X_ts[:, :MIN_TIMEPOINTS]  # truncate to 100 timepoints

        # Preprocess
        result = preprocess_timeseries(X_ts)

        # Save to preprocessed_100 folder
        fname = os.path.basename(file_path).replace('.1D', '_processed.pt')
        save_path = os.path.join(save_dir, fname)
        torch.save(result, save_path)
        return True
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return False

def main():
    seed_everything(42)
    
    # configs 모듈에서 데이터 경로 가져오기
    try:
        from configs.config import ASD_FEATURE_ROOT, MODE, PROCESSED_PT_DIR
    except ImportError:
        print("configs/config.py 파일에서 경로를 찾을 수 없습니다.")
        return

    if not ASD_FEATURE_ROOT or not os.path.exists(ASD_FEATURE_ROOT):
        print(f"경로가 존재하지 않거나 비어있습니다: '{ASD_FEATURE_ROOT}'")
        print("configs/config.py 에서 ASD_FEATURE_ROOT 경로를 설정해주세요.")
        return

    os.makedirs(PROCESSED_PT_DIR, exist_ok=True)
    print(f"[{MODE} Mode] 전처리를 시작합니다. 대상 디렉토리: {ASD_FEATURE_ROOT}")
    print(f"저장 디렉토리: {PROCESSED_PT_DIR}  (min {MIN_TIMEPOINTS} timepoints)")

    # 재귀적으로 모든 .1D 파일 찾기
    all_1d_files = glob.glob(os.path.join(ASD_FEATURE_ROOT, '**', '*.1D'), recursive=True)

    # 이미 처리된 파일은 건너뜀 (재시작 시)
    target_files = [
        f for f in all_1d_files
        if not os.path.exists(
            os.path.join(PROCESSED_PT_DIR, os.path.basename(f).replace('.1D', '_processed.pt'))
        )
    ]

    if not target_files:
        print("전처리할 .1D 파일을 찾을 수 없습니다.")
        return

    print(f"총 {len(target_files)}개의 파일을 발견했습니다. 순차 전처리를 시작합니다...")

    is_asd = (MODE != "ADHD")
    success_count = 0
    skip_count = 0

    for file_path in tqdm(target_files, desc="Processing 1D files"):
        result = process_file(file_path, PROCESSED_PT_DIR, is_asd=is_asd)
        if result is True:
            success_count += 1
        elif result is None:
            skip_count += 1

    print(f"전처리 완료! (성공: {success_count}, {MIN_TIMEPOINTS}미만 제외: {skip_count}, 오류: {len(target_files)-success_count-skip_count})")
    print("이제 python train.py 를 실행하여 학습을 시작할 수 있습니다.")

if __name__ == "__main__":
    main()
