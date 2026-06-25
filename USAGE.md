# LUMINA v2 — 사용 가이드

뇌 fMRI 연결성(Brain Connectivity) 데이터를 기반으로 ASD / ADHD를 분류하는 멀티뷰 GNN 모델입니다.

---

## 디렉토리 구조

```
LUMINA_0622/
├── configs/
│   └── config.py           # 모든 하이퍼파라미터 및 경로 설정
├── dataloaders/
│   └── dataset.py          # ASD / ADHD Dataset 클래스
├── models/
│   ├── layers.py           # ViewAttention, NodeAttentionPooling, NeuroGraphBlock
│   └── lumina.py           # BrainNet (메인 모델), BrainNetWrapper (XAI용)
├── utils/
│   ├── helpers.py          # seed, Tee, mixup, HeterogeneityPreservingLoss
│   └── xai.py              # Integrated Gradients 추출 (extract_xai_diagnostics)
├── preprocess_data.py      # fMRI .1D 파일 → _processed.pt 변환
├── train.py                # 4-Fold 학습 + 평가 + XAI 추출
├── analyze_brain_regions.py# 저장된 모델로 노드 중요도(Attention) 분석
└── USAGE.md                # 이 파일
```

---

## 실행 순서

### 1. 설정 (`configs/config.py`)

학습 전에 반드시 경로와 모드를 확인하세요.

```python
MODE = "ASD"          # "ASD" 또는 "ADHD"
NUM_NODES = 400       # Schaefer 400 atlas 기준 (데이터와 반드시 일치해야 함)
HIDDEN_DIM = 64
NUM_LAYERS = 1
DROPOUT = 0.3
KEEP_RATIO = 0.4      # sparsify_matrix: 상위 40% 연결만 유지
BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-4
WD = 1e-4
USE_MIXUP = False

ASD_FEATURE_ROOT = "/path/to/ABIDE_schaeferp400n"   # .1D 파일이 있는 디렉토리
ASD_PHENO_ROOT   = "/path/to/asd_phenotypic.csv"
```

### 2. 전처리 (`preprocess_data.py`)

`.1D` 파일을 읽어 Graphical Lasso partial correlation과 Mutual Information 행렬 및
6종 Laplacian을 계산한 뒤 `_processed.pt`로 저장합니다.

```bash
python preprocess_data.py
```

- 이미 처리된 파일은 자동으로 건너뜁니다.
- 완료 후 각 `.1D` 파일과 같은 경로에 `*_processed.pt`가 생성됩니다.
- **전처리를 먼저 완료하지 않으면 해당 샘플은 학습에서 자동 제외됩니다.**

### 3. 학습 (`train.py`)

4-Fold Stratified Cross-Validation으로 학습하며, 각 fold마다 자동으로:
- 모델 가중치 저장 (`bestaccuracy.pth`, `recentminimumloss.pth`)
- 평가 결과 저장 (`BESTACC_final_report.csv`, `BESTACC_auroc.txt` 등)
- XAI 진단 저장 (`xai_diagnostics.npy`)
- TensorBoard 로그 저장 (`runs/fold{k}/`)

```bash
python train.py
```

결과는 `results/` 아래에 저장됩니다:
```
results/
├── folds/      fold{k}.csv        — val set 경로 목록
└── models/
    └── fold{k}/
        ├── bestaccuracy.pth
        ├── recentminimumloss.pth
        ├── BESTACC_final_report.csv
        ├── BESTACC_auroc.txt
        ├── MINLOSS_final_report.csv
        ├── MINLOSS_auroc.txt
        ├── xai_diagnostics.npy
        └── training_log_Fold{k}.txt
```

TensorBoard로 학습 곡선을 확인하려면:
```bash
tensorboard --logdir runs/
```

### 4. 뇌 영역 분석 (`analyze_brain_regions.py`)

학습이 완료된 fold0 모델의 Node Attention 가중치를 집계해 상위 ROI를 출력합니다.

```bash
python analyze_brain_regions.py
```

기본 경로: `results/models/fold0/bestaccuracy.pth`

출력 예시:
```
순위 | Schaefer 400 노드 번호 | 중요도 점수 (Attention)
 1위 |      Node Index [247]  |    0.0142
 2위 |      Node Index [ 83]  |    0.0138
...
```

노드 번호는 Schaefer 400 atlas 기준(0-indexed)입니다.

---

## 주요 설계 포인트

**멀티뷰 그래프 구성**
동일 fMRI 시계열에서 두 종류의 연결 행렬을 추출합니다.
- `x_glasso`: Graphical Lasso partial correlation (희소, 직접 연결)
- `x_mi`: Mutual Information (비선형 의존성 포착)

각각 positive/negative × smooth/diff Laplacian으로 6개의 그래프 뷰를 만들고,
`ViewAttention`이 노드별로 6개 뷰를 가중 합산합니다.

**손실 함수**
- `FocalLoss(gamma=2)`: 클래스 불균형 + Hard example에 집중
- `HeterogeneityPreservingLoss`: 잠재공간에서 다른 클래스를 밀어냄 (λ=0.5)
- 클래스 가중치는 sqrt smoothing 적용 (폭발 방지)

**XAI**
학습 후 자동으로 `utils/xai.py`의 `extract_xai_diagnostics`가 호출됩니다.
각 샘플에 대해 Integrated Gradients(Captum), Node Attention, View Attention 가중치가
`xai_diagnostics.npy`에 저장됩니다.

```python
import numpy as np
results = np.load("results/models/fold0/xai_diagnostics.npy", allow_pickle=True).item()
sample = results["Caltech_0051456_func_preproc.1D"]
print(sample['node_attention'].shape)        # (400,)
print(sample['integrated_grads_glasso'].shape)  # (400, 400)
```

---

## 의존성

```
torch
numpy
pandas
scikit-learn
captum
tqdm
tensorboard
```

설치:
```bash
pip install torch numpy pandas scikit-learn captum tqdm tensorboard
```
