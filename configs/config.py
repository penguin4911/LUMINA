import os
import torch

MODE = "ASD" # "ASD" or "ADHD"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
EPOCHS = 100
KEEP_RATIO = 0.4   # sparsify_matrix: 연결 행렬에서 유지할 상위 값 비율

NUM_NODES = 400       # Schaefer atlas ROI 수 (100/200/300/400 선택 가능)
HIDDEN_DIM = 64
NUM_LAYERS = 1
DROPOUT = 0.3

LR = 1e-4
WD = 1e-4
USE_MIXUP = False
MIXUP_ALPHA = 0.3

BASE_DATA_DIR = ""
CSV_BASE_DIR = os.path.join(BASE_DATA_DIR, f"{MODE.lower()}_fold")

# for the post-hoc analysis of what the model got wrong
# for the post-hoc analysis of what the model got wrong
SAVE_DIR = "./results/models"
CSV_DIR = "./results/folds"

ROI_INFO_PATH = "./roi_info.csv"  # generate_roi_info.py 실행 후 생성됨

ASD_FEATURE_ROOT = "/home/introai5/ABIDE_schaeferp400n" #path to the actual asd data
ASD_PHENO_ROOT = "/home/introai5/asd_phenotypic.csv" #path to the pnenotypical data(usually csv)
PROCESSED_PT_DIR = "/home/introai5/ABIDE_schaeferp400n/preprocessed_100"  # truncated to 100 timepoints

ADHD_FEATURE_ROOT = "" #path to the actual adhd data
ADHD_PHENO_ROOT = "" #path to the pnenotypical data(usually csv) 

ADHD_SITES = {
    'Peking_1': 1, 'Peking_2': 1, 'Peking_3': 1,
    'KKI': 3, 'NeuroIMAGE': 4, 'NYU': 5,
    'OHSU': 6, 'Pittsburgh': 7, 'WashU': 8
} # you may remove this setting if you're not using the data from ADHD-200 like us