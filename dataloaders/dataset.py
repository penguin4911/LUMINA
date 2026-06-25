import os
import re
import warnings
import glob
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from configs.config import PROCESSED_PT_DIR


META_COLS = ['AGE_AT_SCAN', 'SEX', 'FIQ']  # 사용할 메타데이터 컬럼


def _load_pt(pt_path):
    """
    반환: (conn_stats, l_ps_g, l_ns_g, l_pd_g, l_nd_g, l_ps_m, l_pd_m)

    conn_stats: (N, 4) — per-node connectivity summary
        [mean_glasso, std_glasso, mean_mi, std_mi]
        revised 버전에서 full connectivity row 대신 사용.
        preprocess_data.py가 'conn_stats' 키로 저장해 두어야 함.
    """
    data = torch.load(pt_path)
    return (data['conn_stats'],
            data['l_ps_g'], data['l_ns_g'], data['l_pd_g'], data['l_nd_g'],
            data['l_ps_m'], data['l_pd_m'])


class asd(Dataset):
    def __init__(self, feature_root, pheno_root, target_len=60):
        self.samples = []
        if not os.path.exists(pheno_root):
            raise FileNotFoundError(f"[ERROR] Phenotypic CSV not found: '{pheno_root}'")

        df = pd.read_csv(pheno_root)
        df.columns = [c.strip() for c in df.columns]

        all_1d_files = glob.glob(os.path.join(feature_root, '**', '*.1D'), recursive=True)
        if not all_1d_files:
            raise FileNotFoundError(f"[ERROR] No .1D files found in: '{feature_root}'")

        # 사용 가능한 메타 컬럼만 필터링
        avail_meta_cols = [c for c in META_COLS if c in df.columns]
        if len(avail_meta_cols) < len(META_COLS):
            missing = set(META_COLS) - set(avail_meta_cols)
            print(f"[DATASET] 메타데이터 컬럼 없음 (NaN으로 채움): {missing}")

        err_count = 0
        skipped_no_pt = 0
        for subj_path in all_1d_files:
            subj = os.path.basename(subj_path)
            nums = re.findall(r'\d+', subj)
            if len(nums) < 2:
                continue
            patid = int(nums[-2])  # Ex: Caltech_0051456_func_preproc.1D -> 51456

            search = df[df['SUB_ID'] == patid]
            if search.empty:
                continue

            try:
                yrs = float(search['AGE_AT_SCAN'].values[0])
                if yrs <= 30:
                    dx_val = int(search['DX_GROUP'].values[0])
                    # Binary: TC(DX_GROUP==2) → 0, ASD(DX_GROUP==1) → 1
                    label = 0 if dx_val == 2 else 1

                    # 메타데이터 추출 (없는 컬럼은 NaN)
                    meta = []
                    for col in META_COLS:
                        if col in df.columns:
                            val = search[col].values[0]
                            fval = float(val) if not pd.isna(val) else float('nan')
                            # sentinel 값(-9999, 9999 등) → NaN 처리
                            if abs(fval) >= 999:
                                fval = float('nan')
                            meta.append(fval)
                        else:
                            meta.append(float('nan'))

                    # SEX: ABIDE에서 1=male, 2=female → 0/1로 remapping
                    sex_idx = META_COLS.index('SEX') if 'SEX' in META_COLS else -1
                    if sex_idx >= 0 and not np.isnan(meta[sex_idx]):
                        meta[sex_idx] = 0.0 if meta[sex_idx] == 1 else 1.0

                    # 전처리 파일 존재 여부 확인 — preprocessed_100 폴더 기준
                    pt_fname = os.path.basename(subj_path).replace(".1D", "_processed.pt")
                    pt_path = os.path.join(PROCESSED_PT_DIR, pt_fname)
                    if not os.path.exists(pt_path):
                        skipped_no_pt += 1
                        continue

                    site = str(search['SITE_ID'].values[0]).strip()
                    self.samples.append((subj_path, label, np.array(meta, dtype=np.float32), site))
            except Exception as e:
                if err_count < 3:
                    print(f"Error parsing patid {patid}: {e}")
                err_count += 1

        if skipped_no_pt > 0:
            warnings.warn(
                f"[DATASET] {skipped_no_pt}개 샘플이 _processed.pt 없어 제외됨. "
                f"preprocess_data.py를 먼저 실행하세요.",
                UserWarning
            )
        print(f"[DATASET] Loaded {len(self.samples)} valid samples (ASD).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, meta, site = self.samples[idx]
        pt_fname = os.path.basename(path).replace(".1D", "_processed.pt")
        pt_path = os.path.join(PROCESSED_PT_DIR, pt_fname)
        tensors = _load_pt(pt_path)
        return *tensors, torch.tensor(label, dtype=torch.long), torch.tensor(meta, dtype=torch.float32), path


class adhd(Dataset):
    def __init__(self, feature_root, pheno_root, sites, target_len=140):
        self.samples = []
        skipped_no_pt = 0

        for site_name, site_code in sites.items():
            csv_path = os.path.join(pheno_root, site_name, f"{site_name}_phenotypic.csv")
            if not os.path.exists(csv_path):
                continue
            try:
                df = pd.read_csv(csv_path)
                df.columns = [c.strip() for c in df.columns]
                id_col = 'ScanDir' if 'ScanDir' in df.columns else 'ScanDir ID'
                id_to_label = {}
                for _, row in df.iterrows():
                    try:
                        sub_id = int(row[id_col])
                        dx_val = int(row['DX'])
                        yrs = float(row['Age'])
                        if yrs <= 30:
                            id_to_label[sub_id] = 0 if dx_val == 0 else 1
                    except:
                        continue
            except:
                continue

            site_feat_dir = os.path.join(feature_root, site_name)
            if not os.path.exists(site_feat_dir):
                continue
            for root, dirs, files in os.walk(site_feat_dir):
                folder_name = os.path.basename(root)
                try:
                    folder_id = int(folder_name)
                except:
                    continue
                if folder_id in id_to_label:
                    for file in files:
                        if file.startswith("sfnwmrda") and file.endswith("1D"):
                            subj_path = os.path.join(root, file)
                            pt_path = subj_path.replace(".1D", "_processed.pt")
                            if not os.path.exists(pt_path):
                                skipped_no_pt += 1
                                break
                            self.samples.append((subj_path, id_to_label[folder_id]))
                            break

        if skipped_no_pt > 0:
            warnings.warn(
                f"[DATASET] {skipped_no_pt}개 샘플이 _processed.pt 없어 제외됨. "
                f"preprocess_data.py를 먼저 실행하세요.",
                UserWarning
            )
        print(f"[DATASET] Loaded {len(self.samples)} valid samples (ADHD).")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        pt_path = path.replace(".1D", "_processed.pt")
        tensors = _load_pt(pt_path)
        return *tensors, torch.tensor(label, dtype=torch.long), path