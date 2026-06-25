"""
generate_roi_info.py

Schaefer 400 (7 Networks) 아틀라스의 ROI별 네트워크 소속, 기능 설명, 위치 정보를
CSV로 저장합니다. 이 파일은 추후 node feature로 활용됩니다.

실행 방법:
    pip install nilearn
    python generate_roi_info.py

출력:
    roi_info.csv  — 400행 × 7열
"""

import re
import pandas as pd
from nilearn.datasets import fetch_atlas_schaefer_2018

# ---------------------------------------------------------------------------
# 7 Yeo 네트워크별 기능 설명
# ---------------------------------------------------------------------------
NETWORK_DESCRIPTIONS = {
    "Vis": {
        "full_name": "Visual Network",
        "function": "Primary and higher-order visual processing, object recognition, spatial vision",
        "asd_relevance": "Atypical visual processing and reduced visual cortex connectivity reported in ASD",
    },
    "SomMot": {
        "full_name": "Somatomotor Network",
        "function": "Primary motor and somatosensory cortex, body movement and tactile sensation",
        "asd_relevance": "Motor coordination difficulties and sensory sensitivity are core ASD features",
    },
    "DorsAttn": {
        "full_name": "Dorsal Attention Network",
        "function": "Top-down voluntary attention control, spatial attention, goal-directed behavior",
        "asd_relevance": "Atypical top-down attention modulation; hyper-focused attention on details",
    },
    "SalVentAttn": {
        "full_name": "Salience / Ventral Attention Network",
        "function": "Bottom-up attention to salient stimuli, interoception, social-emotional salience detection",
        "asd_relevance": "Reduced salience to social cues; insula and ACC hypoactivation in ASD",
    },
    "Limbic": {
        "full_name": "Limbic Network",
        "function": "Emotional processing, reward, olfaction, temporal pole for social semantics",
        "asd_relevance": "Reduced amygdala-prefrontal connectivity; impaired emotional regulation in ASD",
    },
    "Cont": {
        "full_name": "Frontoparietal Control Network",
        "function": "Cognitive control, working memory, flexible task-switching, executive function",
        "asd_relevance": "Altered DLPFC-parietal connectivity; executive function deficits in ASD",
    },
    "Default": {
        "full_name": "Default Mode Network",
        "function": "Self-referential thinking, episodic memory, social cognition, mind-wandering",
        "asd_relevance": "Hypo-connectivity of DMN is one of the most replicated findings in ASD neuroimaging",
    },
}

# ---------------------------------------------------------------------------
# 레이블 파싱 함수
# Label 형식: 7Networks_{Hemi}_{Network}_{Subregion}_{Index}
# 예시: 7Networks_LH_Default_PFC_1
# ---------------------------------------------------------------------------
def parse_label(label: str) -> dict:
    if isinstance(label, bytes):
        label = label.decode("utf-8")

    # prefix 제거
    label = label.replace("7Networks_", "")

    parts = label.split("_")
    hemisphere = parts[0] if len(parts) > 0 else "Unknown"   # LH / RH
    network    = parts[1] if len(parts) > 1 else "Unknown"   # e.g. Default
    subregion  = "_".join(parts[2:]) if len(parts) > 2 else ""  # e.g. PFC_1 → PFC

    # 끝 숫자(인덱스) 제거해서 순수 subregion만 남김
    subregion = re.sub(r"_?\d+$", "", subregion)

    return {
        "hemisphere": "Left"  if hemisphere == "LH" else "Right",
        "network":    network,
        "subregion":  subregion,
    }


def main():
    print("Schaefer 400 atlas 다운로드 중 (nilearn)...")
    atlas = fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, verbose=0)
    labels = atlas["labels"]  # 400개 bytes/str 레이블
    print(f"로드 완료. 레이블 수: {len(labels)}")
    print(f"예시 레이블: {labels[:3]}")

    rows = []
    for i, label in enumerate(labels):
        parsed = parse_label(label)
        net    = parsed["network"]
        desc   = NETWORK_DESCRIPTIONS.get(net, {
            "full_name":     net,
            "function":      "Unknown",
            "asd_relevance": "Unknown",
        })
        rows.append({
            "roi_index":      i,              # 0-indexed (모델 내부 인덱스와 동일)
            "roi_label":      label.decode("utf-8") if isinstance(label, bytes) else label,
            "hemisphere":     parsed["hemisphere"],
            "network":        net,
            "subregion":      parsed["subregion"],
            "network_full":   desc["full_name"],
            "function":       desc["function"],
            "asd_relevance":  desc["asd_relevance"],
        })

    df = pd.DataFrame(rows)
    out_path = "roi_info.csv"
    df.to_csv(out_path, index=False)
    print(f"\n저장 완료: {out_path}  ({len(df)}개 ROI)")
    print("\n네트워크별 ROI 수:")
    print(df.groupby("network")["roi_index"].count().sort_values(ascending=False).to_string())
    print("\n샘플 (상위 5행):")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
