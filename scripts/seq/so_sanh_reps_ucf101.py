"""So số rep đếm được trên từng clip UCF101 giữa hai nguồn keypoint (mục 3.6 báo cáo).

Cùng ``count_reps`` và ``NGUONG``; chỉ đổi nguồn khớp: MediaPipe (``kps_mediapipe``) và
N1 + run2c của app (``kps_fitcoach_n1``). UCF101 không có nhãn số rep, nên kết quả chỉ là
**độ đồng thuận** giữa hai nguồn, không phải độ chính xác.

Chạy (cần ``FITCOACH_DATA``):
    .venv/Scripts/python.exe -X utf8 scripts/seq/so_sanh_reps_ucf101.py
→ ``reports/results/A05_reps_ucf101_so_sanh.json``
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "seq"))

import extract_keypoints as ek  # noqa: E402
from fitcoach.paths import cache_dir, data_root  # noqa: E402
from fitcoach.seq import reps  # noqa: E402
from fitcoach.seq.features import fill_gaps  # noqa: E402

NGUON = ("kps_mediapipe", "kps_fitcoach_n1")


def main() -> None:
    theo_lop: dict[str, list[list[int]]] = {}
    for r in csv.DictReader(open(data_root() / "manifests" / "ucf101.csv", encoding="utf-8")):
        kind = r["label"]
        if kind not in reps.CAC_KIND:
            continue
        dem = []
        for c in NGUON:
            f = cache_dir(c) / (ek.ten_an_toan(r["clip_id"]) + ".npz")
            if not f.is_file():
                break
            kps = ek.doc_npz(f)["kps17"].astype(np.float64)
            s = reps._TIN_HIEU[kind](fill_gaps(kps))
            dem.append(len(reps.count_reps(s, float(r["fps"]), kind)))
        if len(dem) == len(NGUON):
            theo_lop.setdefault(kind, []).append(dem)

    out = {}
    for kind, v in theo_lop.items():
        a = np.array(v)
        ca_hai = (a[:, 0] > 0) & (a[:, 1] > 0)
        out[kind] = {
            "so_clip": len(v),
            "trung": int((a[:, 0] == a[:, 1]).sum()),
            "lech_le_1": int((np.abs(a[:, 0] - a[:, 1]) <= 1).sum()),
            "ca_hai_dem_duoc": int(ca_hai.sum()),
            "trung_khi_ca_hai_dem_duoc": int(((a[:, 0] == a[:, 1]) & ca_hai).sum()),
            "tong_rep_mediapipe": int(a[:, 0].sum()),
            "tong_rep_n1": int(a[:, 1].sum()),
        }
    ket_qua = {
        "mo_ta": "Số rep mỗi clip UCF101: MediaPipe vs N1 + run2c, cùng count_reps/NGUONG. "
        "UCF101 không có nhãn số rep: đây là độ đồng thuận, không phải độ chính xác.",
        "nguon": list(NGUON),
        "nguong": {k: list(v) for k, v in reps.NGUONG.items()},
        "theo_lop": out,
    }
    dich = REPO / "reports" / "results" / "A05_reps_ucf101_so_sanh.json"
    dich.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("→", dich)


if __name__ == "__main__":
    main()
