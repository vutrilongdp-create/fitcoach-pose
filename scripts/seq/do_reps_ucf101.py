"""Đo tín hiệu đếm rep và chạy ``count_from_keypoints`` trên cache MediaPipe UCF101.

Nguồn số cho mục leader của ``reports/tasks/A05.md`` và cho ngưỡng lunge ở ``reports/tasks/S7.md``
(đầu ra lưu ở ``reports/results/S7_reps_ucf101_<cache>.txt``):
1. phân bố p5/p95 tín hiệu từng clip (căn cứ chọn ngưỡng tuyệt đối ``NGUONG``);
2. số rep mỗi clip theo lớp (UCF101 KHÔNG có nhãn số rep → chỉ là kiểm tra hợp lý);
3. nguyên nhân các clip ra 0 rep.

Chạy (CWD bất kỳ, cần ``FITCOACH_DATA``):
    .venv/Scripts/python.exe -X utf8 scripts/seq/do_reps_ucf101.py [--cache kps_fitcoach_n1]

``--cache`` chọn cache keypoint (mặc định ``kps_mediapipe`` như A05; ``kps_fitcoach_n1``
là N1 + run2c của app, dùng cho mục 3.6 báo cáo).
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "seq"))

import extract_keypoints as ek  # noqa: E402
from fitcoach.paths import cache_dir, data_root  # noqa: E402
from fitcoach.seq import reps  # noqa: E402
from fitcoach.seq.features import fill_gaps  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="kps_mediapipe", help="tên thư mục cache keypoint")
    args = ap.parse_args()
    manifest = data_root() / "manifests" / "ucf101.csv"
    d = cache_dir(args.cache)
    phan_vi: dict[str, list[tuple[float, float]]] = defaultdict(list)
    so_rep: dict[str, list[tuple[int, float]]] = defaultdict(list)
    ly_do: dict[str, Counter] = defaultdict(Counter)
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
        kind = r["label"]
        if kind not in reps.CAC_KIND:
            continue
        f = d / (ek.ten_an_toan(r["clip_id"]) + ".npz")
        if not f.is_file():
            ly_do[kind]["thiếu cache"] += 1
            continue
        kps = ek.doc_npz(f)["kps17"].astype(np.float64)
        fps = float(r["fps"])
        s = reps._TIN_HIEU[kind](fill_gaps(kps))
        hh = s[np.isfinite(s)]
        if hh.size >= 10:
            phan_vi[kind].append((float(np.percentile(hh, 5)), float(np.percentile(hh, 95))))
        n = len(reps.count_reps(s, fps, kind))
        so_rep[kind].append((n, kps.shape[0] / fps))
        if n:
            continue
        if hh.size < 3:
            ly_do[kind]["tín hiệu gần như toàn NaN"] += 1
            continue
        nghi, lam = reps.NGUONG[kind]
        cao = reps._NGHI_CAO[kind]
        co_nghi = bool((hh >= nghi).any() if cao else (hh <= nghi).any())
        co_lam = bool((hh <= lam).any() if cao else (hh >= lam).any())
        ly_do[kind][("có" if co_nghi else "KHÔNG") + " chạm nghỉ / "
                    + ("có" if co_lam else "KHÔNG") + " chạm làm"] += 1

    print("cache =", args.cache)
    print("NGUONG =", reps.NGUONG)
    for kind in reps.CAC_KIND:
        v = np.array(phan_vi[kind])
        print(f"[{kind}] p5 từng clip: trung vị {np.median(v[:, 0]):.2f} "
              f"(p10 {np.percentile(v[:, 0], 10):.2f}, p90 {np.percentile(v[:, 0], 90):.2f}) | "
              f"p95: trung vị {np.median(v[:, 1]):.2f} (p10 {np.percentile(v[:, 1], 10):.2f}, "
              f"p90 {np.percentile(v[:, 1], 90):.2f}) | n={len(v)}")
        a = np.array(so_rep[kind])
        n = a[:, 0]
        print(f"[{kind}] {len(n)} clip | 0 rep: {int((n == 0).sum())} | trung vị {np.median(n):.0f} "
              f"| p10–p90 {np.percentile(n, 10):.0f}–{np.percentile(n, 90):.0f} | max {n.max():.0f} "
              f"| rep/giây trung vị {np.median(n / a[:, 1]):.2f}")
        print(f"[{kind}] lý do 0 rep: {dict(ly_do[kind])}")


if __name__ == "__main__":
    main()
