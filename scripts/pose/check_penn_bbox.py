"""Kiểm chứng định dạng bbox trong nhãn Penn Action (.mat) — (x1, y1, x2, y2).

Bằng chứng cho việc dùng bbox làm scale chuẩn hoá PCK@0.2 của P07: với từng khung
có bbox hợp lệ (bbox_valid) và có ít nhất một khớp có nhãn, kiểm bbox **BAO KHỚP**:
  x1 ≤ min(x) và x2 ≥ max(x) và y1 ≤ min(y) và y2 ≥ max(y)
của các khớp có nhãn trong khung đó. Nếu bbox thực ra là (x, y, w, h) thì x2 = w
hầu như không bao được khớp bên phải → số khung "KHÔNG bao khớp" sẽ chiếm đa số.
ĐO trên dữ liệu thật (P07 lần 1, 280 chuỗi test: 18,270/18,271 khung bao khớp,
chỉ 1 khung lệch) → bbox .mat Penn Action là (x1, y1, x2, y2), KHÔNG phải x,y,w,h.

Ví dụ:
    python -X utf8 scripts/pose/check_penn_bbox.py                # 280 chuỗi test
    python -X utf8 scripts/pose/check_penn_bbox.py --split all    # test + train
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from fitcoach.data.penn_action import doc_nhan  # noqa: E402


def doc_danh_sach(manifest: str | Path, split: str) -> list[str]:
    """Danh sách seq_id theo ``split``: "test", "train" hoặc "all" (cả hai)."""
    import csv

    ket_qua: list[str] = []
    with open(manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if split == "all" or row["official_split"] == split:
                ket_qua.append(row["clip_id"].split(":", 1)[1])
    return sorted(set(ket_qua))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", choices=("test", "train", "all"), default="test")
    args = ap.parse_args()

    from fitcoach.paths import data_root

    manifest = Path(args.manifest) if args.manifest else data_root() / "manifests" / "penn_action.csv"
    seqs = doc_danh_sach(manifest, args.split)
    print(f"manifest: {manifest} — {len(seqs)} chuỗi [{args.split}]", flush=True)

    goc = data_root() / "raw" / "penn_action"
    tong_khung = 0
    sai = 0
    danh_sach_sai = []
    for i, seq in enumerate(seqs, 1):
        d = doc_nhan(goc / "labels" / f"{seq}.mat")
        joints = d["joints"]
        vis = d["visibility"].astype(bool)
        bbox = d["bbox"]
        bv = d["bbox_valid"]
        for k in range(joints.shape[0]):
            if not bv[k] or not np.isfinite(bbox[k]).all():
                continue
            diem = joints[k][vis[k]]
            if diem.shape[0] == 0:
                continue
            tong_khung += 1
            x1, y1, x2, y2 = bbox[k]
            bao = (
                (x1 <= diem[:, 0].min() + 1e-3)
                and (x2 >= diem[:, 0].max() - 1e-3)
                and (y1 <= diem[:, 1].min() + 1e-3)
                and (y2 >= diem[:, 1].max() - 1e-3)
            )
            if not bao:
                sai += 1
                danh_sach_sai.append(f"{seq} khung {k + 1} bbox {bbox[k].tolist()}")
        if i % 50 == 0 or i == len(seqs):
            print(f"  tiến độ: {i}/{len(seqs)} chuỗi — khung kiểm {tong_khung}, sai {sai}", flush=True)

    print(f"so chuoi: {len(seqs)}", flush=True)
    print(f"khung co bbox hop le + co khop co nhan: {tong_khung}", flush=True)
    print(f"khung bbox KHONG bao khop: {sai}", flush=True)
    for dong in danh_sach_sai[:20]:
        print(f"  - {dong}", flush=True)


if __name__ == "__main__":
    main()
