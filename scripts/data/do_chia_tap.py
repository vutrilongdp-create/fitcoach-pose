"""In số liệu chia train/val/test trên bộ dữ liệu giả lập — nguồn của các số trong reports/tasks/D02.md.

Chạy:  python -X utf8 scripts/data/do_chia_tap.py
Mỗi dòng in (số group, số clip, số lớp) của train / val / test cho một cấu hình.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach import LOP_BAI_TAP as LOP_CHINH  # noqa: E402 — 4 lớp giả lập
from fitcoach.data.manifest import ClipRecord  # noqa: E402
from fitcoach.data.split import train_val_test  # noqa: E402


def bo_gia(so_group_theo_lop: tuple[int, ...], clip_per_group: int) -> list[ClipRecord]:
    """Mỗi group một lớp; lớp thứ ci có so_group_theo_lop[ci] group, mỗi group clip_per_group clip."""
    return [
        ClipRecord(
            clip_id=f"g{ci}_{g:02d}_{c}",
            source="gia_lap",
            label=lop,
            group=f"g{ci}_{g:02d}",
            path="khong_co",
            fps=30.0,
            n_frames=90,
            width=640,
            height=480,
        )
        for ci, lop in enumerate(LOP_CHINH)
        for g in range(so_group_theo_lop[ci])
        for c in range(clip_per_group)
    ]


def tom_tat(records: list[ClipRecord], chia: tuple[list[int], ...]) -> list[tuple[int, int, int]]:
    return [
        (len({records[i].group for i in x}), len(x), len({records[i].label for i in x}))
        for x in chia
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lon", type=int, default=750, help="số group mỗi lớp cho phép đo thời gian")
    args = ap.parse_args()

    cau_hinh = [
        ("10 group/lớp × 3 clip, seed 0", (10, 10, 10, 10), 3, 0),
        ("(3,3,3,3) × 1 clip, seed 0", (3, 3, 3, 3), 1, 0),
        ("(3,3,3,31) × 1 clip, seed 1", (3, 3, 3, 31), 1, 1),
        ("(2,3,3,3) × 1 clip, seed 0", (2, 3, 3, 3), 1, 0),
    ]
    print("cấu hình | (group, clip, số lớp) của train / val / test | cảnh báo")
    for ten, so_group, so_clip, seed in cau_hinh:
        R = bo_gia(so_group, so_clip)
        with warnings.catch_warnings(record=True) as ds:
            warnings.simplefilter("always")
            chia = train_val_test(R, seed=seed)
        canh_bao = "; ".join(str(w.message).split("— ")[-1] for w in ds) or "không"
        print(f"{ten} | {tom_tat(R, chia)} | {canh_bao}")

    R = bo_gia((args.lon,) * len(LOP_CHINH), 3)
    t0 = time.perf_counter()
    chia = train_val_test(R, seed=0)
    print(
        f"{args.lon} group/lớp × 3 clip ({len(R)} clip), seed 0 | {tom_tat(R, chia)} | "
        f"thời gian {time.perf_counter() - t0:.3f}s"
    )


if __name__ == "__main__":
    main()
