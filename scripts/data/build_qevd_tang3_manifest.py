"""Dựng manifest QEVD cho nhận dạng hành vi tầng 3 (A06).

Cách chạy:

    .venv\\Scripts\\python.exe -X utf8 scripts\\data\\build_qevd_tang3_manifest.py

Nội dung manifest ``FITCOACH_DATA/manifests/qevd_tang3.csv``:
- Lớp ``khong_tap``: đoạn nghỉ đầu/cuối mỗi buổi (``plank.build_records_qevd_nghi``).
  Quyết định người dùng 2026-11-26: "không tập" CHỈ lấy đoạn nghỉ, không lấy các bài
  tập khác của QEVD.
- Đoạn tập squat / pushup / jumpingjack / lunge (walking lunge) của QEVD (``plank.build_records_qevd``) —
  để mỗi lớp tập có cả clip UCF101 lẫn QEVD. Nếu "không tập" chỉ đến từ QEVD còn bài
  tập chỉ từ UCF101, model có thể học "nguồn video nào" thay vì "động tác gì".
- KHÔNG lấy plank của QEVD (chỉ có biến thể plank taps / moving plank; người dùng
  cần plank giữ yên — sẽ lấy từ clip tự quay).
- Cột ``rotate``: 45/74 buổi lưu nằm ngang → extract_keypoints xoay khung trước.
- ``group`` = NGƯỜI, không phải buổi: QEVD không công bố mã người, nhưng xem ảnh thì
  74 buổi chỉ do ~8 người quay (phòng vách xám: 29 buổi gần như cùng một người).
  Bảng gán buổi → người ``reports/data/qevd_nguoi.csv`` do leader gán bằng mắt
  (ảnh ``reports/figures/a06_qevd_nguoi.jpg``), gộp thận trọng khi nghi cùng người.
  Group theo buổi sẽ để cùng một người nằm ở cả train lẫn test (rò rỉ R-19).

Thống kê (đọc lại từ manifest đã ghi) → ``reports/data/qevd_tang3_stats.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach import LOP_KHONG_TAP  # noqa: E402
from fitcoach.data import plank  # noqa: E402
from fitcoach.data.manifest import read_manifest, validate, write_manifest  # noqa: E402
from fitcoach.paths import data_root  # noqa: E402

REPO_GOC = Path(__file__).resolve().parents[2]
FILE_NGUOI = REPO_GOC / "reports" / "data" / "qevd_nguoi.csv"

# Lớp tập lấy từ QEVD (plank bị loại — xem docstring). Lunge thêm 2026-11-29 (lunge thay
# plank): chỉ biến thể "walking lunge" của QEVD (xem plank.BO_LOP_QEVD).
LOP_TAP_QEVD = ("squat", "pushup", "jumpingjack", "lunge")


def doc_bang_nguoi(duong: Path = FILE_NGUOI) -> dict[str, str]:
    """``video_id`` → mã người (cột ``nguoi``); trùng video_id → ValueError."""
    with Path(duong).open("r", encoding="utf-8", newline="") as f:
        bang: dict[str, str] = {}
        for dong in csv.DictReader(f):
            vid, nguoi = dong["video_id"].strip(), dong["nguoi"].strip()
            if not vid or not nguoi or vid in bang:
                raise ValueError(f"Bảng người QEVD lỗi ở video_id {vid!r}: {duong}")
            bang[vid] = nguoi
    return bang


def gan_nhom_theo_nguoi(records, bang: dict[str, str]):
    """Đổi group ``qevd:<vid>`` → ``qevd_nguoi:<mã>``; buổi thiếu trong bảng → ValueError."""
    for r in records:
        vid = r.group.split(":", 1)[1]
        if vid not in bang:
            raise ValueError(f"Buổi QEVD {vid} chưa có trong bảng người")
        r.group = f"qevd_nguoi:{bang[vid]}"
    return records


def dung_records(root=None, samples_json=None, bang_nguoi: dict[str, str] | None = None):
    tap = [
        r for r in plank.build_records_qevd(root=root, samples_json=samples_json)
        if r.label in LOP_TAP_QEVD
    ]
    nghi = plank.build_records_qevd_nghi(root=root, samples_json=samples_json)
    records = sorted(tap + nghi, key=lambda r: (r.group, r.frame_start))
    gan_nhom_theo_nguoi(records, bang_nguoi if bang_nguoi is not None else doc_bang_nguoi())
    validate(records)
    return records


def thong_ke(records) -> dict:
    so_clip = Counter(r.label for r in records)
    so_giay = Counter()
    for r in records:
        so_giay[r.label] += r.n_frames / r.fps
    return {
        "so_clip": len(records),
        "so_buoi": len({r.clip_id.split(":")[1] for r in records}),
        "so_nguoi": len({r.group for r in records}),
        "so_clip_theo_nguoi": dict(sorted(Counter(r.group for r in records).items())),
        "theo_lop": {
            lop: {"so_clip": so_clip[lop], "tong_giay": round(so_giay[lop], 1)}
            for lop in sorted(so_clip)
        },
        "theo_variant_khong_tap": dict(
            Counter(r.variant for r in records if r.label == LOP_KHONG_TAP)
        ),
        "so_clip_xoay_90": sum(r.rotate == 90 for r in records),
    }


def main(argv=None) -> int:
    bo_doc = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    bo_doc.add_argument("--out", type=Path, default=None, help="đường dẫn csv ra")
    bo_doc.add_argument(
        "--stats", type=Path, default=REPO_GOC / "reports" / "data" / "qevd_tang3_stats.json"
    )
    args = bo_doc.parse_args(argv)
    out = args.out or data_root() / "manifests" / "qevd_tang3.csv"
    write_manifest(dung_records(), out)
    doc_lai = read_manifest(out)
    validate(doc_lai)
    tk = thong_ke(doc_lai)
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(tk, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(tk, ensure_ascii=False, indent=2))
    print(f"manifest → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
