"""Manifest thống nhất cho mọi bộ dữ liệu (task D02 — docs/de_xuat/02_DU_LIEU.md §3).

Một dòng CSV = một clip. Ghi rồi đọc lại phải cho đúng bằng dữ liệu gốc (round-trip).
CSV ghi UTF-8 không BOM; khi đọc dùng utf-8-sig để chịu được cả file có BOM (giữ tương thích
với Excel trên Windows).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from fitcoach import LOP_NHAN_DANG

# Thứ tự cột CSV — khớp §3 của đề xuất 02; cột frame_start/frame_end thêm từ D05
# (chỉ đạo leader: mỗi dòng QEVD phải trỏ đúng khoảng khung của đoạn bài tập, không
# phải cả buổi). Quy ước: (0, 0) = dùng TOÀN BỘ video của path; (bắt, kết) = đoạn
# cắt [bắt, kết) — loader/trình trích keypoint đọc hai cột này (extract_keypoints).
CAC_TRUONG = (
    "clip_id",
    "source",
    "label",
    "variant",
    "group",
    "path",
    "fps",
    "n_frames",
    "width",
    "height",
    "has_keypoints",
    "official_split",
    "frame_start",
    "frame_end",
    "rotate",
)

# Góc xoay hợp lệ (độ, CHIỀU KIM ĐỒNG HỒ) để đưa khung về người đứng thẳng. Cột
# ``rotate`` thêm cho QEVD (A06): 45/74 buổi lưu video nằm ngang mà file không có
# metadata xoay — OpenCV không tự sửa được. Thiếu cột = 0 (tương thích ngược).
GOC_XOAY_HOP_LE = (0, 90, 180, 270)

# Cột BẮT BUỘC khi đọc — manifest trước D05 (12 cột) vẫn phải đọc được, hai cột
# khoảng khung thiếu thì coi là dùng toàn bộ video (giữ tương thích ngược).
CAC_COT_BAT_BUOC = CAC_TRUONG[:12]

# Đọc cột has_keypoints: chấp nhận vài cách viết phổ biến, so sánh không phân biệt hoa/thường.
_BANG_BOOL = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}


@dataclass
class ClipRecord:
    """Một clip trong manifest (một dòng CSV). Xem docs/de_xuat/02_DU_LIEU.md §3."""

    clip_id: str
    source: str
    label: str
    variant: str = ""
    group: str = ""
    path: str = ""
    fps: float = 0.0
    n_frames: int = 0
    width: int = 0
    height: int = 0
    has_keypoints: bool = False
    official_split: str = ""  # "train" | "test" | ""
    frame_start: int = 0  # (0, 0) = toàn bộ video; (bắt, kết) = đoạn cắt [bắt, kết)
    frame_end: int = 0
    rotate: int = 0  # độ, chiều kim đồng hồ; xoay khung trước khi trích keypoint


def _doc_bool(gia_tri: str) -> bool:
    khoa = gia_tri.strip().lower()
    if khoa not in _BANG_BOOL:
        raise ValueError(f"Giá trị has_keypoints không hiểu: '{gia_tri}'")
    return _BANG_BOOL[khoa]


def write_manifest(records: Sequence[ClipRecord], path: str | Path) -> None:
    """Ghi danh sách ClipRecord ra CSV UTF-8 (có header). Tạo thư mục cha nếu thiếu."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CAC_TRUONG)
        writer.writeheader()
        for r in records:
            # dict() mỗi dòng giữ đúng thứ tự cột; csv tự chuyển số/bool sang chuỗi.
            writer.writerow({ten: getattr(r, ten) for ten in CAC_TRUONG})


def read_manifest(path: str | Path) -> list[ClipRecord]:
    """Đọc CSV manifest → list[ClipRecord]; ép kiểu số/bool đúng."""
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"File manifest rỗng hoặc không có header: {path}")
        thieu = [ten for ten in CAC_COT_BAT_BUOC if ten not in reader.fieldnames]
        if thieu:
            raise ValueError(f"Manifest thiếu cột: {', '.join(thieu)} — file {path}")
        records: list[ClipRecord] = []
        for i, dong in enumerate(reader):
            try:
                records.append(
                    ClipRecord(
                        clip_id=dong["clip_id"],
                        source=dong["source"],
                        label=dong["label"],
                        variant=dong["variant"],
                        group=dong["group"],
                        path=dong["path"],
                        fps=float(dong["fps"]),
                        n_frames=int(dong["n_frames"]),
                        width=int(dong["width"]),
                        height=int(dong["height"]),
            has_keypoints=_doc_bool(dong["has_keypoints"]),
            official_split=dong["official_split"],
            # manifest cũ (trước D05) thiếu 2 cột này → coi là dùng toàn bộ video
            frame_start=int(dong.get("frame_start") or 0),
            frame_end=int(dong.get("frame_end") or 0),
            # manifest trước A06 thiếu cột rotate → không xoay
            rotate=int(dong.get("rotate") or 0),
        )
                )
            except (ValueError, TypeError) as loi:
                raise ValueError(f"Dòng {i + 2} của {path} không đọc được: {loi}") from loi
    return records


def validate(records: Iterable[ClipRecord]) -> None:
    """Kiểm tra tính hợp lệ của danh sách bản ghi; vi phạm → ValueError nêu dòng lỗi."""
    da_thay: set[str] = set()
    for i, r in enumerate(records):
        vi_tri = f"bản ghi {i + 1} (clip_id='{r.clip_id}')"
        if r.label not in LOP_NHAN_DANG:
            raise ValueError(
                f"{vi_tri}: label '{r.label}' không thuộc LOP_NHAN_DANG {LOP_NHAN_DANG}"
            )
        if not r.group:
            raise ValueError(
                f"{vi_tri}: group rỗng — cần nhóm để chia tập chống rò rỉ"
            )
        # NaN so sánh <= 0 là False nên bỏ lọt — phải kiểm hữu hạn riêng (phản hồi checker lần 1).
        if not math.isfinite(r.fps) or r.fps <= 0:
            raise ValueError(f"{vi_tri}: fps phải > 0 và hữu hạn, nhận {r.fps}")
        if r.n_frames <= 0:
            raise ValueError(f"{vi_tri}: n_frames phải > 0, nhận {r.n_frames}")
        if r.official_split not in ("train", "test", ""):
            raise ValueError(
                f"{vi_tri}: official_split phải là 'train'/'test'/'', nhận '{r.official_split}'"
            )
        # Khoảng khung (D05): (0, 0) = toàn bộ video; còn lại phải là đoạn [bắt, kết)
        # không rỗng và n_frames phải khớp độ dài khoảng — chặn dòng trỏ path cả buổi
        # nhưng clip_id/implied range lệch (phản hồi checker D05 lần 1).
        if r.frame_start < 0 or r.frame_end < r.frame_start:
            raise ValueError(
                f"{vi_tri}: khoảng khung không hợp lệ "
                f"(frame_start={r.frame_start}, frame_end={r.frame_end})"
            )
        if r.frame_end > 0:
            if r.frame_end == r.frame_start:
                raise ValueError(
                    f"{vi_tri}: đoạn cắt rỗng (frame_start == frame_end == {r.frame_end})"
                )
            if r.n_frames != r.frame_end - r.frame_start:
                raise ValueError(
                    f"{vi_tri}: n_frames={r.n_frames} không khớp khoảng khung "
                    f"frame_end - frame_start = {r.frame_end - r.frame_start}"
                )
        if r.rotate not in GOC_XOAY_HOP_LE:
            raise ValueError(
                f"{vi_tri}: rotate phải thuộc {GOC_XOAY_HOP_LE}, nhận {r.rotate}"
            )
        if r.clip_id in da_thay:
            raise ValueError(f"{vi_tri}: clip_id '{r.clip_id}' bị trùng")
        da_thay.add(r.clip_id)
