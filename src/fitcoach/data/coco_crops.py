"""Cắt người từ ảnh COCO + biến đổi toạ độ keypoint (task D07).

Phục vụ train model pose local: mỗi người = một crop 240×320 (W×H, tỉ lệ 3:4) cắt
theo bbox nới ``pad`` kèm affine 2×3 (ảnh gốc → crop) để biến đổi toạ độ 17 khớp
COCO (thứ tự ``fitcoach.pose.keypoints.COCO17``) sang toạ độ crop và ngược lại.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from fitcoach.paths import cache_dir

# Kích thước crop chuẩn của task D07 (W×H, tỉ lệ 3:4).
OUT_W, OUT_H = 240, 320


def affine_person(
    bbox: Sequence[float] | np.ndarray,
    out_wh: tuple[int, int] = (OUT_W, OUT_H),
    pad: float = 1.25,
) -> np.ndarray:
    """Affine 2×3 (ảnh gốc → crop) cho ``bbox`` (x, y, w, h) nới ``pad`` chuẩn tỉ
    lệ W:H của ``out_wh`` — CHỈ phụ thuộc bbox và tham số hình học, KHÔNG cần ảnh
    (dùng để dựng lại record của crop đã có mà không tải lại ảnh)."""
    if len(out_wh) != 2 or out_wh[0] <= 0 or out_wh[1] <= 0:
        raise ValueError(f"out_wh không hợp lệ: {out_wh}")
    if pad <= 0:
        raise ValueError(f"pad phải > 0, nhận {pad}")
    w_out, h_out = float(out_wh[0]), float(out_wh[1])
    x, y, bw, bh = (float(v) for v in list(bbox)[:4])
    if bw <= 0 or bh <= 0:
        raise ValueError(f"bbox w/h phải > 0, nhận ({bw}, {bh})")
    cx, cy = x + bw / 2.0, y + bh / 2.0
    ew, eh = bw * pad, bh * pad
    # chuẩn tỉ lệ W:H theo out_wh: giữ chiều lớn, mở rộng chiều còn lại quanh tâm
    ti_le = w_out / h_out
    if ew / eh > ti_le:
        eh = ew / ti_le
    else:
        ew = eh * ti_le
    s = h_out / eh  # scale gốc → crop (cả hai chiều, vì tỉ lệ đã khớp)
    goc_x, goc_y = cx - ew / 2.0, cy - eh / 2.0  # góc trái trên vùng crop trong ảnh gốc
    return np.array(
        [
            [s, 0.0, -goc_x * s],
            [0.0, s, -goc_y * s],
        ],
        dtype=np.float64,
    )


def crop_person(
    img: np.ndarray,
    bbox: Sequence[float] | np.ndarray,
    out_wh: tuple[int, int] = (OUT_W, OUT_H),
    pad: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Cắt vùng ``bbox`` (x, y, w, h pixel ảnh gốc) nới ``pad``, chuẩn tỉ lệ W:H
    của ``out_wh`` (mặc định 3:4) rồi warp về ``out_wh``.

    Trả về ``(crop, affine)``: affine 2×3 biến toạ độ ẢNH GỐC → toạ độ CROP.
    Vùng crop có thể tràn ra ngoài ảnh gốc — phần ngoài được tô đen
    (BORDER_CONSTANT); keypoint nằm ngoài crop sẽ có toạ độ ngoài [0,W)×[0,H).
    """
    affine = affine_person(bbox, out_wh, pad)
    w_out, h_out = int(out_wh[0]), int(out_wh[1])
    crop = cv2.warpAffine(
        img,
        affine,
        (w_out, h_out),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return crop, affine


def transform_keypoints(kps: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """(N,3) keypoint toạ độ ẢNH GỐC → toạ độ CROP theo affine 2×3 (giữ cột v)."""
    kps = np.asarray(kps, dtype=np.float64)
    if kps.ndim != 2 or kps.shape[1] != 3:
        raise ValueError(f"kps phải (N,3), nhận {kps.shape}")
    affine = np.asarray(affine, dtype=np.float64)
    xy = kps[:, :2] @ affine[:, :2].T + affine[:, 2]
    return np.concatenate([xy, kps[:, 2:3]], axis=1)


def invert_affine(affine: np.ndarray) -> np.ndarray:
    """Nghịch đảo affine 2×3 (crop → ảnh gốc): [A|b] → [A⁻¹ | −A⁻¹b]."""
    a = np.asarray(affine, dtype=np.float64)
    if a.shape != (2, 3):
        raise ValueError(f"affine phải 2×3, nhận {a.shape}")
    A, b = a[:, :2], a[:, 2]
    A_inv = np.linalg.inv(A)
    return np.concatenate([A_inv, -(A_inv @ b[:, None])], axis=1)


def load_annotations(split: str, root: str | Path | None = None) -> list[dict]:
    """Đọc ``annotations_{split}.json`` của tập con COCO đã cắt.

    ``root`` mặc định ``FITCOACH_DATA/cache/coco_crops``; split ∈ {"train", "val"}.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split phải 'train'/'val', nhận '{split}'")
    goc = Path(root) if root is not None else cache_dir("coco_crops")
    file = goc / f"annotations_{split}.json"
    with file.open("r", encoding="utf-8") as f:
        return json.load(f)
