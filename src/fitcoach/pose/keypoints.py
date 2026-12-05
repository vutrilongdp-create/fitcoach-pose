"""Bảng khớp COCO-17 — nguồn sự thật duy nhất cho mọi module của đề tài.

Mọi module khác (trích keypoint, góc, nhận dạng bài, đếm rep) đều import từ đây,
không tự khai báo lại bảng khớp. Giao diện chuẩn giữa các tầng: mỗi khung ảnh →
mảng (..., 17, 3) = (x, y, độ tin cậy) theo thứ tự ``COCO17`` bên dưới, toạ độ
đơn vị pixel ảnh gốc.

Nguồn:
- ``COCO17``, ``FLIP_PAIRS``, ``SKELETON``: quy ước bộ dữ liệu COCO keypoints
  (cocoapi — thứ tự 17 khớp và bộ cạnh xương dùng để vẽ).
- ``PENN13``: thứ tự 13 khớp của bộ dữ liệu Penn Action (README bộ dữ liệu,
  Bertasius et al. 2016); ghi nhận theo phiếu P01 vì task không dùng mạng để tra.
- ``MP33_TO_COCO17``: bảng ánh xạ MediaPipe Pose (BlazePose) 33 landmark →
  COCO-17, chỉ số đúng như phiếu P01 ghi.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "COCO17",
    "FLIP_PAIRS",
    "SKELETON",
    "flip_keypoints",
    "doi_slot_trai_phai_than",
    "PENN13",
    "PENN13_TO_COCO17",
    "PENN_HEAD_APPROX",
    "penn13_to_coco17",
    "MP33_TO_COCO17",
    "mp33_to_coco17",
    "ANGLE_DEFS",
    "ANGLE_FLIP_PAIRS",
    "joint_angles",
    "trunk_inclination",
]

# ---------------------------------------------------------------------------
# COCO-17
# ---------------------------------------------------------------------------

# 17 khớp COCO đúng thứ tự chuẩn (chỉ số 0–16).
COCO17: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Cặp khớp đối xứng trái ↔ phải (chỉ số COCO17); nose (0) không có cặp.
FLIP_PAIRS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
)

# Cạnh xương COCO-17 (cặp chỉ số, cạnh vô hướng) dùng để vẽ khung xương —
# bộ 19 cạnh COCO. [ĐỌC — quy ước cocoapi; đã hiệu chỉnh theo phản hồi checker
# lần 1: bỏ 2 cạnh mũi–cổ chân (0,15)/(0,16) sai về giải phẫu và 2 cạnh
# gối–cổ chân bị lặp theo chiều ngược]
SKELETON: tuple[tuple[int, int], ...] = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)


def flip_keypoints(kps: np.ndarray, width: float) -> np.ndarray:
    """Lật ngang khung xương: ``x' = width - 1 - x`` và đổi cặp trái ↔ phải.

    Tham số:
        kps: mảng (..., 17, 3) = (x, y, độ tin cậy / visibility).
        width: bề rộng ảnh gốc (pixel).

    Trả về: mảng MỚI cùng hình dạng, dtype không đổi; độ tin cậy đi theo khớp
    được hoán đổi (vai trái mới mang giá trị của vai phải cũ với x đã đảo).
    Lật hai lần với cùng ``width`` cho về đúng mảng ban đầu.
    """
    kps = np.asarray(kps)
    if kps.ndim < 2 or kps.shape[-2:] != (17, 3):
        raise ValueError(f"kps phải có hình (..., 17, 3), nhận được {kps.shape}")
    # 1) Hoán đổi cả hàng (x, y, độ tin cậy) theo cặp trái ↔ phải.
    ket_qua = kps.copy()
    for i, j in FLIP_PAIRS:
        ket_qua[..., i, :] = kps[..., j, :]
        ket_qua[..., j, :] = kps[..., i, :]
    # 2) Đảo x của từng vị trí SAU khi hoán đổi (x mới = width - 1 - x tại chỗ).
    ket_qua[..., 0] = width - 1 - ket_qua[..., 0]
    return ket_qua


# ---------------------------------------------------------------------------
# Penn Action 13 khớp → COCO-17
# ---------------------------------------------------------------------------

# Thứ tự 13 khớp Penn Action (README bộ dữ liệu).
PENN13: tuple[str, ...] = (
    "head",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
)

# PENN13_TO_COCO17[k] = chỉ số COCO-17 của khớp Penn Action thứ k.
PENN13_TO_COCO17: tuple[int, ...] = (
    0,  # head → nose (XẤP XỈ — xem PENN_HEAD_APPROX)
    5,  # l_shoulder
    6,  # r_shoulder
    7,  # l_elbow
    8,  # r_elbow
    9,  # l_wrist
    10,  # r_wrist
    11,  # l_hip
    12,  # r_hip
    13,  # l_knee
    14,  # r_knee
    15,  # l_ankle
    16,  # r_ankle
)

# Penn Action không có mắt/tai riêng; dùng khớp "head" làm xấp xỉ của nose.
PENN_HEAD_APPROX = True

# Các khớp COCO-17 không có trong Penn Action (mắt, tai) → visibility = 0.
PENN_MISSING_COCO17: tuple[int, ...] = (1, 2, 3, 4)


def penn13_to_coco17(
    joints: np.ndarray, vis: np.ndarray
) -> np.ndarray:
    """Ánh xạ khớp Penn Action 13 khớp sang COCO-17.

    Tham số:
        joints: (..., 13, 2) = (x, y) theo pixel.
        vis: (..., 13) visibility / độ tin cậy của từng khớp Penn Action.

    Trả về: (..., 17, 3) = (x, y, vis). ``head`` → ``nose`` là XẤP XỈ
    (``PENN_HEAD_APPROX = True``); mắt / tai không có trong Penn Action nên
    toạ độ điền 0 và visibility = 0 (bỏ khỏi loss và metric).
    """
    joints = np.asarray(joints, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    if joints.ndim < 2 or joints.shape[-2:] != (13, 2):
        raise ValueError(f"joints phải có hình (..., 13, 2), nhận được {joints.shape}")
    if vis.shape != joints.shape[:-1]:
        raise ValueError(
            f"vis phải có hình {joints.shape[:-1]} (13 khớp), nhận được {vis.shape}"
        )
    ket_qua = np.zeros(joints.shape[:-2] + (17, 3), dtype=np.float64)
    for k, chi_so_coco in enumerate(PENN13_TO_COCO17):
        ket_qua[..., chi_so_coco, :2] = joints[..., k, :]
        ket_qua[..., chi_so_coco, 2] = vis[..., k]
    return ket_qua


# ---------------------------------------------------------------------------
# MediaPipe Pose 33 landmark → COCO-17
# ---------------------------------------------------------------------------

# MP33_TO_COCO17[i] = chỉ số landmark MediaPipe của khớp COCO-17 thứ i
# (nose 0, l_eye 2, r_eye 5, l_ear 7, r_ear 8, l_shoulder 11, r_shoulder 12,
#  l_elbow 13, r_elbow 14, l_wrist 15, r_wrist 16, l_hip 23, r_hip 24,
#  l_knee 25, r_knee 26, l_ankle 27, r_ankle 28 — đủ 17 khớp, không thiếu).
MP33_TO_COCO17: tuple[int, ...] = (
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
)


def mp33_to_coco17(lm: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Ánh xạ MediaPipe Pose 33 landmark sang COCO-17.

    Tham số:
        lm: (..., 33, >=2) — chỉ dùng 2 cột đầu (x, y); z (nếu có) bị bỏ qua.
        vis: (..., 33) visibility / độ tin cậy của từng landmark.

    Trả về: (..., 17, 3) = (x, y, vis).
    """
    lm = np.asarray(lm, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    if lm.ndim < 2 or lm.shape[-2] != 33 or lm.shape[-1] < 2:
        raise ValueError(f"lm phải có hình (..., 33, >=2), nhận được {lm.shape}")
    if vis.shape != lm.shape[:-1]:
        raise ValueError(
            f"vis phải có hình {lm.shape[:-1]} (33 landmark), nhận được {vis.shape}"
        )
    ket_qua = np.zeros(lm.shape[:-2] + (17, 3), dtype=np.float64)
    for i, chi_so_mp in enumerate(MP33_TO_COCO17):
        ket_qua[..., i, :2] = lm[..., chi_so_mp, :2]
        ket_qua[..., i, 2] = vis[..., chi_so_mp]
    return ket_qua


# ---------------------------------------------------------------------------
# Góc khớp
# ---------------------------------------------------------------------------

# Tên góc → bộ 3 chỉ số COCO-17 (đỉnh góc nằm giữa).
ANGLE_DEFS: dict[str, tuple[int, int, int]] = {
    "l_knee": (11, 13, 15),  # gối trái: hông trái – gối trái – cổ chân trái
    "r_knee": (12, 14, 16),  # gối phải
    "l_hip": (5, 11, 13),  # hông trái: vai trái – hông trái – gối trái
    "r_hip": (6, 12, 14),  # hông phải
    "l_elbow": (5, 7, 9),  # khuỷu trái: vai trái – khuỷu trái – cổ tay trái
    "r_elbow": (6, 8, 10),  # khuỷu phải
    "l_shoulder": (11, 5, 7),  # vai trái: hông trái – vai trái – khuỷu trái
    "r_shoulder": (12, 6, 8),  # vai phải
}

# Cặp tên góc đối xứng trái ↔ phải khi lật ngang khung xương.
ANGLE_FLIP_PAIRS: tuple[tuple[str, str], ...] = (
    ("l_knee", "r_knee"),
    ("l_hip", "r_hip"),
    ("l_elbow", "r_elbow"),
    ("l_shoulder", "r_shoulder"),
)


def joint_angles(
    kps: np.ndarray, min_conf: float = 0.3
) -> dict[str, np.ndarray]:
    """Tính góc khớp (đơn vị độ, giá trị trong [0, 180]) từ khung xương COCO-17.

    Tham số:
        kps: (..., 17, 3) = (x, y, độ tin cậy).
        min_conf: ngưỡng độ tin cậy tối thiểu của mỗi khớp trong bộ 3.

    Trả về: dict tên góc (khoá theo ``ANGLE_DEFS``) → mảng hình dạng (...),
    NaN khi một trong 3 khớp có độ tin cậy < ``min_conf`` hoặc hai vector
    tạo góc suy biến (một trong hai có độ dài 0).
    """
    kps = np.asarray(kps, dtype=np.float64)
    if kps.ndim < 2 or kps.shape[-2:] != (17, 3):
        raise ValueError(f"kps phải có hình (..., 17, 3), nhận được {kps.shape}")
    ket_qua: dict[str, np.ndarray] = {}
    for ten, (i, j, k) in ANGLE_DEFS.items():
        vec_a = kps[..., i, :2] - kps[..., j, :2]  # đỉnh → khớp 1
        vec_b = kps[..., k, :2] - kps[..., j, :2]  # đỉnh → khớp 2
        dot = np.sum(vec_a * vec_b, axis=-1)
        do_dai = np.linalg.norm(vec_a, axis=-1) * np.linalg.norm(vec_b, axis=-1)
        hop_le = do_dai > 0
        cos_goc = np.where(hop_le, dot / np.where(hop_le, do_dai, 1.0), np.nan)
        goc = np.degrees(np.arccos(np.clip(cos_goc, -1.0, 1.0)))
        kem_tin = (
            (kps[..., i, 2] < min_conf)
            | (kps[..., j, 2] < min_conf)
            | (kps[..., k, 2] < min_conf)
        )
        ket_qua[ten] = np.where(kem_tin, np.nan, goc)
    return ket_qua


def trunk_inclination(kps: np.ndarray) -> np.ndarray:
    """Độ nghiêng thân (độ) so với phương thẳng đứng.

    Góc giữa đoạn ``giữa-hông → giữa-vai`` với trục đứng: 0° khi đứng thẳng
    (vai trên hông hoặc ngược), 90° khi nằm ngang. ``kps``: (..., 17, 3).
    Trả về mảng hình dạng (...); NaN khi đoạn suy biến (hai điểm trùng nhau)
    hoặc toạ độ chứa NaN.
    """
    kps = np.asarray(kps, dtype=np.float64)
    if kps.ndim < 2 or kps.shape[-2:] != (17, 3):
        raise ValueError(f"kps phải có hình (..., 17, 3), nhận được {kps.shape}")
    giua_hong = 0.5 * (kps[..., 11, :2] + kps[..., 12, :2])
    giua_vai = 0.5 * (kps[..., 5, :2] + kps[..., 6, :2])
    vec = giua_vai - giua_hong
    do_dai = np.linalg.norm(vec, axis=-1)
    hop_le = do_dai > 0
    # cos(góc lệch khỏi trục đứng) = |thành phần đứng| / độ dài đoạn.
    cos_goc = np.where(hop_le, np.abs(vec[..., 1]) / np.where(hop_le, do_dai, 1.0), np.nan)
    goc = np.degrees(np.arccos(np.clip(cos_goc, -1.0, 1.0)))
    return goc


def doi_slot_trai_phai_than(kps17: np.ndarray) -> np.ndarray:
    """Đổi chéo NHÃN 6 cặp trái/phải thân (vai→cổ chân) trên (..., 17, C), không đảo toạ độ x.

    Dùng cho nhãn Penn: đa số chuỗi ghi trái/phải ngược quy ước COCO
    (reports/results/penn_lr_convention.json), nên P13 cho mẫu Penn thử cả hai cách.
    """
    ket_qua = np.array(kps17, copy=True)
    for i, j in FLIP_PAIRS:
        if i >= 5:
            ket_qua[..., i, :] = kps17[..., j, :]
            ket_qua[..., j, :] = kps17[..., i, :]
    return ket_qua
