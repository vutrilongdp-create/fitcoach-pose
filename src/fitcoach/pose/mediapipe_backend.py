"""Backend MediaPipe Pose Landmarker — keypoint "giáo viên"/mốc cho đề tài.

Dùng cho thí nghiệm S4 (đề xuất 03): so keypoint model tự xây vs MediaPipe.
Nguyên tắc (KINH_NGHIEM A.2/R-20): MỖI CLIP MỘT LANDMARKER MỚI (chế độ
``video``), timestamp = ``i * 1000 / fps`` tăng đơn điệu tính từ chỉ số khung —
không dùng đồng hồ thực, không dùng lại landmarker giữa các clip.

Giao diện chuẩn đầu ra: ``kps17`` (T, 17, 3) = (x, y, độ tin cậy) theo
``COCO17`` — toạ độ PIXEL ảnh gốc (MediaPipe trả toạ độ chuẩn hoá [0,1],
được nhân width/height của từng khung).
"""

from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from fitcoach.pose.keypoints import mp33_to_coco17
from fitcoach.paths import data_root

__all__ = [
    "MODEL_NAME",
    "mediapipe_version",
    "duong_model",
    "tai_model",
    "make_landmarker",
    "run_clip",
    "ten_an_toan",
]

MODEL_NAME = "pose_landmarker_full"

# URL chính thức của MediaPipe (tài liệu MediaPipe Tasks — ĐỌC).
_URL_MODEL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


def mediapipe_version() -> str:
    """Phiên bản mediapipe đang cài (in ra làm bằng chứng cho báo cáo)."""
    import mediapipe as mp  # import trễ — nặng, chỉ cần khi chạy thật

    return str(mp.__version__)


def duong_model() -> Path:
    """Đường dẫn model trong ``FITCOACH_DATA/models/`` (ngoài repo)."""
    return data_root() / "models" / f"{MODEL_NAME}.task"


def tai_model(bo_qua_khi_co: bool = True) -> Path:
    """Tải ``pose_landmarker_full.task`` về ``FITCOACH_DATA/models/`` nếu chưa có.

    - Kiểm tra dung lượng trống trước khi tải: < 3 GB → ``RuntimeError``
      (KINH_NGHIEM C).
    - Tải theo luồng vào file ``.part`` rồi đổi tên — file dở dang không bị
      coi là đã có; in tiến độ mỗi ~1 MB.
    - ``bo_qua_khi_co=True``: file đã có (size > 0) → trả về ngay, không tải.
    """
    duong = duong_model()
    if bo_qua_khi_co and duong.exists() and duong.stat().st_size > 0:
        return duong
    duong.parent.mkdir(parents=True, exist_ok=True)
    con_trong = shutil.disk_usage(str(data_root())).free
    if con_trong < 3 * 1024**3:
        raise RuntimeError(
            f"ổ chứa FITCOACH_DATA chỉ còn {con_trong / 1024**3:.1f} GB (< 3 GB) — không tải model"
        )
    file_tam = duong.with_suffix(".task.part")
    da_tai = 0
    with urlopen(_URL_MODEL, timeout=60) as nguon, open(file_tam, "wb") as dich:
        while True:
            phan = nguon.read(256 * 1024)
            if not phan:
                break
            dich.write(phan)
            da_tai += len(phan)
            if da_tai // (1024 * 1024) != (da_tai - len(phan)) // (1024 * 1024):
                print(f"  tải model: {da_tai / 1024**2:.1f} MB...", flush=True)
    if da_tai <= 0:
        file_tam.unlink(missing_ok=True)
        raise RuntimeError(f"tải model thất bại (0 byte): {_URL_MODEL}")
    os.replace(file_tam, duong)
    print(f"  đã tải model {MODEL_NAME}: {da_tai / 1024**2:.1f} MB → {duong}", flush=True)
    return duong


def make_landmarker(
    mode: str = "video", num_poses: int = 1, duong_model_: str | Path | None = None
):
    """Tạo ``PoseLandmarker``; ``mode`` ∈ {"video", "image"}.

    ``video`` dùng cho clip: ``detect_for_video(image, timestamp_ms)`` với
    timestamp tăng đơn điệu. ``duong_model_`` cho phép chỉ định file model
    (mặc định tải/tìm ở ``FITCOACH_DATA/models/``).
    """
    import mediapipe as mp  # import trễ — nặng
    from mediapipe.tasks.python import vision as mp_vision

    if mode not in ("video", "image"):
        raise ValueError(f"mode phải là 'video' hoặc 'image', nhận {mode!r}")
    duong = Path(duong_model_) if duong_model_ is not None else tai_model()
    che_do = mp_vision.RunningMode.VIDEO if mode == "video" else mp_vision.RunningMode.IMAGE
    tuy_chon = mp_vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(duong)),
        running_mode=che_do,
        num_poses=num_poses,
    )
    return mp_vision.PoseLandmarker.create_from_options(tuy_chon)


def ten_an_toan(clip_id: str) -> str:
    """Tên file an toàn từ ``clip_id``: giữ [A-Za-z0-9._-], ký tự khác → '_'.

    Đơn ánh trên tập tên đã an toàn: ``ten_an_toan(ten_an_toan(x)) ==
    ten_an_toan(x)`` (test kiểm chứng) — tránh hai clip_id khác nhau đè npz
    của nhau.
    """
    ten = re.sub(r"[^A-Za-z0-9._-]", "_", str(clip_id))
    return ten if ten else "clip"


def run_clip(frames_iter, fps: float, tao_landmarker=None) -> dict:
    """Chạy MỘT clip qua MediaPipe Pose — tự tạo và đóng landmarker riêng.

    Tham số:
        frames_iter: sinh khung BGR (H, W, 3) uint8 (vd ``iter_frames`` của A06).
        fps: fps của clip — timestamp = ``i * 1000 / fps`` (KINH_NGHIEM A.2/R-20).
        tao_landmarker: hàm tạo landmarker (mặc định ``make_landmarker``) —
            cho phép thay giả trong test (không cần model thật).

    Trả về dict:
        kps17 (T, 17, 3) float32: (x, y, conf) theo COCO17, toạ độ PIXEL ảnh
            gốc (MediaPipe trả chuẩn hoá [0,1] → nhân width/height từng khung);
            khung không phát hiện người → hàng 0.
        raw33 (T, 33, 4) float32: (x, y, z, visibility) chuẩn hoá của MediaPipe.
        timestamps_ms (T,) float: ``i * 1000 / fps``.
        detected (T,) bool: khung có người hay không.

    Timestamp truyền vào MediaPipe là int ms (làm tròn) — phải tăng ngặt;
    fps quá cao làm tròn trùng nhau → ``ValueError``.
    """
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    khung = []
    for f in frames_iter:
        f = np.asarray(f)
        if f.ndim != 3 or f.shape[2] != 3:
            raise ValueError(f"khung phải (H, W, 3), nhận được {f.shape}")
        khung.append(f)
    if not khung:
        raise ValueError("clip rỗng (0 khung)")

    import mediapipe as mp  # import trễ — nặng

    tao = tao_landmarker if tao_landmarker is not None else make_landmarker
    landmarker = tao()
    T = len(khung)
    kps17 = np.zeros((T, 17, 3), dtype=np.float32)
    raw33 = np.zeros((T, 33, 4), dtype=np.float32)
    timestamps_ms = np.zeros(T, dtype=np.float32)
    detected = np.zeros(T, dtype=bool)
    ts_int_truoc = -1
    try:
        for i, f in enumerate(khung):
            cao, rong = f.shape[:2]
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            anh_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = i * 1000.0 / float(fps)
            ts_int = int(round(ts_ms))
            if ts_int <= ts_int_truoc:
                raise ValueError(
                    f"timestamp int trùng/tụt ({ts_int} sau {ts_int_truoc}) — fps quá cao ({fps})"
                )
            ts_int_truoc = ts_int
            kq = landmarker.detect_for_video(anh_mp, ts_int)
            timestamps_ms[i] = ts_ms
            cac_diem = getattr(kq, "pose_landmarks", None)
            if cac_diem:
                detected[i] = True
                lm = cac_diem[0]  # num_poses=1 → đúng 1 người
                toa_do = np.array([[p.x, p.y] for p in lm], dtype=np.float64)
                tin_cay = np.array([p.visibility for p in lm], dtype=np.float64)
                kps17[i] = mp33_to_coco17(toa_do, tin_cay)
                kps17[i, :, 0] *= rong  # chuẩn hoá → pixel ảnh gốc
                kps17[i, :, 1] *= cao
                for k, p in enumerate(lm):
                    raw33[i, k] = (p.x, p.y, p.z, p.visibility)
    finally:
        dong = getattr(landmarker, "close", None)
        if callable(dong):
            dong()
    return {
        "kps17": kps17,
        "raw33": raw33,
        "timestamps_ms": timestamps_ms,
        "detected": detected,
    }
