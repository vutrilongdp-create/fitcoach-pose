"""Biến đổi top-down cho pose: bbox → center/scale, affine, tăng cường.

Quy ước: toạ độ pixel hệ ảnh (x phải, y xuống); ``rot_deg > 0`` xoay bản vá
theo chiều kim đồng hồ trong hệ này; ``scale`` là kích thước bản vá (w, h)
tính bằng pixel (đã nhân padding và chỉnh theo tỉ lệ output); affine 2×3 ánh
xạ toạ độ nguồn → toạ độ output (cùng chiều với ``cv2.warpAffine``).

Toàn bộ ngẫu nhiên của ``TopDownAugment`` lấy từ ``np.random.Generator`` truyền
vào (cố định seed ở tầng dataset/test) — lần gọi thứ tự: lật → xoay → co giãn
→ màu → mờ → che. [SUY LUẬN — thứ tự là quy ước của module này]

Khi lật: ảnh được phản xạ bằng cách GỘP ma trận lật vào affine
(``M_tong = M @ Flip``) thay vì lật mảng ảnh trước — tâm bản vá cũng phản xạ
theo (x → W−1−x) nên cửa sổ cắt vẫn bám đúng người lệch tâm; khớp đổi cặp qua
``flip_keypoints``. ``meta["affine_inv"]`` vì thế đưa toạ độ output thẳng về
ảnh GỐC; để hoàn tác về đúng SLOT khớp gốc chỉ cần đổi cặp L/R thêm một lần
(không cần đảo x nữa).
"""

from __future__ import annotations

import cv2
import numpy as np

from fitcoach.pose.keypoints import flip_keypoints

__all__ = [
    "bbox_to_center_scale",
    "scale_khi_xoay_90",
    "get_affine",
    "affine_points",
    "TopDownAugment",
]


def _noi_theo_ti_le(w: float, h: float, aspect: float) -> np.ndarray:
    if w / h > aspect:
        h = w / aspect
    else:
        w = h * aspect
    return np.array([w, h])


def bbox_to_center_scale(
    bbox, aspect: float = 192 / 256, padding: float = 1.25
) -> tuple[np.ndarray, np.ndarray]:
    """bbox (x1, y1, x2, y2) → (center (2,), scale (2,)) theo tỉ lệ output.

    ``aspect`` = W_out / H_out (mặc định 192/256 cho input 256×192). w/h của
    bbox được giãn về đúng tỉ lệ ``aspect`` rồi nhân ``padding``.
    """
    bbox = np.asarray(bbox, dtype=np.float64).reshape(-1)
    if bbox.shape[0] != 4:
        raise ValueError(f"bbox phải có 4 số (x1,y1,x2,y2), nhận được {bbox.shape}")
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        raise ValueError(f"bbox rỗng hoặc đảo chiều: {bbox.tolist()}")
    center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    scale = _noi_theo_ti_le(w, h, aspect) * float(padding)
    return center, scale


def scale_khi_xoay_90(scale, aspect: float) -> np.ndarray:
    """Đổi trục (w, h) rồi nới cạnh thiếu để vừa tỉ lệ W_out / H_out."""
    w, h = np.asarray(scale, dtype=np.float64).reshape(2)
    return _noi_theo_ti_le(h, w, aspect)


def get_affine(
    center, scale, rot_deg: float, out_wh, inv: bool = False
) -> np.ndarray:
    """Ma trận affine 2×3: bản vá (center, scale, rot_deg) → ảnh out_wh (w, h).

    ``scale`` = (w, h) của bản vá (pixel); trục x của bản vá quay góc
    ``rot_deg`` trong hệ toạ độ ảnh. ``inv=True`` trả về ma trận nghịch đảo
    (toạ độ output → toạ độ nguồn).
    """
    center = np.asarray(center, dtype=np.float64).reshape(2)
    scale = np.asarray(scale, dtype=np.float64).reshape(-1)
    if scale.size == 1:
        scale = np.array([scale[0], scale[0]])
    if scale.shape[0] != 2:
        raise ValueError(f"scale phải có 2 số (w, h), nhận được {scale.shape}")
    out_w, out_h = int(out_wh[0]), int(out_wh[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"out_wh phải dương, nhận được {out_wh}")
    theta = np.pi * float(rot_deg) / 180.0
    truc_x = np.array([np.cos(theta), np.sin(theta)])  # chiều ngang bản vá
    truc_y = np.array([-np.sin(theta), np.cos(theta)])  # chiều dọc bản vá
    src = np.stack(
        [
            center,
            center + truc_x * (scale[0] / 2.0),
            center + truc_y * (scale[1] / 2.0),
        ]
    )
    dst = np.array(
        [
            [out_w / 2.0, out_h / 2.0],
            [out_w, out_h / 2.0],
            [out_w / 2.0, out_h],
        ]
    )
    M = cv2.getAffineTransform(
        src.astype(np.float32), dst.astype(np.float32)
    ).astype(np.float64)
    if inv:
        M = cv2.invertAffineTransform(M.astype(np.float32)).astype(np.float64)
    return M


def affine_points(kps, M) -> np.ndarray:
    """Áp affine 2×3 lên toạ độ (..., N, 2) → (..., N, 2) (không đụng cột vis)."""
    kps = np.asarray(kps, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    if kps.shape[-1] != 2:
        raise ValueError(f"kps phải có cột cuối 2 (x, y), nhận được {kps.shape}")
    if M.shape != (2, 3):
        raise ValueError(f"M phải là ma trận 2×3, nhận được {M.shape}")
    return kps @ M[:, :2].T + M[:, 2]


class TopDownAugment:
    """Tăng cường top-down cho một bản vá người.

    Tham số: ``rot`` (biên độ xoay ±, độ), ``scale`` (khoảng hệ số co giãn),
    ``flip_p`` (xác suất lật ngang — dùng ``flip_keypoints`` nên đổi đúng cặp
    trái↔phải), ``color_p`` (nhiễu sáng/tương phản), ``blur_p`` (mờ Gauss),
    ``occlusion_p`` (che một ô ngẫu nhiên).

    ``p_xoay_90`` là xác suất thay góc xoay thường bằng ``±(90° ± lech_90)``.
    Đổi chiều cửa sổ và nới cho vừa tỉ lệ đầu ra mô phỏng ảnh cắt push-up lúc
    suy luận, với hộp người nằm ngang và vùng cắt không xoay.

    ``__call__(image, kps, center_scale, out_wh, rng)``:
    - ``image``: (H, W, 3) uint8 (BGR hoặc RGB — module không đụng kênh);
    - ``kps``: (17, 3) = (x, y, vis/conf) toạ độ ảnh nguồn;
    - ``center_scale``: (center (2,), scale (2,)) từ ``bbox_to_center_scale``;
    - ``out_wh``: (w, h) ảnh đầu ra;
    - ``rng``: np.random.Generator.
    Trả về ``(image_out uint8, kps_out (17, 3), meta)``; khớp ra ngoài khung
    output → vis = 0; meta gồm ``affine`` (ảnh GỐC → output), ``affine_inv``
    (output → ảnh GỐC — phản xạ lật đã gộp trong ma trận), ``flip`` (cờ cho
    biết cần đổi cặp L/R khi đối chiếu khớp theo slot), ``rot_deg``, ``ty_le``
    và ``xoay_90`` (có chọn góc quanh ±90° hay không).
    Khi lật: tâm bản vá cũng được phản xạ (x → W−1−x) nên người lệch tâm vẫn
    nằm trọn trong cửa sổ cắt.
    """

    def __init__(
        self,
        rot: float = 30,
        scale: tuple[float, float] = (0.75, 1.25),
        flip_p: float = 0.5,
        color_p: float = 0.5,
        blur_p: float = 0.2,
        occlusion_p: float = 0.2,
        p_xoay_90: float = 0.0,
        lech_90: float = 20.0,
    ) -> None:
        self.rot = float(rot)
        self.scale = (float(scale[0]), float(scale[1]))
        self.flip_p = float(flip_p)
        self.color_p = float(color_p)
        self.blur_p = float(blur_p)
        self.occlusion_p = float(occlusion_p)
        self.p_xoay_90 = float(p_xoay_90)
        self.lech_90 = float(lech_90)

    def __call__(
        self,
        image: np.ndarray,
        kps: np.ndarray,
        center_scale: tuple[np.ndarray, np.ndarray],
        out_wh,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"image phải (H, W, 3), nhận được {image.shape}")
        H, W = image.shape[:2]
        kps = np.asarray(kps, dtype=np.float64).copy()
        if kps.shape[-2:] != (17, 3):
            raise ValueError(f"kps phải (17, 3), nhận được {kps.shape}")
        center = np.asarray(center_scale[0], dtype=np.float64).copy()
        scale = np.asarray(center_scale[1], dtype=np.float64)
        out_w, out_h = int(out_wh[0]), int(out_wh[1])
        meta: dict = {"flip": False}

        # 1) Lật ngang: đổi cặp khớp trái↔phải (flip_keypoints) VÀ phản xạ tâm
        #    bản vá (x → W−1−x — cùng quy ước). Phản xạ ảnh gộp vào ma trận
        #    affine (M_tong = M @ Flip): warp trực tiếp trên ảnh GỐC, nhờ đó
        #    affine_inv đưa toạ độ output thẳng về ảnh gốc; cờ "flip" chỉ còn
        #    để biết cần đổi cặp L/R khi đối chiếu khớp theo slot.
        Flip3 = np.array(
            [[-1.0, 0.0, float(W) - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        if rng.random() < self.flip_p:
            kps = flip_keypoints(kps, W)
            center[0] = float(W) - 1.0 - center[0]
            meta["flip"] = True

        # 2) Xoay + co giãn: affine quanh tâm bản vá (trên hệ toạ độ ảnh đã lật).
        # Chỉ rút thêm khi bật xoay 90° để giữ nguyên chuỗi RNG của E1.
        xoay_90 = self.p_xoay_90 > 0 and rng.random() < self.p_xoay_90
        if xoay_90:
            dau = -1 if rng.integers(0, 2) == 0 else 1
            rot_deg = dau * (90.0 + float(rng.uniform(-self.lech_90, self.lech_90)))
            # Cạnh dài chuyển sang chiều ngang, cần nới cửa sổ để giữ đầu và chân.
            scale = scale_khi_xoay_90(scale, out_w / out_h)
        else:
            rot_deg = float(rng.uniform(-self.rot, self.rot)) if self.rot > 0 else 0.0
        ty_le = float(rng.uniform(self.scale[0], self.scale[1]))
        M = get_affine(center, scale * ty_le, rot_deg, (out_w, out_h))
        if meta["flip"]:
            M_3 = np.vstack([M, [0.0, 0.0, 1.0]])
            M_tong = (M_3 @ Flip3)[:2]  # ảnh gốc → output (gồm phản xạ lật)
        else:
            M_tong = M
        image_out = cv2.warpAffine(
            image,
            M_tong.astype(np.float32),
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        kps_xy = affine_points(kps[:, :2], M)
        vis = kps[:, 2].copy()
        trong_khung = (
            (kps_xy[:, 0] >= 0)
            & (kps_xy[:, 0] <= out_w - 1)
            & (kps_xy[:, 1] >= 0)
            & (kps_xy[:, 1] <= out_h - 1)
        )
        vis[~trong_khung] = 0.0  # khớp ra ngoài khung → vis 0
        kps_out = np.concatenate([kps_xy, vis[:, None]], axis=1)

        # 3) Nhiễu màu: nhân độ sáng + cộng lệch (giả lập đơn giản).
        if rng.random() < self.color_p:
            he_so = float(rng.uniform(0.7, 1.3))
            lech = float(rng.uniform(-30.0, 30.0))
            image_out = np.clip(
                image_out.astype(np.float32) * he_so + lech, 0, 255
            ).astype(np.uint8)

        # 4) Mờ Gauss: nhân 3×3 hoặc 5×5.
        if rng.random() < self.blur_p:
            kich = (3, 3) if int(rng.integers(0, 2)) == 0 else (5, 5)
            image_out = cv2.GaussianBlur(image_out, kich, 0)

        # 5) Che một phần: dán ô đen ngẫu nhiên ≤ 1/5 kích thước.
        if rng.random() < self.occlusion_p:
            cao = int(rng.integers(1, max(2, out_h // 5)))
            rong = int(rng.integers(1, max(2, out_w // 5)))
            x0 = int(rng.integers(0, max(1, out_w - rong)))
            y0 = int(rng.integers(0, max(1, out_h - cao)))
            image_out[y0 : y0 + cao, x0 : x0 + rong] = 0

        meta["affine"] = M_tong  # ảnh GỐC → output (gồm phản xạ lật nếu có)
        meta["affine_inv"] = cv2.invertAffineTransform(
            M_tong.astype(np.float32)
        ).astype(np.float64)  # output → ảnh GỐC
        meta["rot_deg"] = rot_deg
        meta["ty_le"] = ty_le
        meta["xoay_90"] = bool(xoay_90)
        return image_out, kps_out, meta
