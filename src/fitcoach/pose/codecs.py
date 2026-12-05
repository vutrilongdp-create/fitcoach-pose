"""Bộ mã hoá / giải mã đích (codec) cho model pose: heatmap, SimCC, hồi quy.

Toạ độ vào/ra LUÔN ở hệ toạ độ ảnh đầu vào của model, ``input_size = (H, W)``
(cao, rộng) — cùng hệ với giao diện keypoint của ``fitcoach.pose.keypoints``.
Mỗi codec có cặp ``encode`` / ``decode``:

- ``encode(kps (17, 3))``: khớp (x, y, độ tin cậy) ở pixel ảnh → đích train.
- ``decode(...)``: đầu ra model → toạ độ pixel ảnh + độ tin cậy. Nhận cả
  ``numpy.ndarray`` và ``torch.Tensor``.

Quy ước chung (chọn đơn giản nhất thoả phiếu — ghi trong báo cáo P02):
- ``weight`` của một khớp = 1.0 khi vis > 0 VÀ toạ độ nằm trong khung
  (0 ≤ x ≤ W-1, 0 ≤ y ≤ H-1) VÀ không phải NaN; ngược lại = 0.0.
- Toạ độ NaN hoặc vis = 0 được encode thành toàn 0 (weight 0 báo downstream bỏ).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "HeatmapCodec",
    "SimCCCodec",
    "RegressionCodec",
    "build_codec",
]


def _to_numpy(x) -> np.ndarray:
    """Chuyển torch.Tensor / array-like sang numpy (không import torch)."""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _weight_khops(kps: np.ndarray, W: int, H: int) -> np.ndarray:
    """Weight (17,) = 1 cho khớp vis > 0, nằm trong khung, không NaN; else 0."""
    x = kps[..., 0]
    y = kps[..., 1]
    vis = kps[..., 2]
    trong_khung = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    hop_le = trong_khung & (vis > 0) & ~np.isnan(x) & ~np.isnan(y)
    return np.where(hop_le, 1.0, 0.0).astype(np.float64)


def _softmax(z: np.ndarray) -> np.ndarray:
    """Softmax theo trục cuối (trượt max để ổn định số học)."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _ky_vong_bin(logits: np.ndarray, tau: float) -> np.ndarray:
    """Lấy vị trí trung bình của các bin theo phân phối softmax."""
    z = logits.astype(np.float64)
    # Trừ đỉnh trước khi chia để logit lớn hoặc tau nhỏ không làm tràn phía dương.
    with np.errstate(over="ignore"):
        p = _softmax((z - z.max(axis=-1, keepdims=True)) / tau)
    return (p * np.arange(z.shape[-1])).sum(axis=-1)


class HeatmapCodec:
    """Mã hoá đích dạng heatmap Gauss 17 kênh.

    Toạ độ ảnh được thu nhỏ về hệ heatmap (tỉ lệ w/W, h/H), vẽ Gauss
    ``exp(-(d^2) / (2 sigma^2))`` biên độ 1 quanh tâm (sigma theo pixel heatmap).
    ``decode`` tìm đỉnh + tinh chỉnh dưới-pixel DARK rút gọn trong miền log:
    khớp parabol 3 điểm trên ln-giá trị (chính xác với Gauss), ở mép hoặc cạnh
    kênh bằng 0 thì dùng công thức một phía với sigma; kết quả chặn vào
    [0, W-1] × [0, H-1]; conf = giá trị cực đại của heatmap.
    """

    def __init__(
        self,
        input_size: tuple[int, int] = (256, 192),
        heatmap_size: tuple[int, int] = (64, 48),
        sigma: float = 2.0,
    ) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))  # (H, W)
        self.heatmap_size = (int(heatmap_size[0]), int(heatmap_size[1]))  # (h, w)
        self.sigma = float(sigma)

    def encode(self, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """kps (17, 3) pixel ảnh → (heatmaps (17, h, w) float32, weight (17,))."""
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (17, 3):
            raise ValueError(f"kps phải có hình (17, 3), nhận được {kps.shape}")
        H, W = self.input_size
        h, w = self.heatmap_size
        weight = _weight_khops(kps, W, H)
        # Tâm Gauss trong hệ heatmap.
        tam_x = kps[:, 0] * (w / W)  # (17,)
        tam_y = kps[:, 1] * (h / H)  # (17,)
        cot = np.arange(w, dtype=np.float64)
        hang = np.arange(h, dtype=np.float64)
        dx2 = (cot[None, :] - tam_x[:, None]) ** 2  # (17, w)
        dy2 = (hang[None, :] - tam_y[:, None]) ** 2  # (17, h)
        heatmaps = np.exp(
            -(dx2[:, None, :] + dy2[:, :, None]) / (2.0 * self.sigma ** 2)
        )  # (17, h, w)
        # Khớp không dùng (weight 0, kể cả toạ độ NaN) → heatmap toàn 0.
        heatmaps[weight == 0.0] = 0.0
        return heatmaps.astype(np.float32), weight

    def decode(self, heatmaps) -> np.ndarray:
        """heatmaps (B, 17, h, w) → (B, 17, 3) = (x, y, conf) pixel ảnh.

        Nhận thêm hình (17, h, w) → trả về (17, 3). Nhận numpy hoặc torch.

        Tinh chỉnh dưới-pixel trong MIỀN LOG (DARK rút gọn — với Gauss là
        chính xác): đỉnh nằm giữa lưới thì khớp parabol 3 điểm trên ln-giá trị;
        đỉnh nằm ở mép hoặc láng giềng bằng 0 thì dùng công thức một phía với
        sigma của codec. Kênh toàn 0 → toạ độ (0, 0) với conf 0 (không NaN).
        Chặn kết quả cuối vào [0, W-1] × [0, H-1].
        """
        hm = _to_numpy(heatmaps)
        H, W = self.input_size
        h, w = self.heatmap_size
        if hm.ndim == 3:
            hm = hm[None]
            mot_khung = True
        else:
            mot_khung = False
        if hm.ndim != 4 or hm.shape[1] != 17 or hm.shape[2:] != (h, w):
            raise ValueError(
                f"heatmaps phải có hình (B, 17, {h}, {w}) hoặc (17, {h}, {w}), "
                f"nhận được {np.asarray(heatmaps).shape}"
            )
        B = hm.shape[0]
        flat = hm.reshape(B, 17, h * w).astype(np.float64)
        idx = flat.argmax(axis=-1)  # (B, 17) — đỉnh sau khi duỗi
        py = idx // w
        px = idx % w
        conf = np.take_along_axis(flat, idx[..., None], axis=-1)[..., 0]  # max
        b = np.arange(B)[:, None]
        j = np.arange(17)[None, :]
        # Láng giềng theo 2 trục (chặn chỉ số vào lưới để lấy giá trị thô).
        Lx = np.take_along_axis(flat, (py * w + np.clip(px - 1, 0, w - 1))[..., None], axis=-1)[..., 0]
        Rx = np.take_along_axis(flat, (py * w + np.clip(px + 1, 0, w - 1))[..., None], axis=-1)[..., 0]
        Ly = np.take_along_axis(flat, (np.clip(py - 1, 0, h - 1) * w + px)[..., None], axis=-1)[..., 0]
        Ry = np.take_along_axis(flat, (np.clip(py + 1, 0, h - 1) * w + px)[..., None], axis=-1)[..., 0]
        # Láng giềng "thật": phải nằm trong lưới và có giá trị > 0.
        co_trai_x = (px > 0) & (Lx > 0)
        co_phai_x = (px < w - 1) & (Rx > 0)
        co_trai_y = (py > 0) & (Ly > 0)
        co_phai_y = (py < h - 1) & (Ry > 0)
        C_ln = np.log(np.maximum(conf, 1e-12))
        L_ln = np.log(np.maximum(Lx, 1e-12))
        R_ln = np.log(np.maximum(Rx, 1e-12))
        T_ln = np.log(np.maximum(Ly, 1e-12))
        D_ln = np.log(np.maximum(Ry, 1e-12))
        sigma2 = self.sigma ** 2

        def _vi_tam(px, co_trai, co_phai, ln_trai, ln_phai):
            """Toạ độ dưới-pixel của một trục: 3 điểm log / một phía / đỉnh trơ."""
            mau = 2.0 * C_ln - ln_trai - ln_phai
            dx3 = np.divide(
                ln_phai - ln_trai,
                2.0 * mau,
                out=np.zeros_like(mau),
                where=mau > 1e-12,
            )
            mu = px.astype(np.float64) + dx3
            mot_phai = (~co_trai) & co_phai  # tâm nằm bên phải đỉnh
            mu = np.where(mot_phai, px + 0.5 + sigma2 * (ln_phai - C_ln), mu)
            mot_trai = co_trai & (~co_phai)  # tâm nằm bên trái đỉnh
            mu = np.where(mot_trai, px - 0.5 - sigma2 * (ln_trai - C_ln), mu)
            tro = (~co_trai) & (~co_phai)  # đỉnh trơ: giữ nguyên bin
            mu = np.where(tro, px.astype(np.float64), mu)
            return mu

        mu_x = _vi_tam(px, co_trai_x, co_phai_x, L_ln, R_ln)
        mu_y = _vi_tam(py, co_trai_y, co_phai_y, T_ln, D_ln)
        hop_le = conf > 0  # kênh toàn 0 (khớp weight 0) → toạ độ 0, conf 0
        x_img = np.where(hop_le, mu_x * (W / w), 0.0)
        y_img = np.where(hop_le, mu_y * (H / h), 0.0)
        x_img = np.clip(x_img, 0.0, W - 1)
        y_img = np.clip(y_img, 0.0, H - 1)
        ket_qua = np.stack([x_img, y_img, conf], axis=-1).astype(np.float32)
        return ket_qua[0] if mot_khung else ket_qua


class SimCCCodec:
    """Mã hoá đích kiểu SimCC: phân loại toạ độ x, y trên trục 1-D.

    Nhãn mềm Gauss (sigma theo đơn vị bin) quanh ``toạ độ × split_ratio``,
    chuẩn hoá tổng = 1. ``decode`` lấy chỉ số bin từ argmax hoặc soft-argmax
    theo từng trục rồi chia ``split_ratio`` để về pixel. Conf là trung bình
    max-softmax của hai trục tính từ logits gốc.

    Thang conf gốc rất nhỏ: model học khớp với nhãn Gauss đã chuẩn hoá tổng = 1,
    nên kể cả khi đoán hoàn hảo max-softmax chỉ bằng đỉnh của nhãn đó
    (≈ 1 / (√(2π)·sigma) ≈ 0,066 với sigma = 6). ``chuan_hoa_conf=True`` chia
    mỗi trục cho đỉnh lý tưởng này rồi cắt về [0, 1], để conf dùng được với các
    ngưỡng kiểu visibility (0,3) ở tầng sau (P14).
    """

    def __init__(
        self,
        input_size: tuple[int, int] = (256, 192),
        split_ratio: float = 2.0,
        sigma: float = 6.0,
    ) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))  # (H, W)
        self.split_ratio = float(split_ratio)
        self.sigma = float(sigma)
        H, W = self.input_size
        self.so_bin_x = int(round(W * self.split_ratio))
        self.so_bin_y = int(round(H * self.split_ratio))

    def dinh_ly_tuong(self) -> tuple[float, float]:
        """Đỉnh của nhãn Gauss chuẩn hoá khi khớp nằm giữa ảnh, theo (trục x, trục y)."""
        H, W = self.input_size
        x_t, y_t, _ = self.encode(np.array([[W / 2.0, H / 2.0, 2.0]] * 17))
        return float(x_t[0].max()), float(y_t[0].max())

    def encode(self, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """kps (17, 3) → (x_target (17, W·k), y_target (17, H·k), weight (17,))."""
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (17, 3):
            raise ValueError(f"kps phải có hình (17, 3), nhận được {kps.shape}")
        H, W = self.input_size
        weight = _weight_khops(kps, W, H)
        bin_x = np.arange(self.so_bin_x, dtype=np.float64)
        bin_y = np.arange(self.so_bin_y, dtype=np.float64)
        tam_x = kps[:, 0] * self.split_ratio
        tam_y = kps[:, 1] * self.split_ratio
        x_target = np.exp(-((bin_x[None, :] - tam_x[:, None]) ** 2) / (2.0 * self.sigma ** 2))
        y_target = np.exp(-((bin_y[None, :] - tam_y[:, None]) ** 2) / (2.0 * self.sigma ** 2))
        # Chuẩn hoá mỗi khớp thành phân phối (tổng = 1); khớp NaN → toàn 0.
        x_target[weight == 0.0] = 0.0
        y_target[weight == 0.0] = 0.0
        tong_x = x_target.sum(axis=-1, keepdims=True)
        tong_y = y_target.sum(axis=-1, keepdims=True)
        x_target = np.divide(x_target, tong_x, out=np.zeros_like(x_target), where=tong_x > 0)
        y_target = np.divide(y_target, tong_y, out=np.zeros_like(y_target), where=tong_y > 0)
        return x_target.astype(np.float32), y_target.astype(np.float32), weight

    def decode(
        self, x_logits, y_logits, tau: float | None = None, chuan_hoa_conf: bool = False
    ) -> np.ndarray:
        """(x_logits (B, 17, W·k), y_logits (B, 17, H·k)) → (B, 17, 3) pixel ảnh.

        Nhận thêm hình (17, W·k)/(17, H·k) (không batch) → trả về (17, 3).
        Nhận numpy hoặc torch. ``tau=None`` dùng argmax như mặc định, ``tau > 0``
        lấy kỳ vọng theo softmax(logits / tau). Cả hai dùng cùng thang conf.
        """
        xl = _to_numpy(x_logits)
        yl = _to_numpy(y_logits)
        H, W = self.input_size
        if xl.ndim == 2:  # một khung không batch: (17, W·k)
            xl = xl[None]
            yl = yl[None]
            mot_khung = True
        else:
            mot_khung = False
        if xl.ndim != 3 or xl.shape[1] != 17 or xl.shape[2] != self.so_bin_x:
            raise ValueError(
                f"x_logits phải có hình (B, 17, {self.so_bin_x}), nhận được {np.asarray(x_logits).shape}"
            )
        if yl.ndim != 3 or yl.shape[1] != 17 or yl.shape[2] != self.so_bin_y:
            raise ValueError(
                f"y_logits phải có hình (B, 17, {self.so_bin_y}), nhận được {np.asarray(yl).shape}"
            )
        if tau is None:
            bin_x = xl.argmax(axis=-1)
            bin_y = yl.argmax(axis=-1)
        else:
            if not np.isfinite(tau) or tau <= 0:
                raise ValueError(f"tau phải là số hữu hạn và dương, nhận được {tau}")
            bin_x = _ky_vong_bin(xl, tau)
            bin_y = _ky_vong_bin(yl, tau)
        x_img = np.clip(bin_x / self.split_ratio, 0.0, W - 1)
        y_img = np.clip(bin_y / self.split_ratio, 0.0, H - 1)
        max_x, max_y = _softmax(xl).max(axis=-1), _softmax(yl).max(axis=-1)
        if chuan_hoa_conf:
            dinh_x, dinh_y = self.dinh_ly_tuong()
            conf = np.clip((max_x / dinh_x + max_y / dinh_y) / 2.0, 0.0, 1.0)
        else:
            conf = (max_x + max_y) / 2.0
        ket_qua = np.stack([x_img, y_img, conf], axis=-1).astype(np.float32)
        return ket_qua[0] if mot_khung else ket_qua


class RegressionCodec:
    """Mã hoá đích hồi quy: toạ độ chuẩn hoá [0, 1] (chia W-1, H-1).

    ``decode`` nhân ngược về pixel ảnh và truyền conf vào đầu ra.
    """

    def __init__(self, input_size: tuple[int, int] = (256, 192)) -> None:
        self.input_size = (int(input_size[0]), int(input_size[1]))  # (H, W)

    def encode(self, kps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """kps (17, 3) → (norm (17, 2) float32 ∈ [0, 1], weight (17,)).

        Khớp weight 0 (vis=0 / ngoài khung / NaN / inf) được gán toạ độ 0 —
        không bao giờ để NaN/inf lọt vào đích (0 × NaN = NaN sẽ làm loss NaN).
        """
        kps = np.asarray(kps, dtype=np.float64)
        if kps.shape != (17, 3):
            raise ValueError(f"kps phải có hình (17, 3), nhận được {kps.shape}")
        H, W = self.input_size
        weight = _weight_khops(kps, W, H)
        x_norm = kps[:, 0] / (W - 1)
        y_norm = kps[:, 1] / (H - 1)
        norm = np.stack([x_norm, y_norm], axis=-1).astype(np.float32)
        norm[weight == 0.0] = 0.0
        return norm, weight

    def decode(self, norm, conf) -> np.ndarray:
        """norm (B, 17, 2) ∈ [0, 1] + conf (B, 17) → (B, 17, 3) pixel ảnh.

        Nhận thêm hình (17, 2) + (17,) (không batch) → trả về (17, 3).
        Nhận numpy hoặc torch. conf được truyền thẳng vào cột cuối.
        """
        nv = _to_numpy(norm)
        cf = np.asarray(_to_numpy(conf), dtype=np.float64)
        H, W = self.input_size
        if nv.ndim == 2:  # một khung không batch: (17, 2)
            nv = nv[None]
            cf = cf[None]
            mot_khung = True
        else:
            mot_khung = False
        if nv.ndim != 3 or nv.shape[1] != 17 or nv.shape[2] != 2:
            raise ValueError(
                f"norm phải có hình (B, 17, 2), nhận được {np.asarray(norm).shape}"
            )
        if cf.shape != nv.shape[:2]:
            raise ValueError(
                f"conf phải có hình {nv.shape[:2]}, nhận được {np.asarray(conf).shape}"
            )
        x_img = nv[..., 0].astype(np.float64) * (W - 1)
        y_img = nv[..., 1].astype(np.float64) * (H - 1)
        ket_qua = np.stack([x_img, y_img, cf], axis=-1).astype(np.float32)
        return ket_qua[0] if mot_khung else ket_qua


def build_codec(name: str, **kw):
    """Tạo codec theo tên: 'heatmap' | 'simcc' | 'regression' (không phân biệt hoa/thường)."""
    ten = str(name).strip().lower()
    if ten == "heatmap":
        return HeatmapCodec(**kw)
    if ten == "simcc":
        return SimCCCodec(**kw)
    if ten == "regression":
        return RegressionCodec(**kw)
    raise ValueError(
        f"Tên codec không hợp lệ: {name!r} (chọn trong 'heatmap', 'simcc', 'regression')"
    )
