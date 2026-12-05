"""Kho model chuỗi cho nhận dạng bài tập / đếm rep (đề xuất 03 §3).

Đầu vào chung: ``(B, T, F)`` — F = số đặc trưng của ``fitcoach.seq.features``
→ logits ``(B, n_lop)``. Ngoại lệ: ``STGCNClassifier`` nhận ``(B, T, 17, C)``
khớp COCO-17; kèm ``coords_to_stgcn`` chuyển từ toạ độ.

Mỗi model < 1 triệu tham số với cấu hình mặc định (test kiểm chứng và in số).
Cấu hình mặc định bám khuyến nghị đề xuất 03: TCN khối giãn 1-2-4-8 residual;
Transformer 2–4 lớp, d_model 64–128, mã vị trí sin, gộp trung bình có mask;
ST-GCN đồ thị từ ``SKELETON`` chuẩn hoá đối xứng.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fitcoach.pose.keypoints import SKELETON
from fitcoach.seq.features import normalize_skeleton

__all__ = [
    "GRUClassifier",
    "LSTMClassifier",
    "TCNClassifier",
    "TransformerClassifier",
    "STGCNClassifier",
    "build_seq_model",
    "coords_to_stgcn",
]

_TEN_MODEL: tuple[str, ...] = ("gru", "lstm", "tcn", "transformer", "stgcn")


# ------------------------------------------------------------ RNN ----


class _RNNClassifier(nn.Module):
    """Gốc chung GRU/LSTM: lấy trạng thái ẩn cuối → lớp tuyến tính.

    Hạn chế (checker lần giao 1 — điểm [nhẹ]): KHÔNG hỗ trợ mask/padding —
    chuỗi đệm khung 0 làm lệch logits; chỉ dùng cho cửa sổ độ dài cố định
    (A01 `sliding_windows`). Chỉ ``TransformerClassifier`` nhận mask.
    """

    def __init__(
        self,
        loai: str,
        in_dim: int,
        n_classes: int = 4,
        hidden: int = 64,
        n_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        lop_rnn = nn.GRU if loai == "gru" else nn.LSTM
        # dropout chỉ có tác dụng khi n_layers > 1 — truyền 0 khi 1 lớp để không warning
        self.rnn = lop_rnn(
            in_dim,
            hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dau = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → trạng thái ẩn cuối cùng (n_layers, B, hidden)
        # GRU trả (out, h_n); LSTM trả (out, (h_n, c_n)) — lấy h_n
        ket_qua = self.rnn(x)
        h_n = ket_qua[1][0] if isinstance(ket_qua[1], tuple) else ket_qua[1]
        return self.dau(h_n[-1])


class GRUClassifier(_RNNClassifier):
    """GRU: (B, T, F) → logits (B, n_lop); mặc định hidden 64, 1 lớp (~21k tham số)."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int = 4,
        hidden: int = 64,
        n_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__("gru", in_dim, n_classes, hidden, n_layers, dropout)


class LSTMClassifier(_RNNClassifier):
    """LSTM: (B, T, F) → logits (B, n_lop); mặc định hidden 64, 1 lớp (~28k tham số)."""

    def __init__(
        self,
        in_dim: int,
        n_classes: int = 4,
        hidden: int = 64,
        n_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__("lstm", in_dim, n_classes, hidden, n_layers, dropout)


# ------------------------------------------------------------ TCN ----


class _KhoiTCN(nn.Module):
    """Khối TCN: Conv1d giãn cách + GroupNorm + GELU, cộng residual.

    Residual qua conv 1×1 khi số kênh thay đổi, ``Identity`` khi giữ nguyên.
    Padding đối xứng ``dilation × (kernel − 1) / 2`` → giữ nguyên độ dài T
    (không phải TCN "causal" — lựa chọn đơn giản, ghi rõ trong báo cáo).
    """

    def __init__(self, c_in: int, c_out: int, dilation: int, kernel: int = 3):
        super().__init__()
        if (kernel - 1) % 2 != 0:
            raise ValueError(f"kernel phải lẻ để giữ nguyên độ dài, nhận {kernel}")
        padding = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation, padding=padding)
        self.norm = nn.GroupNorm(1, c_out)  # LayerNorm trên toàn bộ kênh
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.conv(x))) + self.res(x)


class TCNClassifier(nn.Module):
    """TCN: các khối giãn cách (mặc định 1-2-4-8) + residual, gộp trung bình theo T.

    Đầu vào (B, T, F) → logits (B, n_lop); mặc định 32 kênh, ~15k tham số.
    Hạn chế: KHÔNG hỗ trợ mask/padding (đệm khung 0 làm lệch logits) — chỉ
    dùng cho cửa sổ độ dài cố định; chỉ ``TransformerClassifier`` nhận mask.
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int = 4,
        channels: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        kernel: int = 3,
    ):
        super().__init__()
        khoi: list[nn.Module] = []
        c_in = in_dim
        for d in dilations:
            khoi.append(_KhoiTCN(c_in, channels, d, kernel))
            c_in = channels
        self.tcn = nn.Sequential(*khoi)
        self.dau = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tcn(x.transpose(1, 2))  # (B, channels, T)
        return self.dau(y.mean(dim=2))


# ------------------------------------------------------ Transformer ----


def _ma_hoa_vi_tri(T: int, d_model: int, thiet_bi=None) -> torch.Tensor:
    """Mã vị trí sin/cos chuẩn (Vaswani et al. 2017) — hình (T, d_model)."""
    if d_model % 2 != 0:
        raise ValueError(f"d_model phải chẵn cho mã vị trí sin/cos, nhận {d_model}")
    vi_tri = torch.arange(T, dtype=torch.float32, device=thiet_bi).unsqueeze(1)
    chi_so = torch.arange(0, d_model, 2, dtype=torch.float32, device=thiet_bi)
    he_so = torch.exp(-math.log(10000.0) * chi_so / d_model)
    pe = torch.zeros(T, d_model, device=thiet_bi)
    pe[:, 0::2] = torch.sin(vi_tri * he_so)
    pe[:, 1::2] = torch.cos(vi_tri * he_so)
    return pe


class TransformerClassifier(nn.Module):
    """Transformer encoder nhỏ: dự chiếu tuyến tính + PE sin + encoder + gộp có mask.

    - Mặc định 2 lớp, d_model 64, ff 128 (trong khuyến nghị 2–4 lớp, d 64–128
      của đề xuất 03); ``n_layers``/``d_model`` có thể truyền lại.
    - ``forward(x, mask=None)``: ``mask`` hình (B, T) bool, True = khung hợp lệ.
      Không mask → gộp trung bình thường. Gộp có mask dùng trung bình các khung
      hợp lệ (khung đệm bị loại bằng ``masked_fill`` trước khi cộng — tránh
      0 × NaN). Yêu cầu mỗi chuỗi có ít nhất 1 khung hợp lệ.
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int = 4,
        d_model: int = 64,
        nhead: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) phải chia hết cho nhead ({nhead})")
        self.d_model = d_model
        self.vao = nn.Linear(in_dim, d_model)
        lop = nn.TransformerEncoderLayer(
            d_model, nhead, ff_dim, dropout, batch_first=True
        )
        # enable_nested_tensor=False để không dùng đường prototype gây warning
        self.encoder = nn.TransformerEncoder(lop, n_layers, enable_nested_tensor=False)
        self.dau = nn.Linear(d_model, n_classes)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = x.shape[1]
        y = self.vao(x) + _ma_hoa_vi_tri(T, self.d_model, x.device)
        key_padding = ~mask if mask is not None else None
        y = self.encoder(y, src_key_padding_mask=key_padding)
        if mask is None:
            return self.dau(y.mean(dim=1))
        m = mask.unsqueeze(-1).to(y.dtype)
        return self.dau((y.masked_fill(~mask.unsqueeze(-1), 0.0)).sum(dim=1) / m.sum(dim=1).clamp(min=1.0))


# ------------------------------------------------------------ ST-GCN ----


def _ma_tran_ke_chuan_hoa(n_joints: int = 17, edges=SKELETON) -> torch.Tensor:
    """Ma trận kề đối xứng (cạnh SKELETON + khuyết tự) chuẩn hoá D^{-1/2} A D^{-1/2}.

    Nguồn cạnh: ``fitcoach.pose.keypoints.SKELETON`` (bộ 19 cạnh COCO-17).
    """
    A = torch.eye(n_joints)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0
    bac = A.sum(dim=1)
    D_nua = torch.diag(bac.pow(-0.5))
    return D_nua @ A @ D_nua


class _KhoiSTGCN(nn.Module):
    """Khối ST-GCN chuẩn (Yan et al., AAAI 2018): không gian + thời gian.

    GCN không gian ``Â (X W)`` → BatchNorm2d → ReLU → Conv2d **thời gian**
    kernel ``(9, 1)`` padding ``(4, 0)`` (chỉ trên trục T, giữ nguyên T) →
    BatchNorm2d → cộng residual (conv 1×1 khi đổi kênh) → ReLU.

    Đầu vào/đầu ra ``(B, C, T, V)`` — V = số khớp, T = số khung. Bắt buộc có
    conv thời gian: bản chỉ có GCN không gian + mean(T) là BẤT BIẾN với hoán
    vị khung (bị checker bắt lần giao 1, |Δlogits| = 2.98e-08).
    """

    def __init__(self, c_in: int, c_out: int, A_hat: torch.Tensor, kernel_t: int = 9):
        super().__init__()
        if kernel_t % 2 != 1:
            raise ValueError(f"kernel_t phải lẻ để giữ nguyên độ dài T, nhận {kernel_t}")
        self.register_buffer("A_hat", A_hat)
        self.gcn = nn.Linear(c_in, c_out)  # không gian: biến đổi tuyến tính từng khớp
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv_t = nn.Conv2d(
            c_out, c_out, (kernel_t, 1), padding=(kernel_t // 2, 0)
        )
        self.bn2 = nn.BatchNorm2d(c_out)
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, V); Linear áp trên chiều CUỐI nên permute về (B, T, V, C)
        x_ph = x.permute(0, 2, 3, 1)
        y = torch.einsum("ij,btjc->btic", self.A_hat, self.gcn(x_ph))
        y = y.permute(0, 3, 1, 2)  # (B, T, V, c_out) → (B, c_out, T, V)
        y = torch.relu(self.bn1(y))
        y = self.bn2(self.conv_t(y))
        return torch.relu(y + self.res(x))


class STGCNClassifier(nn.Module):
    """ST-GCN không gian–thời gian: 3 khối chuẩn kênh 32-64-64, stride 1,
    gộp trung bình (T, khớp) → Linear.

    Đầu vào ``(B, T, 17, C)`` (C mặc định 3 = x, y, conf đã chuẩn hoá qua
    ``coords_to_stgcn``) → logits ``(B, n_lop)``. Ma trận kề từ
    ``fitcoach.pose.keypoints.SKELETON``, chuẩn hoá đối xứng
    D^{-1/2} A D^{-1/2} (Kipf & Welling 2017). Nhạy với thứ tự thời gian qua
    conv thời gian kernel (9, 1) trong từng khối — test xáo khung kiểm chứng
    cho cả 5 model (đề xuất 03 §3: ST-GCN đúng cấu trúc xương).
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_classes: int = 4,
        n_joints: int = 17,
        hidden: tuple[int, ...] = (32, 64, 64),
        kernel_t: int = 9,
    ):
        super().__init__()
        A_hat = _ma_tran_ke_chuan_hoa(n_joints)
        cac_khoi: list[nn.Module] = []
        c_in = in_channels
        for c_out in hidden:
            cac_khoi.append(_KhoiSTGCN(c_in, c_out, A_hat, kernel_t))
            c_in = c_out
        self.khoi = nn.ModuleList(cac_khoi)
        self.dau = nn.Linear(hidden[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 3, 1, 2)  # (B, T, V, C) → (B, C, T, V)
        for khoi in self.khoi:
            y = khoi(y)
        y = y.mean(dim=(2, 3))  # gộp (T, khớp) → (B, C)
        return self.dau(y)


def coords_to_stgcn(kps: np.ndarray) -> torch.Tensor:
    """Chuyển chuỗi toạ độ ``(B, T, 17, 3)`` → đầu vào ST-GCN ``(B, T, 17, 3)`` float32.

    Chuẩn hoá TỪNG clip trong batch bằng ``normalize_skeleton`` (tâm giữa hông,
    chia trung vị chiều dài thân) — model làm việc trên toạ độ chuẩn hoá;
    cột độ tin cậy giữ nguyên.
    """
    kps = np.asarray(kps)
    if kps.ndim != 4 or kps.shape[2:] != (17, 3):
        raise ValueError(f"kps phải hình (B, T, 17, 3), nhận được {kps.shape}")
    cac_clip = [normalize_skeleton(kps[b]) for b in range(kps.shape[0])]
    return torch.from_numpy(np.stack(cac_clip).astype(np.float32))


# ------------------------------------------------------------- dựng ----


def build_seq_model(name: str, in_dim: int, n_classes: int = 4, **kw) -> nn.Module:
    """Dựng model chuỗi theo tên: ``gru | lstm | tcn | transformer | stgcn``.

    - RNN/TCN/Transformer nhận ``in_dim`` (số đặc trưng của A01).
    - ``stgcn`` bỏ qua ``in_dim`` — kích thước đầu vào là ``(in_channels, 17)``
      (mặc định in_channels=3, x/y/conf đã chuẩn hoá qua ``coords_to_stgcn``).
    - ``**kw`` truyền thẳng vào lớp model tương ứng. Tên phân biệt không chữ
      hoa/thường; tên lạ → ``ValueError`` kèm danh sách hợp lệ.
    """
    ten = str(name).strip().lower()
    if ten not in _TEN_MODEL:
        raise ValueError(f"name phải thuộc {list(_TEN_MODEL)}, nhận {name!r}")
    if ten == "gru":
        return GRUClassifier(in_dim, n_classes=n_classes, **kw)
    if ten == "lstm":
        return LSTMClassifier(in_dim, n_classes=n_classes, **kw)
    if ten == "tcn":
        return TCNClassifier(in_dim, n_classes=n_classes, **kw)
    if ten == "transformer":
        return TransformerClassifier(in_dim, n_classes=n_classes, **kw)
    kw.setdefault("in_channels", 3)
    return STGCNClassifier(n_classes=n_classes, **kw)
