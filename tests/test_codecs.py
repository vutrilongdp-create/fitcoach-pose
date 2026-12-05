"""Kiểm tra bộ codec heatmap / SimCC / hồi quy (P02).

Vòng encode→decode trên điểm ngẫu nhiên (seed cố định): SimCC < 0,5 px,
heatmap < 1,0 px, hồi quy < 1e-4 px — đúng tiêu chí nghiệm thu phiếu.
"""

import numpy as np
import pytest

from fitcoach.pose.codecs import (
    HeatmapCodec,
    RegressionCodec,
    SimCCCodec,
    build_codec,
)

H, W = 256, 192  # input_size (H, W) mặc định
h, w = 64, 48  # heatmap_size mặc định


def khop_ngau_nhien(seed: int, vis: float = 1.0) -> np.ndarray:
    """17 khớp ngẫu nhiên trong khung, conf = vis."""
    rng = np.random.default_rng(seed)
    kps = np.zeros((17, 3), dtype=np.float64)
    kps[:, 0] = rng.uniform(0, W - 1, 17)
    kps[:, 1] = rng.uniform(0, H - 1, 17)
    kps[:, 2] = vis
    return kps


# ---------------------------------------------------------------------------
# HeatmapCodec
# ---------------------------------------------------------------------------


def test_heatmap_encode_hinh_dang_dtype_va_dinh_dung_cho():
    codec = HeatmapCodec()
    kps = khop_ngau_nhien(seed=0)
    hm, wt = codec.encode(kps)
    assert hm.shape == (17, h, w) and hm.dtype == np.float32
    assert wt.shape == (17,)
    assert np.array_equal(wt, np.ones(17))
    for i in range(17):
        sx = kps[i, 0] * w / W
        sy = kps[i, 1] * h / H
        py, px = np.unravel_index(hm[i].argmax(), hm[i].shape)
        # đỉnh gauss = bin gần tâm nhất trong các bin hiện có (floor hoặc
        # floor+1, chặn vào mép — tâm gần mép có thể lệch > 0.5 bin)
        cu_x = [min(max(int(np.floor(sx)), 0), w - 1), min(max(int(np.floor(sx)) + 1, 0), w - 1)]
        cu_y = [min(max(int(np.floor(sy)), 0), h - 1), min(max(int(np.floor(sy)) + 1, 0), h - 1)]
        assert px in cu_x
        assert py in cu_y
        assert hm[i].max() <= 1.0 + 1e-6


def test_heatmap_weight_vis_0_ngoai_khung_nan():
    codec = HeatmapCodec()
    kps = khop_ngau_nhien(seed=1)
    kps[0, 2] = 0.0  # vis = 0
    kps[1] = (-5.0, 10.0, 1.0)  # x < 0 → ngoài khung
    kps[2] = (10.0, 300.0, 1.0)  # y > H-1 → ngoài khung
    kps[3] = (np.nan, 10.0, 1.0)  # toạ độ NaN
    hm, wt = codec.encode(kps)
    assert wt[0] == 0.0 and wt[1] == 0.0 and wt[2] == 0.0 and wt[3] == 0.0
    assert wt[4] == 1.0
    for i in (0, 1, 2, 3):
        assert np.all(hm[i] == 0.0)


def test_heatmap_vong_encode_decode_duoi_1px_toan_khung_khong_batch():
    codec = HeatmapCodec()
    rng = np.random.default_rng(2)
    kps = np.zeros((17, 3))
    kps[:, 0] = rng.uniform(0, W - 1, 17)  # TOÀN khung, kể cả sát mép
    kps[:, 1] = rng.uniform(0, H - 1, 17)
    kps[:, 2] = 1.0
    hm, _ = codec.encode(kps)
    out = codec.decode(hm)  # (17, h, w) → (17, 3)
    assert out.shape == (17, 3)
    loi = np.abs(out[:, :2] - kps[:, :2]).max()
    assert loi < 1.0
    assert out[:, 2].max() <= 1.0 + 1e-6


def test_heatmap_diem_mep_co_dinh_duoi_1px():
    codec = HeatmapCodec()
    # Điểm mép cố định theo phản hồi checker: x ∈ {0, 0.5, 1.5, 2, 189, 190, 191},
    # y ∈ {0, 253, 255}; các khớp còn lại giữa khung.
    gia_tri_x = [0.0, 0.5, 1.5, 2.0, 189.0, 190.0, 191.0]
    gia_tri_y = [0.0, 253.0, 255.0]
    kps = np.zeros((17, 3))
    kps[:, 0] = W / 2
    kps[:, 1] = H / 2
    kps[: 7, 0] = gia_tri_x
    kps[7:10, 1] = gia_tri_y
    kps[:, 2] = 1.0
    hm, _ = codec.encode(kps)
    out = codec.decode(hm)
    loi = np.abs(out[:, :2] - kps[:, :2])
    assert (loi < 1.0).all()
    # kiểm tra riêng từng giá trị mép để lỗi hiện rõ khi fail
    for i, x in enumerate(gia_tri_x):
        assert abs(out[i, 0] - x) < 1.0, f"x={x} → decode {out[i, 0]}"
    for k, y in enumerate(gia_tri_y):
        assert abs(out[7 + k, 1] - y) < 1.0, f"y={y} → decode {out[7 + k, 1]}"


def test_heatmap_decode_batch_va_nhan_torch_toan_khung():
    import torch

    codec = HeatmapCodec()
    rng = np.random.default_rng(3)
    B = 4
    kps = np.zeros((B, 17, 3))
    kps[:, :, 0] = rng.uniform(0, W - 1, (B, 17))  # TOÀN khung
    kps[:, :, 1] = rng.uniform(0, H - 1, (B, 17))
    kps[:, :, 2] = 1.0
    hm = np.stack([codec.encode(kps[b])[0] for b in range(B)])
    assert hm.shape == (B, 17, h, w)
    out_np = codec.decode(hm)
    out_t = codec.decode(torch.from_numpy(hm))
    assert out_np.shape == (B, 17, 3)
    assert np.allclose(out_np, out_t, atol=1e-6)
    loi = np.abs(out_np[:, :, :2] - kps[:, :, :2]).max()
    assert loi < 1.0


def test_heatmap_decode_sai_hinh_bao_loi():
    codec = HeatmapCodec()
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 17, 8, 6)))  # sai kích thước heatmap
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 18, h, w)))  # sai số khớp


# ---------------------------------------------------------------------------
# SimCCCodec
# ---------------------------------------------------------------------------


def test_simcc_encode_hinh_dang_va_chuan_hoa_tong_1():
    codec = SimCCCodec()
    kps = khop_ngau_nhien(seed=4)
    xt, yt, wt = codec.encode(kps)
    assert xt.shape == (17, 384)  # W·k = 192·2
    assert yt.shape == (17, 512)  # H·k = 256·2
    assert wt.shape == (17,)
    assert xt.dtype == np.float32 and yt.dtype == np.float32
    assert np.allclose(xt.sum(axis=-1), 1.0, atol=1e-6)
    assert np.allclose(yt.sum(axis=-1), 1.0, atol=1e-6)
    for i in range(17):
        # đỉnh nhãn = bin gần toạ độ·k nhất trong các bin hiện có (floor hoặc
        # floor+1, chặn vào mép)
        cx = kps[i, 0] * 2.0
        cy = kps[i, 1] * 2.0
        cu_x = [min(max(int(np.floor(cx)), 0), 383), min(max(int(np.floor(cx)) + 1, 0), 383)]
        cu_y = [min(max(int(np.floor(cy)), 0), 511), min(max(int(np.floor(cy)) + 1, 0), 511)]
        assert xt[i].argmax() in cu_x
        assert yt[i].argmax() in cu_y


def test_simcc_weight_vis_0_ngoai_khung():
    codec = SimCCCodec()
    kps = khop_ngau_nhien(seed=7)
    kps[5, 2] = 0.0  # vis = 0
    kps[6] = (250.0, 10.0, 1.0)  # x > W-1 → ngoài khung
    xt, yt, wt = codec.encode(kps)
    assert wt[5] == 0.0 and wt[6] == 0.0
    assert np.all(xt[5] == 0.0) and np.all(yt[5] == 0.0)
    assert wt[7] == 1.0


def test_simcc_vong_encode_decode_duoi_0_5px_batch():
    codec = SimCCCodec()
    rng = np.random.default_rng(5)
    B = 4
    kps = np.zeros((B, 17, 3))
    kps[:, :, 0] = rng.uniform(0, W - 1, (B, 17))
    kps[:, :, 1] = rng.uniform(0, H - 1, (B, 17))
    kps[:, :, 2] = 1.0
    xt = np.stack([codec.encode(kps[b])[0] for b in range(B)])
    yt = np.stack([codec.encode(kps[b])[1] for b in range(B)])
    out = codec.decode(xt, yt)
    assert out.shape == (B, 17, 3)
    loi = np.abs(out[:, :, :2] - kps[:, :, :2]).max()
    assert loi < 0.5
    assert out[:, :, 2].max() <= 1.0 + 1e-6  # conf = trung bình max-softmax ≤ 1


def test_simcc_decode_nhan_torch_khong_batch():
    import torch

    codec = SimCCCodec()
    kps = khop_ngau_nhien(seed=6)
    xt, yt, _ = codec.encode(kps)
    out_np = codec.decode(xt, yt)
    out_t = codec.decode(torch.from_numpy(xt), torch.from_numpy(yt))
    assert out_np.shape == (17, 3)
    assert np.allclose(out_np, out_t, atol=1e-6)


def test_simcc_decode_sai_hinh_bao_loi():
    codec = SimCCCodec()
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 17, 100)), np.zeros((2, 17, 512)))
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 17, 384)), np.zeros((2, 17, 100)))


# ---------------------------------------------------------------------------
# RegressionCodec
# ---------------------------------------------------------------------------


def test_regression_vong_encode_decode_trong_1e_4():
    codec = RegressionCodec()
    rng = np.random.default_rng(8)
    B = 4
    kps = np.zeros((B, 17, 3))
    kps[:, :, 0] = rng.uniform(0, W - 1, (B, 17))
    kps[:, :, 1] = rng.uniform(0, H - 1, (B, 17))
    kps[:, :, 2] = 0.7
    norm = np.stack([codec.encode(kps[b])[0] for b in range(B)])
    wt = np.stack([codec.encode(kps[b])[1] for b in range(B)])
    assert norm.shape == (B, 17, 2) and wt.shape == (B, 17)
    assert norm.dtype == np.float32
    assert norm.min() >= 0.0 and norm.max() <= 1.0
    assert np.all(wt == 1.0)
    out = codec.decode(norm, np.full((B, 17), 0.7))
    assert out.shape == (B, 17, 3)
    loi = np.abs(out[:, :, :2] - kps[:, :, :2]).max()
    assert loi < 1e-4
    assert np.allclose(out[:, :, 2], 0.7)  # conf truyền thẳng


def test_regression_khong_batch_va_weight_vis_0():
    codec = RegressionCodec()
    kps = khop_ngau_nhien(seed=9)
    kps[3, 2] = 0.0  # vis = 0
    kps[4] = (200.0, 10.0, 1.0)  # x > W-1 → ngoài khung
    norm, wt = codec.encode(kps)
    assert wt[3] == 0.0 and wt[4] == 0.0 and wt[5] == 1.0
    conf = kps[:, 2].copy()
    out = codec.decode(norm, conf)  # (17, 2) + (17,) → (17, 3)
    assert out.shape == (17, 3)
    # Khớp weight 1 (từ chỉ số 5): roundtrip chính xác < 1e-4 px
    assert np.abs(out[5:, :2] - kps[5:, :2]).max() < 1e-4
    # Khớp weight 0 (chỉ số 3, 4): toạ độ đã được zero khi encode
    assert np.all(norm[3] == 0.0) and np.all(norm[4] == 0.0)


def test_regression_decode_sai_hinh_bao_loi():
    codec = RegressionCodec()
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 17, 3)), np.zeros((2, 17)))
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, 17, 2)), np.zeros((3, 17)))


def test_regression_nan_inf_vis0_khong_lo_vao_dich_va_loss_huu_han():
    import torch

    codec = RegressionCodec()
    kps = khop_ngau_nhien(seed=10)
    kps[0] = (np.nan, 10.0, 1.0)  # khớp NaN (ví dụ khớp thiếu từ ánh xạ)
    kps[1] = (np.inf, 10.0, 1.0)  # khớp inf
    kps[2] = (10.0, 10.0, 0.0)  # khớp vis = 0
    norm, wt = codec.encode(kps)
    assert wt[0] == 0.0 and wt[1] == 0.0 and wt[2] == 0.0
    # Toạ độ tại các khớp weight 0 phải là 0, toàn mảng hữu hạn
    assert np.all(norm[0] == 0.0) and np.all(norm[1] == 0.0) and np.all(norm[2] == 0.0)
    assert np.isfinite(norm).all()
    # Loss L1 torch có nhân weight phải hữu hạn (0 × NaN = NaN trước đây)
    torch.manual_seed(0)
    pred = torch.from_numpy(norm)
    gia = torch.rand(17, 2)  # đích giả khác pred để sai số khác 0
    mat_na = torch.from_numpy(wt).unsqueeze(-1)
    loss = ((gia - pred).abs() * mat_na).mean()
    assert torch.isfinite(loss)


def test_heatmap_simcc_nan_inf_toan_0_va_huu_han():
    codec_hm = HeatmapCodec()
    codec_sc = SimCCCodec()
    kps = khop_ngau_nhien(seed=11)
    kps[0] = (np.nan, 10.0, 1.0)
    kps[1] = (np.inf, 10.0, 1.0)
    kps[2] = (10.0, np.inf, 1.0)
    kps[3] = (5.0, 5.0, 0.0)
    hm, wt_hm = codec_hm.encode(kps)
    xt, yt, wt_sc = codec_sc.encode(kps)
    assert wt_hm[0] == 0.0 and wt_hm[1] == 0.0 and wt_hm[2] == 0.0 and wt_hm[3] == 0.0
    assert wt_sc[0] == 0.0 and wt_sc[1] == 0.0 and wt_sc[2] == 0.0 and wt_sc[3] == 0.0
    for i in (0, 1, 2, 3):
        assert np.all(hm[i] == 0.0)
        assert np.all(xt[i] == 0.0) and np.all(yt[i] == 0.0)
    assert np.isfinite(hm).all() and np.isfinite(xt).all() and np.isfinite(yt).all()
    # decode kênh toàn 0 → toạ độ 0, conf 0, không NaN
    out_hm = codec_hm.decode(hm)
    assert np.isfinite(out_hm).all()
    assert np.all(out_hm[0, 2] == 0.0) and np.all(out_hm[1, 2] == 0.0)
    out_sc = codec_sc.decode(xt, yt)
    assert np.isfinite(out_sc).all()


# ---------------------------------------------------------------------------
# build_codec
# ---------------------------------------------------------------------------


def test_build_codec_dung_lop_va_truyen_kw():
    assert isinstance(build_codec("heatmap"), HeatmapCodec)
    assert isinstance(build_codec("SIMCC"), SimCCCodec)  # không phân biệt hoa/thường
    assert isinstance(build_codec(" Regression "), RegressionCodec)
    c = build_codec("heatmap", sigma=3.5, input_size=(128, 96), heatmap_size=(32, 24))
    assert c.sigma == 3.5 and c.input_size == (128, 96) and c.heatmap_size == (32, 24)


def test_build_codec_ten_sai_bao_loi():
    with pytest.raises(ValueError):
        build_codec("khong_biet")
