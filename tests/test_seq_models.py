"""Test kho model chuỗi + baselines (A03).

Model: forward đúng shape, backward chảy gradient, số tham số < 1 triệu với
cấu hình mặc định, chạy với nhiều độ dài chuỗi (1/5/77) — số tham số in ra
stdout để tái tạo bằng chứng báo cáo bằng ``pytest -rP``.

Baseline: dữ liệu giả 2 lớp tách được (đối xứng qua 0, nhiễu 0.3) — accuracy
trên tập kiểm > 0.9 cho Centroid/KNN/RF; Majority = lớp nhiều nhất trong fit.

Seed cố định (AGENTS): torch.manual_seed(0), numpy default_rng(0),
RandomForest random_state=0.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fitcoach.seq.baselines import (
    CentroidBaseline,
    KNNBaseline,
    MajorityBaseline,
    RFBaseline,
    window_stats,
)
from fitcoach.seq.models import build_seq_model, coords_to_stgcn

IN_DIM = 43  # đúng số cột "coords+angles" của A01


# -------------------------------------------------------------- model ----


@pytest.mark.parametrize("name", ["gru", "lstm", "tcn", "transformer"])
def test_model_forward_backward_1tr_tham_so(name: str):
    """Forward (B,T,F)→(B,n_lop), backward chảy gradient, < 1 triệu tham số."""
    torch.manual_seed(0)
    m = build_seq_model(name, IN_DIM, n_classes=4)
    x = torch.randn(2, 30, IN_DIM)
    y = m(x)
    assert y.shape == (2, 4)
    y.pow(2).mean().backward()
    co_grad = [p.grad for p in m.parameters() if p.grad is not None]
    assert co_grad, "không có tham số nào nhận gradient"
    assert all(torch.isfinite(g).all() for g in co_grad), "gradient có NaN/inf"
    n_params = sum(p.numel() for p in m.parameters())
    print(f"[params] {name}: {n_params} tham số")
    assert n_params < 1_000_000


@pytest.mark.parametrize("name", ["gru", "lstm", "tcn", "transformer"])
def test_model_do_dai_chuoi_khac_nhau(name: str):
    """Độ dài chuỗi khác nhau (1/5/77) — không lỗi, đúng shape."""
    torch.manual_seed(0)
    m = build_seq_model(name, IN_DIM, n_classes=4)
    m.eval()
    with torch.no_grad():
        for T in (1, 5, 77):
            y = m(torch.randn(3, T, IN_DIM))
            assert y.shape == (3, 4)
            assert torch.isfinite(y).all()


def test_stgcn_forward_backward_1tr_tham_so():
    """ST-GCN nhận (B,T,17,C); backward; số tham số in ra; nhiều độ dài chuỗi."""
    torch.manual_seed(0)
    m = build_seq_model("stgcn", in_dim=0, n_classes=4)  # in_dim bị bỏ qua
    x = torch.randn(2, 30, 17, 3)
    y = m(x)
    assert y.shape == (2, 4)
    y.pow(2).mean().backward()
    co_grad = [p.grad for p in m.parameters() if p.grad is not None]
    assert co_grad
    assert all(torch.isfinite(g).all() for g in co_grad)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"[params] stgcn: {n_params} tham số")
    assert n_params < 1_000_000
    with torch.no_grad():
        for T in (1, 5, 77):
            y = m(torch.randn(3, T, 17, 3))
            assert y.shape == (3, 4)


@pytest.mark.parametrize("name", ["gru", "lstm", "tcn", "transformer", "stgcn"])
def test_model_nhay_thoi_gian(name: str):
    """Xáo thứ tự khung phải làm ĐỔI logits (max |Δ| > 1e-4) cho CẢ 5 model.

    Bắt lỗi "model chuỗi bỏ qua thời gian" — checker lần giao 1 đo được ST-GCN
    bản cũ bất biến hoán vị khung (|Δlogits| 2.98e-08) vì chỉ có GCN không gian
    + mean(T). Eval mode + seed cố định; in số qua -rP làm bằng chứng báo cáo.
    """
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(123)
    if name == "stgcn":
        m = build_seq_model("stgcn", in_dim=0, n_classes=4)
        x = torch.randn(1, 30, 17, 3, generator=g)
    else:
        m = build_seq_model(name, IN_DIM, n_classes=4)
        x = torch.randn(1, 30, IN_DIM, generator=g)
    m.eval()
    hoan_vi = torch.randperm(30, generator=g)
    with torch.no_grad():
        y1 = m(x)
        y2 = m(x[:, hoan_vi])
    sai_so = float((y1 - y2).abs().max())
    print(f"[perm] {name}: max|Δlogits|={sai_so:.3e}")
    assert sai_so > 1e-4, (name, sai_so)


def test_stgcn_ma_tran_ke_chuan_hoa():
    """Ma trận kề khớp đúng công thức chuẩn hoá đối xứng D^{-1/2}(A+I)D^{-1/2}.

    Lưu ý: chuẩn hoá đối xứng KHÔNG có tổng hàng = 1 (đó là chuẩn hoá theo
    hàng D^{-1}A) — so với ma trận mong đợi dựng tay từ SKELETON.
    """
    from fitcoach.pose.keypoints import SKELETON

    m = build_seq_model("stgcn", in_dim=0)
    A = m.khoi[0].A_hat.numpy()
    assert np.allclose(A, A.T)  # đối xứng
    # dựng tay: A0 = đối xứng + khuyết tự; A_hat = D^{-1/2} A0 D^{-1/2}
    A0 = np.eye(17)
    for i, j in SKELETON:
        A0[i, j] = 1.0
        A0[j, i] = 1.0
    d = A0.sum(axis=1)
    A_mong = np.diag(d**-0.5) @ A0 @ np.diag(d**-0.5)
    assert np.allclose(A, A_mong, atol=1e-6)
    # cụ thể: vai trái – hông trái là cạnh, nose – cổ chân không phải cạnh
    assert A[5, 11] == pytest.approx(1.0 / np.sqrt(d[5] * d[11]))
    assert A[0, 16] == pytest.approx(0.0)


def test_coords_to_stgcn_chuan_hoa_tung_clip():
    """Converter: (B,T,17,3) → (B,T,17,3) float32, tâm giữa hông mỗi clip ≈ 0."""
    rng = np.random.default_rng(1)
    kps = rng.normal(loc=200.0, scale=30.0, size=(3, 25, 17, 3))
    kps[:, :, :, 2] = 0.9  # conf
    st = coords_to_stgcn(kps)
    assert st.shape == (3, 25, 17, 3)
    assert st.dtype == torch.float32
    tam = 0.5 * (st[:, :, 11, :2] + st[:, :, 12, :2])
    assert torch.allclose(tam, torch.zeros_like(tam), atol=1e-9)
    assert torch.isfinite(st).all()


def test_build_seq_model_du_ten_va_loi():
    """5 tên hợp lệ đều dựng được (n_classes tuỳ ý); tên lạ → ValueError."""
    for ten in ["gru", "lstm", "tcn", "transformer", "stgcn"]:
        m = build_seq_model(ten, IN_DIM, n_classes=5)
        out = m(torch.randn(1, 8, IN_DIM)) if ten != "stgcn" else m(torch.randn(1, 8, 17, 3))
        assert out.shape == (1, 5)
    # chữ hoa/thường không quan trọng
    m = build_seq_model("GRU", IN_DIM)
    assert m(torch.randn(1, 4, IN_DIM)).shape == (1, 4)
    with pytest.raises(ValueError):
        build_seq_model("bert", IN_DIM)


def test_transformer_mask():
    """Mask (B,T): chuỗi có phần đệm vẫn finite; gộp trung bình chỉ trên khung hợp lệ."""
    torch.manual_seed(0)
    m = build_seq_model("transformer", IN_DIM, n_classes=4)
    m.eval()
    x = torch.randn(2, 20, IN_DIM)
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[1, 12:] = False  # clip 2 chỉ dài 12 khung
    with torch.no_grad():
        y = m(x, mask=mask)
        assert y.shape == (2, 4)
        assert torch.isfinite(y).all()
        # không mask cũng chạy được
        y_khong_mask = m(x)
        assert y_khong_mask.shape == (2, 4)


# ---------------------------------------------------------- baseline ----


def _tao_du_lieu_tach():
    """Dữ liệu giả 2 lớp tách được: mean ±2, nhiễu 0.3 (W=20, F=4), seed 0."""
    rng = np.random.default_rng(0)
    N, W, F = 60, 20, 4
    X = rng.normal(0.0, 0.3, size=(N, W, F)).astype(np.float32)
    y = np.zeros(N, dtype=int)
    X[: N // 2] += 2.0  # lớp 0 lệch +2
    X[N // 2 :] -= 2.0  # lớp 1 lệch −2
    y[N // 2 :] = 1
    return X, y


@pytest.mark.parametrize("ten", ["centroid", "knn", "rf"])
def test_baselines_du_lieu_gia_tach(ten: str):
    """Centroid/KNN/RF: accuracy > 0.9 trên tập kiểm; proba tổng = 1, finite."""
    X, y = _tao_du_lieu_tach()
    baseline = {"centroid": CentroidBaseline(), "knn": KNNBaseline(), "rf": RFBaseline()}[ten]
    baseline.fit(X[:40], y[:40])
    du_bao = baseline.predict(X[40:])
    acc = float((du_bao == y[40:]).mean())
    print(f"[baseline] {ten}: accuracy={acc:.3f}")
    assert acc > 0.9, (ten, acc)
    proba = baseline.predict_proba(X[40:])
    assert proba.shape == (20, 2)
    assert np.all(np.isfinite(proba))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_majority_baseline():
    """Majority: predict = lớp nhiều nhất; predict_proba = tần suất lớp."""
    X, _ = _tao_du_lieu_tach()
    y_fit = np.array([0] * 30 + [1] * 10)  # lệch lớp 3:1
    b = MajorityBaseline()
    b.fit(X[:40], y_fit)
    du_bao = b.predict(X[40:])
    assert np.all(du_bao == 0)  # lớp nhiều nhất là 0
    proba = b.predict_proba(X[40:])
    assert proba.shape == (20, 2)
    assert np.allclose(proba, np.tile([0.75, 0.25], (20, 1)), atol=1e-9)


def test_window_stats_dung_cong_thuc():
    """window_stats: (N,W,F) → (N,4F) [mean, std ddof=0, min, max]; X 2D đi thẳng."""
    w = np.array([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 0.0], [7.0, 0.0]]])
    s = window_stats(w)
    assert s.shape == (2, 8)
    assert s[0, :2] == pytest.approx([2.0, 3.0])  # mean
    assert s[0, 2:4] == pytest.approx([1.0, 1.0])  # std ddof=0 của [1,3] và [2,4]
    assert s[0, 4:6] == pytest.approx([1.0, 2.0])  # min
    assert s[0, 6:8] == pytest.approx([3.0, 4.0])  # max
    x2d = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert np.array_equal(window_stats(x2d), x2d)  # 2 chiều → đi thẳng
    with pytest.raises(ValueError):
        window_stats(np.zeros((2, 3, 4, 5)))


def test_window_stats_nan_bo_qua():
    """NaN bị bỏ qua khi tính thống kê; cột/khung toàn NaN → 0.

    Bị checker yêu cầu lần giao 1: bản cũ để NaN đi qua làm Centroid/KNN raise
    ValueError 'Input X contains NaN' trong khi Majority/RF chạy được.
    """
    w = np.array(
        [
            [[1.0, np.nan], [3.0, np.nan]],  # khung 0: cột 0 hợp lệ, cột 1 toàn NaN
            [[np.nan, np.nan], [np.nan, np.nan]],  # khung 1: toàn NaN
        ]
    )
    s = window_stats(w)
    assert s.shape == (2, 8)
    # khung 0, cột 0: mean([1,3])=2, std=1, min=1, max=3 — không bị NaN phá
    assert s[0, 0] == pytest.approx(2.0)
    assert s[0, 2] == pytest.approx(1.0)
    assert s[0, 4] == pytest.approx(1.0)
    assert s[0, 6] == pytest.approx(3.0)
    # khung 0, cột 1 toàn NaN → mọi thống kê 0
    assert np.all(s[0, [1, 3, 5, 7]] == 0.0)
    # khung 1 toàn NaN → cả 8 thống kê 0
    assert np.all(s[1] == 0.0)


def test_baselines_chiu_nan():
    """Cửa sổ chứa NaN: cả 4 baseline fit/predict/predict_proba không lỗi, finite."""
    X, y = _tao_du_lieu_tach()
    X_nan = X.copy()
    X_nan[:, ::2, :2] = np.nan  # nửa số khung, 2 cột đầu là NaN (mô phỏng góc NaN)
    for ten, b in [
        ("majority", MajorityBaseline()),
        ("centroid", CentroidBaseline()),
        ("knn", KNNBaseline()),
        ("rf", RFBaseline()),
    ]:
        b.fit(X_nan[:40], y[:40])
        du_bao = b.predict(X_nan[40:])
        assert du_bao.shape == (20,), ten
        proba = b.predict_proba(X_nan[40:])
        assert proba.shape == (20, 2), ten
        assert np.all(np.isfinite(proba)), ten


def test_baselines_ten_cot_2_chieu():
    """Baselines nhận X 2 chiều (thống kê sẵn) như X 3 chiều — kết quả như nhau."""
    X, y = _tao_du_lieu_tach()
    b1 = CentroidBaseline().fit(X[:40], y[:40])
    b2 = CentroidBaseline().fit(window_stats(X[:40]), y[:40])
    assert np.array_equal(b1.predict(X[40:]), b2.predict(window_stats(X[40:])))
