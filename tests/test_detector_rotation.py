"""Kiểm tra tăng cường xoay bằng ảnh và hộp giả lập."""

import cv2
import numpy as np
import pytest
import torch


@pytest.mark.parametrize("ten_ham", ["xoay_hop_90", "xoay_hop_90_nguoc"])
def test_xoay_mang_hop_khop_tung_hop(ten_ham):
    from fitcoach.pose import detector_data

    xoay = getattr(detector_data, ten_ham)
    hop = np.array([[5, 4, 30, 11], [0, 0, 37, 23], [12.5, 9.5, 22.5, 20.5]])
    mang = xoay(hop, 37, 23)
    assert mang.shape == hop.shape
    assert mang.dtype == np.float32
    np.testing.assert_array_equal(mang, np.stack([xoay(h, 37, 23) for h in hop]))
    assert xoay(hop[:0], 37, 23).shape == (0, 4)


@pytest.mark.parametrize("chon_chieu, chieu_xoay", [
    (0.25, cv2.ROTATE_90_CLOCKWISE),
    (0.75, cv2.ROTATE_90_COUNTERCLOCKWISE),
])
def test_xoay_ngau_nhien_khop_hop_bao_pixel(monkeypatch, chon_chieu, chieu_xoay):
    from fitcoach.pose.detector_data import _xoay_ngau_nhien

    anh = np.zeros((23, 37, 3), dtype=np.uint8)
    anh[4:11, 5:30] = 255
    hop = np.array([[5, 4, 30, 11]], dtype=np.float32)
    # Lần rút đầu quyết định xoay; lần sau kiểm tra lần lượt hai chiều.
    so_ngau_nhien = iter([0.25, chon_chieu])
    monkeypatch.setattr(torch, "rand", lambda _: torch.tensor(next(so_ngau_nhien)))
    anh_xoay, hop_xoay = _xoay_ngau_nhien(anh, hop, p_xoay=1)
    assert anh_xoay.shape == (37, 23, 3)
    np.testing.assert_array_equal(anh_xoay, cv2.rotate(anh, chieu_xoay))
    y, x = np.nonzero(anh_xoay[:, :, 0] == 255)
    np.testing.assert_allclose(hop_xoay, [[x.min(), y.min(), x.max() + 1, y.max() + 1]], atol=1)


def test_tat_xoay_giu_nguyen_du_lieu_va_rng():
    from fitcoach.pose.detector_data import _xoay_ngau_nhien

    anh = np.arange(15, dtype=np.uint8).reshape(3, 5)
    hop = np.array([[1, 0, 4, 2]], dtype=np.float32)
    rng = torch.random.get_rng_state()
    anh_sau, hop_sau = _xoay_ngau_nhien(anh, hop, p_xoay=0)
    np.testing.assert_array_equal(anh_sau, anh)
    np.testing.assert_array_equal(hop_sau, hop)
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_dataset_co_xoay_tra_dich_hop_le(tmp_path):
    from fitcoach.pose.detector_data import DetectorDataset

    anh = np.zeros((91, 127, 3), dtype=np.uint8)
    anh[20:60, 50:80] = 255
    ok, png = cv2.imencode(".png", anh)
    assert ok
    file = tmp_path / "ảnh xoay.png"
    png.tofile(file)
    hop = np.array([[50, 20, 80, 60]], dtype=np.float32)
    dataset = DetectorDataset([{"file": file, "boxes": hop}], p_xoay=1.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        tensor, dich = dataset[0]

    assert tensor.shape == (3, 256, 256)
    assert dich["mask"].count_nonzero() == 1
    mat_na = dich["mask"][0].bool()
    rong, cao = dich["size"][:, mat_na].flatten()
    assert rong > cao > 0  # Hộp đứng thành hộp nằm sau khi xoay.
    np.testing.assert_array_equal(hop, [[50, 20, 80, 60]])
