"""Test các hàm thuần của scripts/pose/chan_doan_detector.py (không cần dữ liệu, không cần GPU)."""

import cv2
import numpy as np
import pytest

from fitcoach.pose.detector_data import xoay_hop_90, xoay_hop_90_nguoc
from scripts.pose.chan_doan_detector import (
    CANH_H256, CANH_WH, TEN_H256, TEN_WH, nhom, phan_loai_loi,
)


def _hop_bao_pixel_trang(anh):
    """Hộp bao pixel trắng theo mép pixel: x2 = cột cuối + 1."""
    ys, xs = np.nonzero(anh)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def test_xoay_hop_90_khop_cv2_rotate():
    # Kích thước lẻ và hình chữ nhật lệch tâm để bắt lỗi đổi nhầm W/H hay lệch 1 px.
    anh = np.zeros((23, 37), dtype=np.uint8)
    anh[4:11, 5:30] = 255  # x 5..29, y 4..10 → hộp [5, 4, 30, 11]
    hop = _hop_bao_pixel_trang(anh)
    assert hop.tolist() == [5, 4, 30, 11]
    xoay = cv2.rotate(anh, cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_allclose(xoay_hop_90(hop, 37, 23), _hop_bao_pixel_trang(xoay), atol=1)


def test_xoay_hop_90_nguoc_khop_cv2_rotate():
    anh = np.zeros((23, 37), dtype=np.uint8)
    anh[4:11, 5:30] = 255
    xoay = cv2.rotate(anh, cv2.ROTATE_90_COUNTERCLOCKWISE)
    np.testing.assert_allclose(xoay_hop_90_nguoc([5, 4, 30, 11], 37, 23), _hop_bao_pixel_trang(xoay), atol=1)
    # Xoay thuận rồi xoay ngược (ảnh sau xoay thuận rộng 23, cao 37) phải về hộp ban đầu.
    np.testing.assert_allclose(xoay_hop_90_nguoc(xoay_hop_90([5, 4, 30, 11], 37, 23), 23, 37), [5, 4, 30, 11])


def test_xoay_bon_lan_ve_hop_ban_dau():
    hop, W, H = np.array([5, 4, 30, 11], dtype=np.float32), 37, 23
    ket_qua = hop
    for _ in range(4):
        ket_qua = xoay_hop_90(ket_qua, W, H)
        W, H = H, W  # sau mỗi lần xoay, ảnh đổi chiều rộng và chiều cao
    np.testing.assert_allclose(ket_qua, hop)


@pytest.mark.parametrize("iou_top1, iou_max, co_hop, chua_tam, mong_doi", [
    (0.7, 0.7, True, True, "a_dung"),
    (0.5, 0.5, True, True, "a_dung"),          # biên: IoU đúng 0,5 vẫn tính là đúng
    (0.0, 0.0, False, False, "b_khong_thay"),
    (0.0, 0.6, True, False, "c_chon_nham"),
    (0.49, 0.49, True, True, "d_lech_khung"),
    (0.05, 0.05, True, True, "e_cho_khac"),     # chứa tâm nhưng IoU < 0,1
    (0.3, 0.3, True, False, "e_cho_khac"),      # không chứa tâm
])
def test_phan_loai_loi(iou_top1, iou_max, co_hop, chua_tam, mong_doi):
    assert phan_loai_loi(iou_top1, iou_max, co_hop, chua_tam) == mong_doi


def test_nhom_bien():
    assert nhom(15.9, CANH_H256, TEN_H256) == "<16"
    assert nhom(16, CANH_H256, TEN_H256) == "16-32"
    assert nhom(128, CANH_H256, TEN_H256) == ">=128"
    assert nhom(0.49, CANH_WH, TEN_WH) == "<0.5"
    assert nhom(1.3, CANH_WH, TEN_WH) == "1.3-2"
    assert nhom(2.0, CANH_WH, TEN_WH) == ">=2"
