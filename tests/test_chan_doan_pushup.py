"""Kiểm thử chẩn đoán push-up bằng ảnh và khớp giả lập."""

import numpy as np
import pytest
import torch

from fitcoach.pose.tracker import cat_nguoi
from fitcoach.pose.transforms import affine_points
from scripts.pose import chan_doan_pushup as cd
from scripts.pose.eval_mediapipe_penn import doi_cho_trai_phai_than


INPUT_SIZE = (256, 192)


def test_cat_goc_trung_cat_nguoi():
    rng = np.random.default_rng(42)
    anh = rng.integers(0, 256, (220, 320, 3), dtype=np.uint8)
    hop = [23.5, 51.3, 256.4, 140.8]

    tensor, _, nghich = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, rot_deg=0)
    tensor_goc, nghich_goc = cat_nguoi(anh, hop, INPUT_SIZE, padding=1.25)

    torch.testing.assert_close(tensor, tensor_goc, rtol=0, atol=0)
    np.testing.assert_array_equal(nghich, nghich_goc)


@pytest.mark.parametrize("rot_deg", [-90, 90])
def test_xoay_anh_va_anh_xa_cham_sang_ve_nguon(rot_deg):
    anh = np.zeros((200, 220, 3), dtype=np.uint8)
    diem = np.array([[108.0, 86.0]])
    anh[86, 108] = 255
    # Hộp 96×128 cho tỉ lệ 2, giúp đo phép nghịch đảo mà không vướng làm tròn float32.
    tensor, thuan, nghich = cd.cat_bien_the(
        anh, [62, 36, 158, 164], INPUT_SIZE, 1.0, rot_deg
    )

    y_cat, x_cat = np.unravel_index(tensor[0].argmax().item(), INPUT_SIZE)
    diem_doc = affine_points([[x_cat, y_cat]], nghich)
    assert np.linalg.norm(diem_doc - diem) <= 1.5
    np.testing.assert_allclose(
        affine_points(affine_points(diem, thuan), nghich), diem, rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("rot_deg", [-90, 90])
def test_xoay_vua_chua_du_hop_va_xoay_giu_bao_toan_ti_le(rot_deg):
    anh = np.zeros((200, 320, 3), dtype=np.uint8)
    hop = [48, 64, 272, 136]
    dinh_hop = [[48, 64], [272, 64], [48, 136], [272, 136]]
    scale_vua, _ = cd.scale_xoay(hop, INPUT_SIZE, giu=False)
    scale_giu, phong_them = cd.scale_xoay(hop, INPUT_SIZE, giu=True)
    _, goc, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, 0)
    _, xoay_vua, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, rot_deg, scale_vua)
    _, xoay_giu, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, rot_deg, scale_giu)

    x, y = affine_points(dinh_hop, xoay_vua).T
    assert np.all((x >= 0) & (x < INPUT_SIZE[1]))
    assert np.all((y >= 0) & (y < INPUT_SIZE[0]))
    assert not phong_them
    np.testing.assert_allclose(
        np.linalg.norm(xoay_giu[:, :2], axis=0),
        np.linalg.norm(goc[:, :2], axis=0),
        rtol=0,
        atol=1e-7,
    )


def test_xoay_giu_chi_tang_de_hop_xoay_vua_khung():
    # Sau xoay, hộp đứng 40×160 thành 160×40. Cạnh ngang cần 176 px nguồn
    # để có viền 1,1, nên cạnh dọc của bản vá là 176 / 0,75 px.
    scale, phong_them = cd.scale_xoay([80, 20, 120, 180], INPUT_SIZE, giu=True)

    assert phong_them
    np.testing.assert_allclose(scale, [176, 176 / 0.75])


@pytest.mark.parametrize("dau_trai, chieu_dung", [(True, -90), (False, 90)])
def test_oracle_dat_vai_len_tren_co_chan(dau_trai, chieu_dung):
    anh = np.zeros((200, 320, 3), dtype=np.uint8)
    hop = [48, 64, 272, 136]
    scale, _ = cd.scale_xoay(hop, INPUT_SIZE, giu=False)
    _, affine_cong, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, 90, scale)
    _, affine_tru, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, -90, scale)
    x_vai, x_chan = (72, 252) if dau_trai else (252, 72)
    gt = np.zeros((17, 3))
    gt[5:7] = [[x_vai, 94, 1], [x_vai, 102, 1]]
    gt[15:17] = [[x_chan, 94, 1], [x_chan, 102, 1]]

    chieu, mac_dinh = cd.chon_chieu_oracle(gt, affine_cong, affine_tru)

    assert chieu == chieu_dung
    assert not mac_dinh


def test_oracle_thieu_co_chan_dung_hong_hoac_mac_dinh():
    anh = np.zeros((200, 320, 3), dtype=np.uint8)
    hop = [48, 64, 272, 136]
    _, affine_cong, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, 90)
    _, affine_tru, _ = cd.cat_bien_the(anh, hop, INPUT_SIZE, 1.25, -90)
    gt = np.zeros((17, 3))
    gt[5:7] = [[72, 94, 1], [72, 102, 1]]
    gt[11:13] = [[166, 94, 1], [166, 102, 1]]

    assert cd.chon_chieu_oracle(gt, affine_cong, affine_tru) == (-90, False)

    gt[11:13, 2] = 0
    assert cd.chon_chieu_oracle(gt, affine_cong, affine_tru) == (90, True)


@pytest.fixture
def gt_than():
    gt = np.zeros((17, 3))
    gt[5:17] = [
        [40, 45, 1], [80, 45, 1], [36, 55, 1], [86, 55, 1], [38, 65, 1], [84, 65, 1],
        [42, 75, 1], [82, 75, 1], [40, 85, 1], [81, 85, 1], [43, 95, 1], [83, 95, 1],
    ]
    return gt


def test_ghep_lr_giu_thang_khi_du_doan_trung_gt(gt_than):
    gt_lr = doi_cho_trai_phai_than(gt_than)

    gt_chon = cd.ghep_lr_tung_phan(gt_than.copy(), gt_than, gt_lr)

    np.testing.assert_array_equal(gt_chon, gt_than)


def test_ghep_lr_chi_doi_tay_va_mang_theo_visibility(gt_than):
    gt_than[9, 2] = 0
    gt_lr = doi_cho_trai_phai_than(gt_than)
    gt_tay = gt_than.copy()
    gt_tay[5:11] = gt_lr[5:11]
    pred = gt_tay.copy()
    pred[:, 2] = 1

    gt_chon = cd.ghep_lr_tung_phan(pred, gt_than, gt_lr)

    np.testing.assert_array_equal(gt_chon, gt_tay)


def test_ghep_lr_bo_khop_khong_cung_nhin_thay(gt_than):
    # Nếu dùng cả cổ tay, hai điểm cách rất xa sẽ áp đảo vai và khuỷu.
    gt_than[[9, 10], 0] = [-1000, 1000]
    gt_than[9, 2] = 0
    gt_lr = doi_cho_trai_phai_than(gt_than)
    pred = gt_than.copy()
    pred[9:11, :2] = gt_lr[9:11, :2]
    pred[:, 2] = 1

    gt_chon = cd.ghep_lr_tung_phan(pred, gt_than, gt_lr)

    np.testing.assert_array_equal(gt_chon, gt_than)


def test_ghep_lr_hoa_giu_thang(gt_than):
    gt_lr = doi_cho_trai_phai_than(gt_than)
    pred = (gt_than + gt_lr) / 2

    gt_chon = cd.ghep_lr_tung_phan(pred, gt_than, gt_lr)

    np.testing.assert_array_equal(gt_chon, gt_than)


def test_nhom_nghieng_xep_dung_bien():
    goc = np.array([-1, 0, 29.99, 30, 59.99, 60, 90, 90.01, np.nan])
    np.testing.assert_array_equal(cd.nhom_nghieng(goc), [-1, 0, 0, 1, 1, 2, 2, -1, -1])


def test_mat_na_du_than_chi_xet_12_khop_than(gt_than):
    gt = np.repeat(gt_than[None], 4, axis=0)
    gt[1, 0, 2] = 1
    gt[2, 5, 2] = 0
    gt[3, 16, 2] = 0
    np.testing.assert_array_equal(cd.mat_na_du_than(gt), [True, True, False, False])


def test_trung_vi_truot_cua_so_nam_co_cat_bien():
    # X chứa hai đột biến. Y tăng đều để xác nhận xử lý từng tọa độ.
    xy = np.array([[0, 0], [100, 1], [4, 2], [6, 3], [8, 4], [98, 5]])
    mong_doi = [[4, 1], [5, 1.5], [6, 2], [8, 3], [7, 3.5], [8, 4]]
    np.testing.assert_array_equal(cd.trung_vi_truot(xy), mong_doi)



def test_nghieng_than_gt_chi_can_mot_vai_mot_hong():
    """Leader sửa: nhìn nghiêng chỉ thấy một bên vẫn phải đo được góc thân (bản đầu trả NaN)."""
    gt = np.zeros((3, 17, 3))
    # Khung 0: nằm ngang, chỉ thấy vai trái (5) và hông trái (11).
    gt[0, 5] = [100, 50, 1]
    gt[0, 11] = [10, 52, 1]
    # Khung 1: đứng thẳng, đủ hai vai hai hông.
    gt[1, 5], gt[1, 6], gt[1, 11], gt[1, 12] = [40, 10, 1], [60, 10, 1], [40, 90, 1], [60, 90, 1]
    # Khung 2: không thấy hông nào → NaN, nhóm -1.
    gt[2, 5] = [10, 10, 1]
    goc = cd.nghieng_than_gt(gt)
    assert goc[0] == pytest.approx(88.7, abs=0.5)
    assert goc[1] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(goc[2])
    np.testing.assert_array_equal(cd.nhom_nghieng_gt(gt), [2, 0, -1])


def test_nhom_doan_ngan_xep_dung_bien():
    np.testing.assert_array_equal(cd.nhom_doan_ngan([0.0, 0.049, 0.05, 0.1, 0.199, 0.2, np.nan]),
                                  [0, 0, 1, 2, 2, 3, -1])


def test_do_doan_ngan_dua_cap_vao_dung_nhom():
    """Một khung: khuỷu trái có cẳng tay rất ngắn (nhóm <0,05), các góc khác dài; dự đoán trùng nhãn → MAE 0."""
    gt = np.zeros((1, 17, 3))
    toa_do = {5: (50, 20), 6: (70, 20), 7: (50, 50), 8: (70, 50), 9: (52, 52), 10: (70, 80),
              11: (50, 100), 12: (70, 100), 13: (50, 140), 14: (70, 140), 15: (50, 180), 16: (70, 180)}
    for k, (x, y) in toa_do.items():
        gt[0, k] = [x, y, 1]
    mau = {"pred17": gt.copy(), "gt17": gt, "gt17_lr": doi_cho_trai_phai_than(gt),
           "bbox": np.array([[0.0, 0.0, 200.0, 200.0]]), "detected": np.array([True])}
    kq = cd.do_doan_ngan([mau])
    assert kq["<0,05"]["so_cap"] >= 1
    assert sum(v["so_cap"] for v in kq.values()) == sum(np.isfinite(v).sum() for v in cd.sai_so_co_dau(mau).values())
    assert all(v["mae"] == pytest.approx(0.0) for v in kq.values() if v["so_cap"])
