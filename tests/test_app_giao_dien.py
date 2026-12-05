"""Kiểm chứng giao diện app (APP2_T01): ``ve_khung``, ``BoVe`` và ``chay_app.py``.

Không cần model thật: dùng ``DongCoGia`` từ giao kèo ``fitcoach.app.giao_tiep``.
"""

import sys

import cv2
import numpy as np
import pytest

from fitcoach.app.giao_dien import BoVe, LamMuotKhungXuong, mau_diem, ve_khung, ve_tong_ket
from fitcoach.app.giao_tiep import DongCoGia, KetQuaKhung, SuKienRep
from fitcoach.video.io import iter_frames
from scripts.app import chay_app

FPS_GIA = 20  # fps của video giả tạo trong test


def _tao_video_gia(duong, so_khung: int):
    """Ghi video MP4 nhỏ (khung xám 160×120) để test vòng chạy chay_app."""
    bo_ghi = cv2.VideoWriter(
        str(duong), cv2.VideoWriter_fourcc(*"mp4v"), FPS_GIA, (160, 120),
    )
    try:
        assert bo_ghi.isOpened()
        for i in range(so_khung):
            bo_ghi.write(np.full((120, 160, 3), 30 + 2 * i, dtype=np.uint8))
    finally:
        bo_ghi.release()


def test_ve_khung_100_khung_dong_co_gia():
    """100 khung qua ``ve_khung`` (lõi giả) — không lỗi, giữ kích thước/dtype, không sửa ảnh vào."""
    dong_co = DongCoGia(bai_tap="squat", chu_ky_s=0.1)  # nhiều rep để có khung rep_moi
    khung = np.full((240, 320, 3), 40, dtype=np.uint8)
    ban_sao = khung.copy()
    for i in range(100):
        kq = dong_co.xu_ly(khung, i / 20.0)
        ket_qua = ve_khung(khung, kq, fps_hien_thi=30.0)
        assert ket_qua.shape == khung.shape
        assert ket_qua.dtype == np.uint8
    # Ảnh đầu vào nguyên vẹn sau cả trăm khung vẽ.
    np.testing.assert_array_equal(khung, ban_sao)
    # Có vẽ gì đó (khung ra khác khung vào).
    assert not np.array_equal(khung, ket_qua)


def test_ve_khung_box_none():
    """Khung không thấy người (box/keypoints None) — không lỗi, vẫn vẽ bảng thông tin."""
    kq = KetQuaKhung(
        t=3.0,
        box=None,
        keypoints=None,
        bai_tap="khong_tap",
        xac_suat={},
        so_rep={"squat": 2},
        thoi_gian_ms={"tang12": 25.0, "tang3": 0.0, "dem": 0.1, "tong": 25.1},
    )
    khung = np.zeros((120, 160, 3), dtype=np.uint8)
    anh = ve_khung(khung, kq, fps_hien_thi=None)
    assert anh.shape == khung.shape and anh.dtype == np.uint8
    # Bảng góc trên trái có chữ (vùng đó không còn toàn đen); không vẽ hộp/xương.
    assert (anh[:60, :100] > 0).any()
    # Vùng trên-phải còn nguyên đen (chỉ có dòng ms góc dưới có thể tràn ngang).
    assert (anh[:75, 120:] == 0).all()


def test_bo_ve_giu_hieu_rep_khoang_5_phan_tram_giay():
    """Hiệu ứng rep kéo dài ~0,5 s qua ``BoVe``: khung ngay sau khung chốt rep vẫn khác bản vẽ thường."""
    dong_co = DongCoGia(bai_tap="squat", chu_ky_s=2.0)
    khung = np.full((240, 320, 3), 40, dtype=np.uint8)
    bo_ve = BoVe()

    # Tới khung t = 2,0 s — lõi giả chốt rep đầu tiên.
    kq_rep = None
    for i in range(41):
        kq = dong_co.xu_ly(khung, i / 20.0)
        if kq.rep_moi:
            kq_rep = kq
    assert kq_rep is not None
    anh_rep = bo_ve.ve_khung(khung, kq_rep)

    # Khung kế tiếp (t = 2,05 s, trong 0,5 s) — BoVe vẫn đang nhấn, khác bản vẽ không nhấn.
    kq_sau = dong_co.xu_ly(khung, 2.05)
    assert not kq_sau.rep_moi
    anh_sau_bo_ve = bo_ve.ve_khung(khung, kq_sau)
    anh_sau_thuong = ve_khung(khung, kq_sau)
    assert not np.array_equal(anh_sau_bo_ve, anh_sau_thuong)

    # Sau khi quá 0,5 s (t = 2,6 s) — hết hiệu ứng: ảnh khác với lúc còn nhấn
    # (APP2_T03: BoVe vẫn giữ Form/dải ô như thường, chỉ tắt phần nhấn số rep).
    kq_xa = dong_co.xu_ly(khung, 2.6)
    assert not kq_xa.rep_moi
    anh_het_bo_ve = bo_ve.ve_khung(khung, kq_xa)
    assert not np.array_equal(anh_sau_bo_ve, anh_het_bo_ve)


def test_chay_app_video_gia(tmp_path, capsys):
    """``chay_app.py --dong-co gia --khong-hien --ghi`` chạy xong, file ra đủ số khung."""
    video = tmp_path / "clip_tap.mp4"
    _tao_video_gia(video, so_khung=50)  # 2,5 s ở 20 fps → lõi giả chốt rep tại t = 2,0 s
    file_ra = tmp_path / "ra" / "ket_qua.mp4"

    ma = chay_app.main([
        "--video", str(video),
        "--dong-co", "gia", "--bai-gia", "squat",
        "--khong-hien", "--ghi", str(file_ra),
    ])

    assert ma == 0
    assert file_ra.is_file() and file_ra.stat().st_size > 0
    khung_ra = list(iter_frames(file_ra))
    # APP2_T02 nối thêm màn tổng kết: 50 khung nguồn + 3 s × 20 fps = 60 khung → 110.
    assert len(khung_ra) == 110
    assert khung_ra[0].image.shape == (120, 160, 3)

    thong_bao = capsys.readouterr().out
    assert "50" in thong_bao and "Tóm tắt" in thong_bao
    assert "squat=1" in thong_bao  # đúng 1 rep chốt tại t = 2,0 s


def test_dong_co_that_chua_co_module(tmp_path, monkeypatch, capsys):
    """``--dong-co that`` khi chưa có ``fitcoach.app.dong_co`` → lỗi rõ ràng, không crash khó hiểu."""
    # Module chưa có: import quay về None trong sys.modules → ImportError.
    monkeypatch.setitem(sys.modules, "fitcoach.app.dong_co", None)
    with pytest.raises(SystemExit) as bat:
        chay_app.main([
            "--video", str(tmp_path / "khong_can.mp4"),
            "--dong-co", "that", "--khong-hien",
        ])
    assert bat.value.code == 2  # argparse.error
    loi = capsys.readouterr().err
    assert "lõi thật" in loi and "--dong-co gia" in loi


def test_mau_diem_bon_nhom_ke_ca_bien():
    """mau_diem: ≥80 xanh lá · 50–79 vàng · <50 đỏ · None xám — đúng cả biên 80/50."""
    xanh = mau_diem(80)
    vang = mau_diem(50)
    do_ = mau_diem(49)
    xam = mau_diem(None)
    assert mau_diem(100) == xanh and mau_diem(79) == vang and mau_diem(0) == do_
    assert len({xanh, vang, do_, xam}) == 4  # 4 nhóm màu đôi một khác nhau


def test_bo_ve_dai_10_o_du_3_mau_va_dat_lai():
    """BoVe giữ lịch sử rep: dải 10 ô tô đủ 3 màu điểm (100/72/40); dat_lai xoá sạch."""
    dong_co = DongCoGia(bai_tap="squat", chu_ky_s=0.1)  # rep mỗi 2 khung
    bo_ve = BoVe()
    khung = np.full((480, 640, 3), 40, dtype=np.uint8)
    anh = None
    for i in range(120):  # 6 s → 60 rep, 10 ô gần nhất đủ cả điểm 100/72/40
        anh = bo_ve.ve_khung(khung, dong_co.xu_ly(khung, i / 20.0))
    for diem in (100, 72, 40):
        mau = np.array(mau_diem(diem), dtype=np.uint8)
        assert (anh == mau).all(axis=-1).any(), f"thiếu màu điểm {diem} trong dải ô"

    # dat_lai: xoá lịch sử → khung kế tiếp chỉ còn 10 ô trống (không có màu điểm).
    bo_ve.dat_lai()
    kq_sau = dong_co.xu_ly(khung, 6.05)  # khung giữa hai rep — rep_moi rỗng
    anh_sau = bo_ve.ve_khung(khung, kq_sau)
    for diem in (100, 72, 40):
        mau = np.array(mau_diem(diem), dtype=np.uint8)
        assert not (anh_sau == mau).all(axis=-1).any()


def test_ve_khung_rep_chua_cham_khong_loi_320x240():
    """Rep diem=None (chưa chấm) + khung 320×240: ve_khung và BoVe không lỗi, hiện 'Form: –'."""
    khung = np.zeros((240, 320, 3), dtype=np.uint8)
    kq = KetQuaKhung(
        t=5.0,
        box=np.array([10.0, 15.0, 120.0, 110.0], dtype=np.float32),
        keypoints=None,
        bai_tap="squat",
        xac_suat={"squat": 0.9, "khong_tap": 0.1},
        so_rep={"squat": 3},
        rep_moi=[SuKienRep("squat", 3, 4.0, 5.0)],  # diem mặc định None
    )
    anh = ve_khung(khung, kq, fps_hien_thi=30.0)
    assert anh.shape == khung.shape and anh.dtype == np.uint8
    # "Form: –" màu xám (mau_diem(None)) có trong ảnh.
    mau_xam = np.array(mau_diem(None), dtype=np.uint8)
    assert (anh == mau_xam).all(axis=-1).any()

    # BoVe giữ rep chưa chấm làm rep gần nhất → các khung sau vẫn không lỗi.
    bo_ve = BoVe()
    bo_ve.ve_khung(khung, kq)
    kq_sau = KetQuaKhung(
        t=5.1, box=kq.box, keypoints=None, bai_tap="squat",
        xac_suat={"squat": 0.9}, so_rep={"squat": 3},
    )
    assert bo_ve.ve_khung(khung, kq_sau).shape == khung.shape


def test_ve_tong_ket_diem_tb_va_loi_hay_gap():
    """Màn tổng kết có cột Điểm TB + dòng Lỗi hay gặp; không lỗi cả màn rộng và màn hẹp 320 px."""
    tk = {
        "so_khung": 325, "thoi_luong_s": 12.96,
        "thoi_gian_theo_nhan": {"squat": 12.96},
        "su_kien_rep": [], "tong_rep": {"squat": 6},
        "nhip_tb_s_theo_rep": {"squat": 2.0},
        "diem_tb_theo_bai": {"squat": 70.7},
        "so_rep_tot_theo_bai": {"squat": 2},
        "so_rep_chua_cham_theo_bai": {"squat": 0},
        "loi_hay_gap_theo_bai": {
            "squat": [["Chưa xuống đủ sâu", 4], ["Chưa duỗi thẳng hết", 2]],
        },
        "ti_le_mat_nguoi": 0.0,
        "thoi_gian_ms": {"tang12": {"trung_vi": 30.0, "p90": 30.1}},
        "fps_xu_ly": 33.2,
    }
    anh = ve_tong_ket((640, 480), tk)
    assert anh.shape == (480, 640, 3) and anh.dtype == np.uint8
    anh_nho = ve_tong_ket((320, 240), tk)  # màn hẹp: rút gọn tiêu đề cột
    assert anh_nho.shape == (240, 320, 3) and anh_nho.dtype == np.uint8


def test_lam_muot_khung_xuong_giam_rung_va_khong_sua_dau_vao():
    """LamMuotKhungXuong giảm rung xen kẽ và không sửa mảng keypoint gốc."""
    lam_muot = LamMuotKhungXuong()
    chuoi_goc = []
    chuoi_muot = []
    for i in range(30):
        kps = np.full((17, 3), 100.0, dtype=np.float64)
        kps[:, 2] = 0.9
        # Khớp 5 rung ±12 px quanh 100 ở từng khung; khớp 6 đứng yên.
        kps[5, 0] = 100.0 + (12.0 if i % 2 == 0 else -12.0)
        ban_sao = kps.copy()
        ra = lam_muot.cap_nhat(kps, i / 25.0)
        np.testing.assert_array_equal(kps, ban_sao)  # không sửa đầu vào
        assert ra is not None and ra.shape == (17, 3)
        chuoi_goc.append(kps[5, 0])
        chuoi_muot.append(ra[5, 0])

    # Độ lệch chuẩn rung ở nửa sau giảm rõ so với tín hiệu thô (±12 px).
    assert np.std(chuoi_muot[10:]) < 0.6 * np.std(chuoi_goc[10:])


def test_lam_muot_khung_xuong_dat_lai_khi_mat_khop_hoac_ngat_gio():
    """Khớp khuất/NaN hoặc khe > max_gap_s / dt <= 0 tự đặt lại sạch, không kéo vệt hay lỗi."""
    lam_muot = LamMuotKhungXuong(max_gap_s=0.5)
    k0 = np.full((17, 3), 50.0, dtype=np.float64)
    k0[:, 2] = 0.9
    lam_muot.cap_nhat(k0, 0.0)

    # Khớp 7 tụt conf < 0,3 tại t=0,04 → đặt lại riêng khớp 7; khớp 5 vẫn mượt.
    k1 = k0.copy()
    k1[7, 2] = 0.1
    k1[5, 0] = 70.0
    ra1 = lam_muot.cap_nhat(k1, 0.04)
    assert ra1[5, 0] < 65.0

    # Khớp 7 hiện lại ở vị trí mới 200 → bắt đúng ngay 200, không bị kéo từ 50.
    k2 = k0.copy()
    k2[7, :2] = (200.0, 200.0)
    ra2 = lam_muot.cap_nhat(k2, 0.08)
    assert np.isclose(ra2[7, 0], 200.0) and np.isclose(ra2[7, 1], 200.0)

    # Khoảng ngắt > 0,5 s → đặt lại toàn bộ, khớp 5 nhảy thẳng tới 250.
    k3 = k0.copy()
    k3[5, :2] = (250.0, 250.0)
    ra3 = lam_muot.cap_nhat(k3, 1.0)
    assert np.isclose(ra3[5, 0], 250.0)

    # Thời gian không tăng (dt <= 0) → đặt lại an toàn, không ném ValueError.
    k4 = k0.copy()
    k4[5, :2] = (300.0, 300.0)
    ra4 = lam_muot.cap_nhat(k4, 0.5)
    assert np.isclose(ra4[5, 0], 300.0)
    assert lam_muot.cap_nhat(None, 0.6) is None


def test_bo_ve_chi_lam_muot_luc_ve_khong_doi_kq():
    """BoVe làm mượt hình vẽ so với ve_khung khi khớp rung nhưng giữ nguyên kq.keypoints."""
    khung = np.zeros((240, 320, 3), dtype=np.uint8)
    bo_ve = BoVe()
    k0 = np.full((17, 3), 120.0, dtype=np.float64)
    k0[:, 2] = 0.9
    kq0 = KetQuaKhung(t=0.0, box=None, keypoints=k0, bai_tap="squat", xac_suat={"squat": 0.9}, so_rep={})
    bo_ve.ve_khung(khung, kq0)

    k1 = k0.copy()
    k1[:, 0] = 180.0
    ban_sao = k1.copy()
    kq1 = KetQuaKhung(t=0.04, box=None, keypoints=k1, bai_tap="squat", xac_suat={"squat": 0.9}, so_rep={})
    anh_muot = bo_ve.ve_khung(khung, kq1)
    anh_tho = ve_khung(khung, kq1)

    np.testing.assert_array_equal(kq1.keypoints, ban_sao)  # KetQuaKhung gốc nguyên vẹn
    assert not np.array_equal(anh_muot, anh_tho)  # bản vẽ đã làm mượt khác bản vẽ thô

