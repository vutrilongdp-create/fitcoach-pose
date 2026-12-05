"""Test APP1_T04: chế độ khoá bài — ``DongCoApp.khoa_bai`` + ``chay_app`` + cảnh báo ``BoVe``.

Dùng pipeline + bộ nhận dạng giả như ``tests/test_app_dong_co.py``; video giả cho
lượt chạy ``chay_app`` tạo bằng ``cv2.VideoWriter`` (như ``tests/test_app_nhat_ky.py``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "tests"))

from fitcoach.app.dong_co import DongCoApp  # noqa: E402
from fitcoach.app.giao_dien import BoVe  # noqa: E402
from fitcoach.app.giao_tiep import NHAN_CHUA_RO, DongCoGia, KetQuaKhung  # noqa: E402

from scripts.app import chay_app  # noqa: E402  (namespace package qua CWD của python -m pytest)

from test_app_dong_co import FPS, _chay, _chuoi_squat, _NhanDangGia, _PipelineGia  # noqa: E402
from test_app_nhat_ky import _tao_video_gia  # noqa: E402


def test_khoa_squat_nhan_dang_lunge():
    """Tầng 3 luôn nói 'lunge' nhưng khoá 'squat' → rep chốt là squat, đúng số, mô hình giữ ý kiến."""
    khop = _chuoi_squat(3)
    dc = DongCoApp(
        pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(0.5, "lunge")]),
        bai_khoa="squat",
    )
    kq = _chay(dc, len(khop))
    su_kien = [s for k in kq for s in k.rep_moi]
    assert kq[-1].so_rep["squat"] == 3 and kq[-1].so_rep["lunge"] == 0
    assert all(s.bai_tap == "squat" for s in su_kien)
    assert kq[-1].bai_tap == "squat"
    assert kq[-1].bai_khoa == "squat"
    assert kq[-1].bai_mo_hinh == "lunge"          # ý kiến tầng 3 giữ lại để cảnh báo
    assert "lunge" in kq[-1].xac_suat             # xác suất tầng 3 giữ nguyên


def test_khoa_dem_du_khi_tang3_chua_ro():
    """Khoá ngay khi tầng 3 còn 'chua_ro' → vẫn đếm theo bài khoá từ khung đầu."""
    khop = _chuoi_squat(2)
    # lịch đổi nhãn ở t rất lớn → tầng 3 là chua_ro suốt clip
    dc = DongCoApp(
        pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(1e9, "lunge")]),
        bai_khoa="squat",
    )
    kq = _chay(dc, len(khop))
    assert kq[-1].so_rep["squat"] == 2
    assert kq[-1].bai_tap == "squat"
    assert kq[-1].bai_mo_hinh == NHAN_CHUA_RO


def test_doi_khoa_squat_sang_pushup_giua_chung():
    """Đổi khoá giữa chừng: rep squat đã chốt giữ nguyên, không rep ma ở ranh giới."""
    khop = _chuoi_squat(2) + _chuoi_squat(3)  # đoạn 1 đủ 2 rep; đoạn 2 còn dở khi đổi khoá
    n1 = len(_chuoi_squat(2))
    dc = DongCoApp(
        pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(0.5, "lunge")]),
        bai_khoa="squat",
    )
    anh = np.zeros((240, 200, 3), np.uint8)
    so_sk_squat = 0
    so_sk_pushup = 0
    for i, _ in enumerate(khop):
        if i == n1:
            dc.khoa_bai("pushup")
        ra = dc.xu_ly(anh, i / FPS)
        so_sk_squat += sum(1 for s in ra.rep_moi if s.bai_tap == "squat")
        so_sk_pushup += sum(1 for s in ra.rep_moi if s.bai_tap == "pushup")
        if i >= n1:
            assert ra.bai_tap == "pushup"  # đếm theo bài khoá mới ngay tại khung đổi
    assert so_sk_squat == 2 and so_sk_pushup == 0
    assert ra.so_rep["squat"] == 2 and ra.so_rep["pushup"] == 0
    assert ra.bai_khoa == "pushup" and ra.bai_mo_hinh == "lunge"

    # khoá lại squat: khung nghỉ sau khi khoá không sinh rep ma
    for i in range(3):
        ra = dc.xu_ly(anh, (len(khop) + i) / FPS)
    assert ra.so_rep["squat"] == 2 and ra.so_rep["pushup"] == 0


def test_dat_lai_giu_khoa_mo_khoa_va_bai_la():
    dc = DongCoApp(
        pipeline=_PipelineGia([None] * 5), bo_nhan_dang=_NhanDangGia([(0.0, "squat")]),
        bai_khoa="pushup",
    )
    dc.dat_lai()
    assert dc.bai_khoa == "pushup"          # dat_lai KHÔNG mở khoá
    with pytest.raises(ValueError):
        dc.khoa_bai("plank")
    with pytest.raises(ValueError):
        dc.khoa_bai("khong_tap")
    dc.khoa_bai(None)
    assert dc.bai_khoa is None

    # sau khi mở khoá: hành vi cũ — đi theo nhãn tầng 3
    dc2 = DongCoApp(pipeline=_PipelineGia(_chuoi_squat(2)), bo_nhan_dang=_NhanDangGia([(0.5, "squat")]))
    kq = _chay(dc2, len(_chuoi_squat(2)))
    assert kq[-1].bai_khoa is None and kq[-1].bai_tap == "squat"
    assert kq[-1].so_rep["squat"] == 2 and kq[-1].bai_mo_hinh == "squat"


def test_luc_gia_khoa_bai_chay_app(tmp_path):
    """``chay_app --dong-co gia --khoa-bai pushup --khong-hien`` chạy được; nhật ký ghi rep pushup."""
    video = tmp_path / "clip_2_4s.mp4"
    _tao_video_gia(video, so_khung=60, fps=25.0)  # 2,4 s → lõi giả chốt 1 rep tại t = 2,0
    file_json = tmp_path / "phien.json"
    ma = chay_app.main([
        "--video", str(video), "--dong-co", "gia", "--bai-gia", "squat",
        "--khoa-bai", "pushup", "--khong-hien", "--nhat-ky", str(file_json),
    ])
    assert ma == 0
    du = json.loads(file_json.read_text(encoding="utf-8"))
    assert du["tong_rep"] == {"pushup": 1}
    assert du["su_kien_rep"][0]["bai_tap"] == "pushup"


def _kq_khoa(t: float, bai_mo_hinh: str | None, bai_khoa: str = "squat") -> KetQuaKhung:
    return KetQuaKhung(
        t=t, box=None, keypoints=None, bai_tap=bai_khoa, xac_suat={},
        so_rep={"squat": 0}, bai_khoa=bai_khoa, bai_mo_hinh=bai_mo_hinh,
    )


def test_bo_ve_canh_bao_lech_3s():
    """Nhãn tầng 3 khác bài khoá liên tục ≥ 3 s → cảnh báo; trước đó và khi hết lệch → không."""
    bo = BoVe()
    anh = np.zeros((240, 320, 3), np.uint8)
    for i in range(60):  # t = 0 … 2,36 s — chưa đủ 3 s
        kq = _kq_khoa(i / FPS, "lunge")
        assert bo.canh_bao(kq) is None, f"t={i / FPS}"
        bo.ve_khung(anh, kq)
    for i in range(60, 76):  # t = 2,4 … 3,0 s
        kq = _kq_khoa(i / FPS, "lunge")
        tb = bo.canh_bao(kq)
        if i / FPS >= 3.0:
            assert tb == "Mô hình thấy giống Lunge"
        else:
            assert tb is None, f"t={i / FPS}"
        bo.ve_khung(anh, kq)
    # mô hình trở về bài khoá → đặt lại, hết cảnh báo
    assert bo.canh_bao(_kq_khoa(3.2, "squat")) is None
    assert bo.canh_bao(_kq_khoa(3.4, "lunge")) is None  # chuỗi lệch đếm lại từ 3,4
    # khong_tap là ý kiến "không lệch" → cũng đặt lại
    assert bo.canh_bao(_kq_khoa(3.5, "khong_tap")) is None


def test_bo_ve_canh_bao_khung_thieu_y_kien_giu_trang_thai():
    """bai_mo_hinh None (tầng 3 chưa có cửa sổ) không đặt lại chuỗi lệch đang đếm."""
    bo = BoVe()
    assert bo.canh_bao(_kq_khoa(0.0, "lunge")) is None      # bắt đầu đếm lệch
    assert bo.canh_bao(_kq_khoa(2.9, None)) is None          # tầng 3 im: giữ trạng thái, chưa đủ 3 s
    assert bo.canh_bao(_kq_khoa(3.1, "lunge")) == "Mô hình thấy giống Lunge"  # vẫn liền mạch từ t=0
    assert bo.canh_bao(_kq_khoa(3.3, "lunge")) == "Mô hình thấy giống Lunge"


def test_luc_gia_khoa_bai_truc_tiep():
    """DongCoGia.khoa_bai (giao kèo chung) đổi nhãn hiển thị/rep — dùng bởi chay_app."""
    lg = DongCoGia(bai_tap="squat")
    lg.khoa_bai("pushup")
    kq = lg.xu_ly(np.zeros((120, 160, 3), np.uint8), 2.5)
    assert kq.bai_tap == "pushup" and kq.bai_khoa == "pushup" and kq.bai_mo_hinh == "squat"


def test_bo_ve_mo_khoa_tat_canh_bao_ngay():
    """Mở khoá khi đang cảnh báo → tắt ngay, kể cả khi bai_mo_hinh chưa có (None)."""
    from fitcoach.app.giao_dien import BoVe
    from fitcoach.app.giao_tiep import KetQuaKhung

    def kq(t, khoa, mo_hinh):
        return KetQuaKhung(t=t, box=None, keypoints=None, bai_tap=khoa or "squat", xac_suat={},
                           so_rep={}, bai_khoa=khoa, bai_mo_hinh=mo_hinh)

    bo_ve = BoVe()
    assert bo_ve.canh_bao(kq(0.0, "squat", "lunge")) is None
    assert bo_ve.canh_bao(kq(3.5, "squat", "lunge")) is not None
    assert bo_ve.canh_bao(kq(3.6, None, None)) is None
