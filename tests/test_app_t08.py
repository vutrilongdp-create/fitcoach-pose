"""Test APP_T08: tách thời gian tầng 1/tầng 2, độ bao phủ dữ liệu của điểm, script đánh giá đầu–cuối."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "tests"))

from fitcoach.app.cham_form import cham_rep, cham_rep_day_du  # noqa: E402
from fitcoach.app.dong_co import BoDemTrucTuyen, DongCoApp  # noqa: E402
from fitcoach.app.giao_tiep import SuKienRep  # noqa: E402
from fitcoach.pose.tracker import PosePipeline  # noqa: E402

from test_app_cham_form import _doan_squat, _doan_squat_chinh_dien  # noqa: E402
from test_app_dong_co import FPS, _chay, _chuoi_squat, _NhanDangGia, _PipelineGia  # noqa: E402
from test_pose_app import DetectorGia, ModelArgmaxGia  # noqa: E402


def _nap_script():
    duong = REPO_GOC / "scripts" / "app" / "danh_gia_dau_cuoi.py"
    spec = importlib.util.spec_from_file_location("danh_gia_dau_cuoi", duong)
    mo_dun = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mo_dun)
    return mo_dun


# --- 1. tách thời gian tầng 1 / tầng 2 ------------------------------------------------


class _DetectorRong:
    def detect(self, anh):
        return np.zeros((0, 5))


def test_pipeline_bao_thoi_gian_tang1_tang2():
    pl = PosePipeline(DetectorGia(), ModelArgmaxGia())
    pl.process(np.zeros((64, 64, 3), np.uint8), 0.0)
    assert set(pl.thoi_gian_ms_cuoi) == {"tang1", "tang2"}
    assert all(v >= 0 for v in pl.thoi_gian_ms_cuoi.values())


def test_pipeline_khong_thay_nguoi_tang2_bang_0():
    pl = PosePipeline(_DetectorRong(), ModelArgmaxGia())
    assert pl.process(np.zeros((64, 64, 3), np.uint8), 0.0)["keypoints"] is None
    assert pl.thoi_gian_ms_cuoi["tang2"] == 0.0


class _PipelineCoThoiGian(_PipelineGia):
    def process(self, frame, t):
        self.thoi_gian_ms_cuoi = {"tang1": 4.0, "tang2": 6.0}
        return super().process(frame, t)


def test_dong_co_them_khoa_tang1_tang2_khi_pipeline_bao():
    khop = _chuoi_squat(1)
    dc = DongCoApp(pipeline=_PipelineCoThoiGian(khop), bo_nhan_dang=_NhanDangGia([(0.0, "squat")]))
    kq = _chay(dc, 5)
    assert set(kq[-1].thoi_gian_ms) == {"tang12", "tang3", "dem", "tong", "tang1", "tang2"}
    assert kq[-1].thoi_gian_ms["tang1"] == 4.0 and kq[-1].thoi_gian_ms["tang2"] == 6.0


# --- 2. độ bao phủ dữ liệu -----------------------------------------------------------


def test_bao_phu_du_du_lieu_bang_1():
    diem, _, _, bao_phu = cham_rep_day_du(_doan_squat_chinh_dien(35.0), "squat")
    assert diem == 100 and bao_phu == pytest.approx(1.0)


def test_bao_phu_quay_ngang_mat_tieu_chi_chan_rong():
    # 3 tiêu chí squat, độ rộng chân không đo được khi quay ngang → 2/3.
    _, _, _, bao_phu = cham_rep_day_du(_doan_squat_chinh_dien(2.0, nua_rong_vai=3.0), "squat")
    assert bao_phu == pytest.approx(2 / 3)


def test_bao_phu_thieu_khop_diem_none_van_tra():
    doan = _doan_squat([175.0, 70.0, 175.0] * 3)
    doan[:, :, 2] = 0.0
    diem, nx, _, bao_phu = cham_rep_day_du(doan, "squat")
    assert diem is None and nx == ["Không đủ khớp để chấm"]
    assert bao_phu == 0.0


def test_cham_rep_giu_giao_keo_3_phan_tu():
    ra = cham_rep(_doan_squat([175.0, 70.0, 175.0]), "squat")
    assert len(ra) == 3


def test_su_kien_rep_mang_bao_phu():
    b = BoDemTrucTuyen()
    su_kien = []
    for i, k in enumerate(_chuoi_squat(3)):
        su_kien += b.them(k, i / FPS, "squat")
    assert len(su_kien) == 3
    assert all(s.bao_phu is not None and 0.0 <= s.bao_phu <= 1.0 for s in su_kien)
    assert SuKienRep("squat", 1, 0.0, 1.0).bao_phu is None  # mặc định cho code cũ


def test_web_gui_bao_phu():
    from fitcoach.web.may_chu import _chuyen_rep

    assert _chuyen_rep(SuKienRep("squat", 1, 0.0, 1.0, diem=90, bao_phu=0.6667))["bao_phu"] == 0.67
    assert _chuyen_rep(SuKienRep("squat", 1, 0.0, 1.0))["bao_phu"] is None


# --- 3. script đánh giá đầu–cuối -----------------------------------------------------


def test_doc_nhan_csv(tmp_path):
    dg = _nap_script()
    f = tmp_path / "nhan.csv"
    f.write_text(
        "file,bai_tap,so_rep_that,goc_quay,t_bat_dau_s,ghi_chu\n"
        "#bo_qua.mp4,squat,3,cheo,,\n"
        "a.mp4,squat,12,cheo,1.5,\n"
        "b.mp4,squat+lunge,10+8,ngang,2.0+31.0,đổi bài\n"
        "c.mp4,pushup,7,,,\n",
        encoding="utf-8",
    )
    cac = dg.doc_nhan(f)
    assert [c["file"] for c in cac] == ["a.mp4", "b.mp4", "c.mp4"]
    assert cac[1]["doan"] == [
        {"bai": "squat", "so_rep": 10, "t_bat_dau": 2.0},
        {"bai": "lunge", "so_rep": 8, "t_bat_dau": 31.0},
    ]
    assert cac[2]["goc_quay"] == "khong_ro" and cac[2]["doan"][0]["t_bat_dau"] is None


@pytest.mark.parametrize("dong", ["a.mp4,squat+lunge,10,cheo,,", "a.mp4,plank,5,cheo,,"])
def test_doc_nhan_bao_loi(tmp_path, dong):
    dg = _nap_script()
    f = tmp_path / "nhan.csv"
    f.write_text("file,bai_tap,so_rep_that,goc_quay,t_bat_dau_s,ghi_chu\n" + dong + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        dg.doc_nhan(f)


def _khung(n):
    anh = np.zeros((240, 200, 3), np.uint8)
    return [(i / FPS, anh) for i in range(n)]


def test_danh_gia_clip_tu_dong_va_khoa():
    dg = _nap_script()
    khop = _chuoi_squat(5)
    pl = _PipelineGia(khop)
    dc = DongCoApp(pipeline=pl, bo_nhan_dang=_NhanDangGia([(1.5, "squat")]))
    doan = [{"bai": "squat", "so_rep": 5, "t_bat_dau": 1.0}]

    tu_dong = dg.danh_gia_clip(dc, _khung(len(khop)), doan, "tu_dong")
    assert tu_dong["so_rep_dem"]["squat"] == 5 and tu_dong["sai_so"] == 0
    tre = tu_dong["tre_nhan_bai_s"][0]
    # bước tầng 3 giả rơi vào lưới khung 0,04 s → 0,56 s
    assert tre["tre_s"] == pytest.approx(0.5, abs=0.1) and tre["uoc_luong"] is False

    pl.i = 0  # tua lại pipeline giả cho lượt khoá
    khoa = dg.danh_gia_clip(dc, _khung(len(khop)), doan, "khoa")
    assert khoa["so_rep_dem"]["squat"] == 5 and khoa["sai_so"] == 0
    assert dc.bai_khoa == "squat"
    assert {"tang12", "tong"} <= set(khoa["thoi_gian_ms"]) and khoa["fps_xu_ly"] > 0


def test_danh_gia_clip_dem_sai_bai_va_tong_hop():
    dg = _nap_script()
    khop = _chuoi_squat(4)
    dc = DongCoApp(pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(0.5, "lunge")]))
    doan = [{"bai": "squat", "so_rep": 4, "t_bat_dau": None}]
    r = dg.danh_gia_clip(dc, _khung(len(khop)), doan, "tu_dong")
    # tầng 3 nhận nhầm lunge: 4 rep thiếu ở squat + 4 rep sang bài không có trong clip
    assert r["rep_sai_bai"] == 4 and r["sai_so"] == 8
    assert r["tre_nhan_bai_s"][0]["tre_s"] is None
    th = dg.tong_hop([{"file": "x", "goc_quay": "cheo", "doan": doan, "tu_dong": r}], "tu_dong")
    assert th["tat_ca"]["mae_rep"] == 8.0 and th["tat_ca"]["obo"] == 0.0
    assert th["tat_ca"]["so_doan_khong_nhan_ra_bai"] == 1
    assert th["theo_goc_quay"]["cheo"]["so_clip"] == 1
