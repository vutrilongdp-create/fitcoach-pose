"""Test APP1_T03: chấm form từng rep (``fitcoach.app.cham_form``) + nối vào ``DongCoApp``.

Dữ liệu giả: khung xương 2D góc điều khiển trực tiếp (kiểu ``_khung_squat`` của
``tests/test_app_dong_co.py``). Ngưỡng so trực tiếp với hằng số ``NGUONG_FORM``
và file json đã commit — không cần dữ liệu thật.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "tests"))

from fitcoach.app.cham_form import NGUONG_FORM, TIEU_CHI, cham_rep, so_do_rep  # noqa: E402
from fitcoach.app.dong_co import DongCoApp  # noqa: E402

from test_app_dong_co import (  # noqa: E402
    FPS,
    _chay,
    _chuoi_squat,
    _khung_squat,
    _NhanDangGia,
    _PipelineGia,
)


def _khung_pushup(goc_khuyu: float, lech_hong: float = 0.0) -> np.ndarray:
    """Pushup 2D: vai (90/110, 50), khuỷu (90/110, 100), góc khuỷu điều khiển được;
    hông (100±lech_hong, 160) — lech_hong ≠ 0 = hông võng/nhô (góc vai–hông–cổ chân
    nhỏ đi); gối (100, 200), cổ chân (100, 240). Conf 0,9."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5, :2], k[6, :2] = (90.0, 50.0), (110.0, 50.0)
    k[7, :2], k[8, :2] = (90.0, 100.0), (110.0, 100.0)
    a = np.deg2rad(180.0 - goc_khuyu)
    for khuyu, co_tay, dx in ((7, 9, -1.0), (8, 10, 1.0)):
        k[co_tay, 0] = k[khuyu, 0] + dx * 50.0 * np.sin(a)
        k[co_tay, 1] = k[khuyu, 1] + 50.0 * np.cos(a)
    k[11, :2] = k[12, :2] = (100.0 + lech_hong, 160.0)
    k[13, :2] = k[14, :2] = (100.0, 200.0)
    k[15, :2] = k[16, :2] = (100.0, 240.0)
    for i in (0, 1, 2, 3, 4):
        k[i, :2] = (100.0, 30.0)
    return k


def _doan_squat(cac_goc: list[float]) -> np.ndarray:
    """Đoạn rep squat: chuỗi khung với góc gối (hai bên) cho trước."""
    return np.stack([_khung_squat(np.full(1, g)[0]) for g in cac_goc])


def test_rep_squat_du_duoi_100_diem():
    """Rep đủ sâu (70°) và đứng thẳng hẳn (175°) → 100 điểm, nhận xét rỗng."""
    nhan, nx, chi_so = cham_rep(_doan_squat([175.0, 70.0, 175.0]), "squat")
    assert nhan == 100
    assert nx == []
    assert set(chi_so) == {"goc_goi_min", "goc_goi_max"}
    assert abs(chi_so["goc_goi_min"] - 70.0) <= 0.5


def test_rep_squat_nong_bi_phat():
    """Chỉ xuống 140° (ngưỡng sau = 79,9) → trừ điểm, nhận xét 'Chưa xuống đủ sâu'."""
    nhan, nx, chi_so = cham_rep(_doan_squat([175.0, 140.0, 175.0]), "squat")
    thieu = 140.0 - NGUONG_FORM["squat"]["sau"]["nguong"]
    mong = int(round(100.0 - min(40.0, 40.0 * thieu / NGUONG_FORM["squat"]["sau"]["bien_do"])))
    assert nhan == mong < 100
    assert nx == ["Xuống chưa đủ sâu"]
    assert abs(chi_so["goc_goi_min"] - 140.0) <= 0.5


def test_khop_toan_conf_0_diem_none():
    """Toàn bộ khớp conf 0 → tiêu chí ROM > 50% NaN → không chấm được (None)."""
    kps = np.zeros((30, 17, 3))
    nhan, nx, chi_so = cham_rep(kps, "squat")
    assert nhan is None
    assert nx == ["Không đủ khớp để chấm"]
    assert chi_so == {}


def test_pushup_hong_vong_bi_nhan_xet_than_thang():
    """Hông võng (góc vai–hông–cổ chân ~144° < ngưỡng 155,2) → 'Thân chưa thẳng…';
    ROM khuỷu đủ (80°–175°) nên vẫn chấm được điểm."""
    doan = np.stack([_khung_pushup(g, lech_hong=-35.0) for g in (175.0, 80.0, 175.0)])
    nhan, nx, chi_so = cham_rep(doan, "pushup")
    assert nhan is not None and nhan < 100
    assert "Giữ thân thẳng, không võng hông" in nx
    assert chi_so["than_thang"] < NGUONG_FORM["pushup"]["than_thang"]["nguong"]
    # đối chứng: thân thẳng → không nhận xét thân
    doan_thang = np.stack([_khung_pushup(g) for g in (175.0, 80.0, 175.0)])
    nhan_thang, nx_thang, _ = cham_rep(doan_thang, "pushup")
    assert nhan_thang == 100 and nx_thang == []


def test_jump_cho_tay_chua_qua_dau():
    """jumpingjack dang/khep đủ nhưng tay dưới đầu → 'Tay chưa đưa qua đầu'."""
    T = 40
    ti_le = np.concatenate([np.linspace(0.2, 4.0, T // 2), np.linspace(4.0, 0.2, T - T // 2)])
    kps = _kps_jack_tay_thap(ti_le)
    nhan, nx, chi_so = cham_rep(kps, "jumpingjack")
    assert "Đưa tay cao qua đầu" in nx
    assert chi_so["tay_cao_max"] < NGUONG_FORM["jumpingjack"]["tay_cao"]["nguong"]
    assert nhan is not None and nhan < 100


def _kps_jack_tay_thap(ti_le: np.ndarray) -> np.ndarray:
    """Khung jumpingjack: chân dang theo ``ti_le``·rộng vai, TAY CỐ ĐỊNH dưới đầu."""
    rong_vai = 0.1
    T = ti_le.size
    k = np.zeros((T, 17, 3))
    k[:, :, 2] = 0.9
    k[:, 0, :2] = (0.5, 0.02)
    k[:, 5, :2], k[:, 6, :2] = (0.45, 0.25), (0.55, 0.25)
    k[:, 11, :2], k[:, 12, :2] = (0.47, 0.55), (0.53, 0.55)
    for t, r in enumerate(ti_le):
        d = 0.5 * r * rong_vai
        k[t, 15, :2] = (0.5 - d, 0.90)
        k[t, 16, :2] = (0.5 + d, 0.90)
    # cổ tay/khuỷu thẳng dọc thân dưới vai (y 0.50 > y đầu 0.02)
    k[:, 9, :2], k[:, 10, :2] = (0.43, 0.50), (0.57, 0.50)
    k[:, 7, :2], k[:, 8, :2] = (0.44, 0.38), (0.56, 0.38)
    k[:, 1, :2], k[:, 2, :2] = (0.48, 0.0), (0.52, 0.0)
    k[:, 3, :2], k[:, 4, :2] = (0.47, 0.02), (0.53, 0.02)
    k[:, 13, :2], k[:, 14, :2] = (0.48, 0.72), (0.52, 0.72)
    return k


def test_tay_qua_dau_khong_phat():
    """Cổ tay trên đầu (tay_cao ≥ ngưỡng) và dang/khep đủ → 100 điểm."""
    T = 40
    ti_le = np.concatenate([np.linspace(0.2, 4.0, T // 2), np.linspace(4.0, 0.2, T - T // 2)])
    kps = _kps_jack_tay_thap(ti_le)
    kps[:, 9, 1] = kps[:, 10, 1] = -0.10  # cổ tay cao hơn đầu (y âm trên đầu)
    nhan, nx, _ = cham_rep(kps, "jumpingjack")
    assert nhan == 100 and nx == []


def test_bai_la_valueerror_va_kiem_nguong():
    with pytest.raises(ValueError):
        cham_rep(_doan_squat([175.0, 70.0, 175.0]), "plank")
    with pytest.raises(ValueError):
        cham_rep(_doan_squat([175.0, 70.0, 175.0]), "khong_tap")


def test_nguong_form_khop_json():
    """Hằng số NGUONG_FORM khớp file json đã commit (làm tròn 0,1)."""
    duong = REPO_GOC / "reports" / "results" / "APP_nguong_form.json"
    assert duong.is_file()
    theo = json.loads(duong.read_text(encoding="utf-8"))["theo_bai"]
    for kind, cac_tc in NGUONG_FORM.items():
        for ma, q in cac_tc.items():
            if q.get("nguon") == "quy_uoc":
                continue  # ngưỡng do người dùng quy ước (vd squat.chan_rong), không lấy từ json
            qj = theo[kind][ma]
            for khoa in ("nguong", "bien_do", "p5", "p20", "p50", "p80", "p95"):
                assert abs(q[khoa] - qj[khoa]) <= 0.11, f"{kind}.{ma}.{khoa}"
            for khoa in ("so_rep", "so_clip", "it_du_lieu"):
                assert q[khoa] == qj[khoa], f"{kind}.{ma}.{khoa}"
    for kind, muc in theo.items():
        for ma, qj in muc.items():
            if isinstance(qj, dict) and "nguong" in qj:
                assert ma in NGUONG_FORM[kind], f"thiếu tiêu chí {kind}.{ma}"
    # đủ mọi tiêu chí của bảng phiếu
    for kind, cac_tc in TIEU_CHI.items():
        for ma, _, _, _ in cac_tc:
            assert ma in NGUONG_FORM[kind]


def test_dong_co_app_phat_rep_co_diem():
    """DongCoApp (pipeline + bộ nhận dạng giả) phát SuKienRep có diem khác None."""
    khop = _chuoi_squat(2)
    dc = DongCoApp(pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(0.5, "squat")]))
    kq = _chay(dc, len(khop))
    su_kien = [s for k in kq for s in k.rep_moi]
    assert len(su_kien) == 2
    for s in su_kien:
        assert s.diem is not None and isinstance(s.diem, int)
        assert 0 <= s.diem <= 100
        assert isinstance(s.nhan_xet, list) and isinstance(s.chi_so, dict)
        assert "goc_goi_min" in s.chi_so


# --- squat.chan_rong: hai chân rộng bằng hoặc hơn vai (người dùng thêm 2026-12-01) ---


def _doan_squat_chinh_dien(nua_rong_chan: float, nua_rong_vai: float = 30.0) -> np.ndarray:
    """Rep squat đủ sâu, nhìn chính diện: vai cách nhau 2×nua_rong_vai, cổ chân 2×nua_rong_chan."""
    doan = _doan_squat([175.0, 70.0, 175.0])
    for k in doan:
        k[5, 0], k[6, 0] = 100 - nua_rong_vai, 100 + nua_rong_vai
        # dời cả chân (hông, gối, cổ chân) cùng một khoảng → giữ nguyên góc gối
        for hong, goi, co_chan, x_dich in ((11, 13, 15, 100 - nua_rong_chan), (12, 14, 16, 100 + nua_rong_chan)):
            dx = x_dich - k[co_chan, 0]
            for j in (hong, goi, co_chan):
                k[j, 0] += dx
    return doan


def test_squat_chan_hep_bi_nhac():
    """Cổ chân cách 30 px, vai 60 px (tỉ lệ 0,5) → nhắc 'Hai chân hẹp hơn vai', trừ tối đa 40."""
    diem, nx, chi_so = cham_rep(_doan_squat_chinh_dien(15.0), "squat")
    assert abs(chi_so["ti_le_chan_vai"] - 0.5) < 1e-6
    q = NGUONG_FORM["squat"]["chan_rong"]
    mong = int(round(100 - min(40.0, 40.0 * (q["nguong"] - 0.5) / q["bien_do"])))
    assert diem == mong
    assert any("rộng bằng vai" in x for x in nx)


def test_squat_chan_rong_bang_vai_dat():
    """Cổ chân rộng hơn vai (70 px so với 60 px) → không bị nhắc, 100 điểm."""
    diem, nx, chi_so = cham_rep(_doan_squat_chinh_dien(35.0), "squat")
    assert chi_so["ti_le_chan_vai"] > 1.0
    assert diem == 100 and nx == []


def test_squat_quay_ngang_bo_qua_do_rong_chan():
    """Quay ngang: hai vai gần chồng nhau (bề ngang vai / thân < 0,40) → không đo, không phạt."""
    doan = _doan_squat_chinh_dien(2.0, nua_rong_vai=3.0)
    diem, nx, chi_so = cham_rep(doan, "squat")
    assert "ti_le_chan_vai" not in chi_so
    assert diem == 100 and nx == []


def test_lunge_khong_cham_do_rong_chan():
    """Tiêu chí chân rộng chỉ cho squat — lunge vốn đứng chân trước chân sau."""
    _, nx, chi_so = cham_rep(_doan_squat_chinh_dien(15.0), "lunge")
    assert "ti_le_chan_vai" not in chi_so
    assert not any("rộng bằng vai" in x for x in nx)
