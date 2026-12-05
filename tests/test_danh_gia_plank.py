"""Test phần đọc nhãn và chấm điểm của scripts/seq/danh_gia_plank.py (không cần video/model)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import danh_gia_plank as dg  # noqa: E402


def _ghi(tmp_path: Path, dong: list[str]) -> Path:
    p = tmp_path / "nhan.csv"
    p.write_text("file,nguon,ma_nguoi,goc_quay,nhan,bat_dau_s,ket_thuc_s,ghi_chu\n" + "\n".join(dong) + "\n",
                 encoding="utf-8")
    return p


def test_doc_nhan_gom_doan_va_cuoi(tmp_path):
    p = _ghi(tmp_path, [
        "a.mp4,pexels,P1,ngang,plank,1,cuoi,",
        "a.mp4,pexels,P1,ngang,bo_qua,5,6,",
        "b.mp4,ca_nhan,,ngang,am_tinh,,,",
    ])
    n = dg.doc_nhan(p)
    assert n["a.mp4"]["doan"] == [("plank", 1.0, float("inf")), ("bo_qua", 5.0, 6.0)]
    assert n["b.mp4"]["doan"] == []


@pytest.mark.parametrize("dong", ["a.mp4,pexels,P1,ngang,giu,0,1,", "a.mp4,pexels,P1,ngang,plank,3,2,"])
def test_doc_nhan_bao_loi(tmp_path, dong):
    with pytest.raises(ValueError):
        dg.doc_nhan(_ghi(tmp_path, [dong]))


def test_mat_na_bo_qua_thang_plank():
    t = np.arange(10) * 0.5  # 0..4.5 s
    that, bo = dg.mat_na_nhan(t, [("plank", 1.0, float("inf")), ("bo_qua", 3.0, 4.0)])
    assert that.tolist() == [False, False, True, True, True, True, False, False, True, True]
    assert bo.tolist() == [False] * 6 + [True, True] + [False] * 2


def test_cham_clip_dem_dung_nham_sot_va_tre():
    t = np.arange(10) * 0.1
    that = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    du = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0], bool)
    bo = np.zeros(10, bool)
    kq = dg.cham_clip(t, du, that, bo)
    assert kq["giay_that"] == pytest.approx(0.6)
    assert kq["giay_du_doan"] == pytest.approx(0.5)
    assert kq["giay_dung"] == pytest.approx(0.4)
    assert kq["giay_bao_nham"] == pytest.approx(0.1)
    assert kq["giay_bo_sot"] == pytest.approx(0.2)
    assert kq["sai_so_giay"] == pytest.approx(-0.1)
    assert kq["tre_bat_dau_s"] == pytest.approx(0.2)


def test_cham_clip_bo_qua_khong_tinh():
    t = np.arange(4) * 0.1
    du = np.ones(4, bool)
    that = np.zeros(4, bool)
    bo = np.array([0, 1, 1, 0], bool)
    kq = dg.cham_clip(t, du, that, bo)
    assert kq["so_khung_cham"] == 2
    assert kq["giay_bao_nham"] == pytest.approx(0.2)


def test_tong_hop_f1():
    cac = [
        {"giay_that": 10.0, "giay_du_doan": 8.0, "giay_dung": 8.0, "giay_bao_nham": 0.0,
         "giay_bo_sot": 2.0, "sai_so_giay": -2.0},
        {"giay_that": 0.0, "giay_du_doan": 2.0, "giay_dung": 0.0, "giay_bao_nham": 2.0,
         "giay_bo_sot": 0.0, "sai_so_giay": 2.0},
    ]
    kq = dg.tong_hop(cac, lambda c: True)
    assert kq["do_chinh_xac_khung"] == pytest.approx(0.8)
    assert kq["do_phu_khung"] == pytest.approx(0.8)
    assert kq["f1_khung"] == pytest.approx(0.8)
    assert kq["sai_so_tuyet_doi_trung_vi_s"] == pytest.approx(2.0)  # chỉ clip có giay_that > 0
    assert dg.tong_hop(cac, lambda c: False) == {"so_clip": 0}
