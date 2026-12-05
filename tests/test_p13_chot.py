"""Test các quy tắc chọn đã đăng ký trước của P13 (scripts/pose/p13_chot.py), dữ liệu giả."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.pose.p13_chot import chon_p, chon_s, lap_chot, thuoc_do  # noqa: E402


def kq(squat, pushup, jj):
    return {"squat": {"mae_goc_hinh_hoc_mean": squat}, "pushup": {"mae_goc_hinh_hoc_mean": pushup},
            "jumpingjack": {"mae_goc_hinh_hoc_mean": jj}}


def test_thuoc_do_la_trung_binh_ba_lop():
    assert thuoc_do(kq(3, 6, 9)) == pytest.approx(6.0)


def test_chon_s_lay_s_nho_nhat_trong_nguong_2_phan_tram():
    val = {"ket_qua": {
        "N3_b1000_p0.5_s0": {"argmax": kq(12, 12, 12)},
        "N3_b2000_p0.5_s0": {"argmax": kq(10.1, 10.1, 10.1), "soft_0.5": kq(10.15, 10.15, 10.15)},
        "N3_b4000_p0.5_s0": {"argmax": kq(10, 10, 10)},
        "E1": {"argmax": kq(1, 1, 1)},  # không phải lượt dò S → bị bỏ qua
    }}
    ra = chon_s([val])
    assert ra["S"] == 2000  # 10,1 ≤ 10 × 1,02
    assert ra["bang"]["2000"]["giai_ma_tot_nhat"] == "argmax"


def test_chon_s_khong_nhan_s_vuot_nguong():
    val = {"ket_qua": {"N3_b1000_p0.5_s0": {"argmax": kq(10.3, 10.3, 10.3)},
                       "N3_b4000_p0.5_s0": {"argmax": kq(10, 10, 10)}}}
    assert chon_s([val])["S"] == 4000


def test_chon_p_thap_hon_thang_bang_nhau_giu_p_lon():
    val = {"ket_qua": {"a": {"argmax": kq(9, 9, 9)}, "b": {"argmax": kq(10, 10, 10), "soft_0.5": kq(8, 8, 8)}}}
    assert chon_p(val, {0.3: "a", 0.5: "b"})["p"] == 0.5
    val_bang = {"ket_qua": {"a": {"argmax": kq(9, 9, 9)}, "b": {"argmax": kq(9, 9, 9)}}}
    assert chon_p(val_bang, {0.3: "a", 0.5: "b"})["p"] == 0.5


def test_lap_chot_chon_theo_trung_binh_seed_va_n4_chi_soft():
    ket_qua, ckpt = {}, {}
    for nhanh in ("N0", "N1", "N2", "N3"):
        for s, (a, b) in enumerate([(10, 11), (12, 9)]):  # trung bình argmax 11, soft 10 → soft thắng
            ten = f"{nhanh}_s{s}"
            ket_qua[ten] = {"argmax": kq(a, a, a), "soft_0.5": kq(b, b, b)}
            ckpt[ten] = {"sha256": "a" * 64, "path": f"/x/{ten}"}
    ket_qua["E1"] = {"argmax": kq(1, 1, 1), "soft_0.25": kq(3, 3, 3), "soft_1.0": kq(2, 2, 2)}
    ckpt["E1"] = {"sha256": "b" * 64, "path": "/x/e1"}
    ra = lap_chot({"ket_qua": ket_qua, "ckpt": ckpt})
    assert ra["chon_giai_ma"]["N2"]["giai_ma_chon"] == "soft_0.5"
    assert ra["ckpt"]["N2_s1"]["giai_ma"] == ["argmax", "soft_0.5"]
    # N4 là "E1 + soft-argmax": argmax tốt hơn cũng không được chọn.
    assert ra["ckpt"]["E1"]["giai_ma"] == ["argmax", "soft_1.0"]


def test_lap_chot_bao_loi_khi_thieu_nhanh():
    with pytest.raises(ValueError, match="N1"):
        lap_chot({"ket_qua": {"N0_s0": {"argmax": kq(1, 1, 1)}, "E1": {"soft_1.0": kq(1, 1, 1)}},
                  "ckpt": {"N0_s0": {"sha256": "a", "path": "p"}, "E1": {"sha256": "b", "path": "q"}}})
