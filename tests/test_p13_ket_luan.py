"""Test luật chấm K1–K5 của P13 (scripts/pose/p13_ket_luan.py) bằng số giả."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.pose.p13_ket_luan import bang_nhanh, cham  # noqa: E402


def kq(squat, pushup, jj, ngang, khuyu):
    return {"squat": {"mae_goc_hinh_hoc_mean": squat}, "jumpingjack": {"mae_goc_hinh_hoc_mean": jj},
            "pushup": {"mae_goc_hinh_hoc_mean": pushup, "G1 hướng người": {"[60,90]": {"mae_goc_hinh_hoc_mean": ngang}},
                       "mae_goc_hinh_hoc_nhom": {"elbow": khuyu}}}


def du_lieu(so_nhanh):
    ket_qua = {"E1": {"argmax": kq(20, 30, 10, 40, 40), "soft_0.5": kq(19, 29, 9.5, 39, 39)}}
    for nhanh, (sq, pu, jj, ng, kh) in so_nhanh.items():
        for s, nhieu in enumerate((-0.1, 0.0, 0.1)):
            ket_qua[f"{nhanh}_s{s}"] = {"soft_0.25": kq(sq + nhieu, pu, jj, ng + nhieu, kh + nhieu)}
    chon = {n: {"giai_ma_chon": "soft_0.25"} for n in so_nhanh} | {"N4": {"giai_ma_chon": "soft_0.5"}}
    return {"ket_qua": ket_qua, "chot_tren_val": {"chon_giai_ma": chon}}


def test_cham_k1_den_k5_va_chon_app():
    test = du_lieu({"N0": (20, 29, 10, 38, 38), "N1": (16, 22, 8, 28, 30),
                    "N2": (20, 28, 10, 33, 38), "N3": (15, 20, 8, 25, 30)})
    kl = cham(bang_nhanh(test))
    assert kl["K1"]["dat"]                                   # 25 ≤ 0,75 × 40
    assert kl["K3"]["ket_luan"] == "phần chính đến từ dữ liệu Penn"  # giảm N1 = 10 ≥ 0,7 × 13
    assert kl["K4"]["ket_luan"].startswith("N1")
    assert kl["K5"]["dat"]                                   # (20 − 19,17)/20 ≈ 4% ≥ 3%
    assert kl["chon_app"]["nhanh"] == "N3"                   # N1 kém N3 hơn 1 độ lệch chuẩn


def test_chon_app_nhanh_don_gian_khi_chenh_nho_hon_do_lech_chuan():
    test = du_lieu({"N0": (20, 29, 10, 38, 38), "N1": (15.05, 20, 8, 28, 30),
                    "N2": (20, 28, 10, 33, 38), "N3": (15, 20, 8, 25, 30)})
    assert cham(bang_nhanh(test))["chon_app"]["nhanh"] == "N1"


def test_k2_loai_nhanh_lam_hong_squat():
    test = du_lieu({"N0": (20, 29, 10, 38, 38), "N1": (16, 22, 8, 28, 30),
                    "N2": (20, 28, 10, 33, 38), "N3": (22, 18, 8, 25, 30)})
    kl = cham(bang_nhanh(test))
    assert not kl["K2"]["N3"]["dat"]
    assert kl["chon_app"]["nhanh"] == "N1"
