r"""P13 — chấm các tiêu chí đặt trước K1–K5 và chọn cấu hình cho app, hoàn toàn bằng code.

Đầu vào: ``reports/results/P13_tinh_chinh_2x2.json`` (lượt test duy nhất). Đầu ra:
``reports/results/P13_ket_luan.json`` và bảng in ra màn hình.

Mọi cách hiểu chỗ ``reports/tasks/P13.md`` viết chưa đủ chặt được cố định trong script này TRƯỚC khi đọc số test
(xem các hằng số và chú thích bên dưới):

- Mỗi nhánh N0–N3 dùng cách giải mã đã chốt trên val (``chot_tren_val.chon_giai_ma``); E1 dùng argmax;
  N4 = E1 với tau đã chốt.
- "MAE trung bình 3 lớp" của một lượt = trung bình MAE 3 lớp của lượt đó; trung bình/độ lệch chuẩn tính qua 3 seed
  (độ lệch chuẩn mẫu, ddof = 1).
- "Hiệu > 2 lần độ lệch chuẩn" khi so hai nhánh có seed (K4, luật chọn app) dùng độ lệch chuẩn LỚN HƠN của hai
  nhánh (cách khắt khe hơn). E1/N4 là một checkpoint cố định nên chỉ có độ lệch chuẩn của nhánh kia.
- K1 và K3 dùng độ lệch chuẩn của N3 như P13.md ghi.
- Luật chọn app: xếp các nhánh đạt K2 theo MAE 3 lớp; đi theo thứ tự đơn giản N0 < N2 < N1 < N3, lấy nhánh
  ĐƠN GIẢN NHẤT có MAE chênh với nhánh tốt nhất < 1 độ lệch chuẩn (lớn hơn của hai nhánh).

Cách chạy:
    python -X utf8 scripts/pose/p13_ket_luan.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
KET_QUA = REPO / "reports" / "results"
CAC_LOP = ("squat", "pushup", "jumpingjack")
MAE = "mae_goc_hinh_hoc_mean"
G1 = "G1 hướng người"
NGANG = "[60,90]"
CAC_NHANH = ("N0", "N1", "N2", "N3")
THU_TU_DON_GIAN = ("N0", "N2", "N1", "N3")
SEEDS = (0, 1, 2)


def _tk(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"trung_binh": float(x.mean()), "do_lech_chuan": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "tung_seed": [float(v) for v in x]}


def chi_so(kq_mot_cach: dict) -> dict:
    """Các con số dùng cho K1–K5 của một (checkpoint, cách giải mã)."""
    return {
        "squat": kq_mot_cach["squat"][MAE],
        "pushup": kq_mot_cach["pushup"][MAE],
        "jumpingjack": kq_mot_cach["jumpingjack"][MAE],
        "tb_3_lop": float(np.mean([kq_mot_cach[lop][MAE] for lop in CAC_LOP])),
        "pushup_ngang": kq_mot_cach["pushup"][G1][NGANG][MAE],
        "pushup_khuyu": kq_mot_cach["pushup"]["mae_goc_hinh_hoc_nhom"]["elbow"],
    }


def bang_nhanh(test: dict) -> dict:
    ket_qua, chon = test["ket_qua"], test["chot_tren_val"]["chon_giai_ma"]
    bang = {}
    for nhanh in CAC_NHANH:
        gm = chon[nhanh]["giai_ma_chon"]
        cac = [chi_so(ket_qua[f"{nhanh}_s{s}"][gm]) for s in SEEDS]
        bang[nhanh] = {"giai_ma": gm, **{k: _tk([c[k] for c in cac]) for k in cac[0]}}
    for ten, gm in (("E1", "argmax"), ("N4", chon["N4"]["giai_ma_chon"])):
        c = chi_so(ket_qua["E1"][gm])
        bang[ten] = {"giai_ma": gm, **{k: _tk([v]) for k, v in c.items()}}
    return bang


def tb(bang, nhanh, k):
    return bang[nhanh][k]["trung_binh"]


def sd(bang, nhanh, k):
    return bang[nhanh][k]["do_lech_chuan"]


def cham(bang: dict) -> dict:
    e1_ngang, n3_ngang, sd_n3 = tb(bang, "E1", "pushup_ngang"), tb(bang, "N3", "pushup_ngang"), sd(bang, "N3", "pushup_ngang")
    giam_tuong_doi = (e1_ngang - n3_ngang) / e1_ngang
    k1 = {"E1": e1_ngang, "N3": n3_ngang, "sd_N3": sd_n3, "giam_tuong_doi": giam_tuong_doi,
          "dat_25pt": giam_tuong_doi >= 0.25, "dat_2sd": (e1_ngang - n3_ngang) > 2 * sd_n3}
    k1["dat"] = k1["dat_25pt"] and k1["dat_2sd"]

    k2 = {}
    for nhanh in (*CAC_NHANH, "N4"):
        ti_le = {lop: tb(bang, nhanh, lop) / tb(bang, "E1", lop) - 1 for lop in ("squat", "jumpingjack")}
        k2[nhanh] = {"tang_tuong_doi": ti_le, "dat": all(v <= 0.05 for v in ti_le.values())}

    giam = {n: tb(bang, "N0", "pushup_ngang") - tb(bang, n, "pushup_ngang") for n in ("N1", "N2", "N3")}
    co_nghia = giam["N3"] > 2 * sd_n3
    tu_penn, tu_xoay = giam["N1"] >= 0.7 * giam["N3"], giam["N2"] >= 0.7 * giam["N3"]
    if not co_nghia:
        kl3 = "không tách được, nhiễu"
    elif tu_penn and tu_xoay:
        kl3 = "mỗi yếu tố đều gần đủ"
    elif tu_penn:
        kl3 = "phần chính đến từ dữ liệu Penn"
    elif tu_xoay:
        kl3 = "phần chính đến từ phép xoay"
    else:
        kl3 = "cần cả hai (bổ trợ nhau)"
    k3 = {"giam": giam, "nguong_0_7_giam_N3": 0.7 * giam["N3"], "co_nghia": co_nghia, "ket_luan": kl3}

    h4 = tb(bang, "N2", "pushup_khuyu") - tb(bang, "N1", "pushup_khuyu")  # dương = N1 thấp hơn
    sd4 = max(sd(bang, "N1", "pushup_khuyu"), sd(bang, "N2", "pushup_khuyu"))
    if abs(h4) >= 3 and abs(h4) > 2 * sd4:
        kl4 = "N1 (dữ liệu Penn) sửa khuỷu" if h4 > 0 else "N2 (phép xoay) sửa khuỷu"
    else:
        kl4 = "không nhánh nào hơn rõ"
    k4 = {"N1": tb(bang, "N1", "pushup_khuyu"), "N2": tb(bang, "N2", "pushup_khuyu"), "hieu_N2_tru_N1": h4,
          "sd_lon_hon": sd4, "ket_luan": kl4, "khop_gia_thuyet": kl4.startswith("N1")}

    e1_tb, n4_tb = tb(bang, "E1", "tb_3_lop"), tb(bang, "N4", "tb_3_lop")
    k5 = {"E1_argmax": e1_tb, "N4": n4_tb, "giam_tuong_doi": (e1_tb - n4_tb) / e1_tb}
    k5["dat"] = k5["giam_tuong_doi"] >= 0.03

    dat_k2 = [n for n in CAC_NHANH if k2[n]["dat"]]
    app = None
    if dat_k2:
        tot = min(dat_k2, key=lambda n: tb(bang, n, "tb_3_lop"))
        for n in THU_TU_DON_GIAN:
            if n in dat_k2 and (tb(bang, n, "tb_3_lop") - tb(bang, tot, "tb_3_lop")
                                < max(sd(bang, n, "tb_3_lop"), sd(bang, tot, "tb_3_lop")) or n == tot):
                app = {"nhanh": n, "giai_ma": bang[n]["giai_ma"], "nhanh_tot_nhat": tot}
                break
    return {"K1": k1, "K2": k2, "K3": k3, "K4": k4, "K5": k5, "chon_app": app}


def lech_co_huong(test: dict) -> dict:
    """Mô tả thêm (thêm SAU khi đọc test, không tham gia K1–K5): sai số có dấu trung bình qua seed và PCK."""
    ket_qua, chon = test["ket_qua"], test["chot_tren_val"]["chon_giai_ma"]
    nhom = {"E1": (["E1"], "argmax")} | {n: ([f"{n}_s{s}" for s in SEEDS], chon[n]["giai_ma_chon"]) for n in CAC_NHANH}
    ra = {}
    for nhanh, (cac_ten, gm) in nhom.items():
        ra[nhanh] = {}
        for lop in CAC_LOP:
            cac = [ket_qua[t][gm][lop] for t in cac_ten]
            ra[nhanh][lop] = {"pck_mean": float(np.mean([c["pck_mean"] for c in cac])),
                              "lech_co_huong": {g: float(np.mean([c["lệch có hướng"][g]["trung_binh"] for c in cac]))
                                                for g in cac[0]["lệch có hướng"]}}
    return ra


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", type=Path, default=KET_QUA / "P13_tinh_chinh_2x2.json")
    ap.add_argument("--out", type=Path, default=KET_QUA / "P13_ket_luan.json")
    args = ap.parse_args(argv)
    test = json.loads(args.test.read_text(encoding="utf-8"))
    bang = bang_nhanh(test)
    ket_luan = cham(bang)
    print(f"{'Nhánh':<6}{'giải mã':<11}" + "".join(f"{k:>15}" for k in bang["E1"] if k != "giai_ma"))
    for nhanh, v in bang.items():
        print(f"{nhanh:<6}{v['giai_ma']:<11}" + "".join(
            f"{v[k]['trung_binh']:>9.2f} ±{v[k]['do_lech_chuan']:<4.2f}" for k in v if k != "giai_ma"))
    print(json.dumps(ket_luan, ensure_ascii=False, indent=2))
    args.out.write_text(json.dumps({"nguon": str(args.test.relative_to(REPO) if args.test.is_relative_to(REPO) else args.test),
                                    "kiem_tra_cheo_e1": test.get("kiem_tra_cheo_e1"),
                                    "bang": bang, **ket_luan, "mo_ta_them_lech_co_huong": lech_co_huong(test)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
