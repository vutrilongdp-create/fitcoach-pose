r"""P13 — áp các quy tắc chọn ĐÃ ĐĂNG KÝ TRƯỚC (reports/tasks/P13.md) lên số val, ghi file chốt cho lượt test.

Vì sao có script này: notebook Kaggle chạy liền một mạch (train → val → chốt → test), nên lựa chọn phải do
code làm theo quy tắc cố định, không do người nhìn số rồi chọn. File chốt ghi lại cả bảng số dùng để chọn.

Thước đo chọn (mọi bước): trung bình MAE góc hình học của 3 lớp trên val (biến thể goc).

- ``chon_s``: S nhỏ nhất có thước đo (cách giải mã tốt nhất) không tệ hơn S tốt nhất quá 2%.
- ``chon_p``: so N3 seed 0 ở các p, lấy p có thước đo thấp nhất (bằng nhau → p lớn hơn, đã chạy trước).
- ``lap_chot``: mỗi nhánh N0–N3 chọn cách giải mã có thước đo trung bình qua các seed thấp nhất;
  N4 = E1 với soft-argmax có tau tốt nhất trên val. Test đo cả argmax lẫn cách đã chọn.

Cách chạy (sau khi đã có JSON val):
    python -X utf8 scripts/pose/p13_chot.py --val reports/results/P13_val_day_du.json \
        --val-p reports/results/P13_val_chon_p.json --out reports/results/P13_chot_tren_val.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CAC_LOP = ("squat", "pushup", "jumpingjack")
MAE = "mae_goc_hinh_hoc_mean"
NGUONG_S = 0.02  # S nhỏ hơn được chấp nhận nếu tệ hơn S tốt nhất không quá 2%


def thuoc_do(ket_qua_mot_cach: dict) -> float:
    """Trung bình MAE của 3 lớp — mỗi lớp nặng như nhau dù số khung khác nhau."""
    return sum(float(ket_qua_mot_cach[lop][MAE]) for lop in CAC_LOP) / len(CAC_LOP)


def tot_nhat(ket_qua_ckpt: dict, chi_soft: bool = False) -> tuple[str, float]:
    """Cách giải mã có thước đo thấp nhất của một checkpoint; trả (tên, thước đo)."""
    ung_vien = {gm: thuoc_do(kq) for gm, kq in ket_qua_ckpt.items() if not chi_soft or gm.startswith("soft_")}
    if not ung_vien:
        raise ValueError("Không có cách giải mã nào để chọn.")
    gm = min(sorted(ung_vien), key=lambda g: ung_vien[g])
    return gm, ung_vien[gm]


def chon_s(cac_val: list[dict], mau_ten=r"N3_b(\d+)_p0\.5_s0") -> dict:
    """Quy tắc chọn số bước S từ các JSON val của lượt dò S (N3 seed 0, p = 0,5)."""
    bang = {}
    for val in cac_val:
        for ten, kq in val["ket_qua"].items():
            khop = re.fullmatch(mau_ten, ten)
            if khop:
                gm, so = tot_nhat(kq)
                bang[int(khop.group(1))] = {"giai_ma_tot_nhat": gm, "thuoc_do": so}
    if not bang:
        raise ValueError("Không thấy lượt dò S nào trong JSON val.")
    tot = min(v["thuoc_do"] for v in bang.values())
    dat = [s for s, v in sorted(bang.items()) if v["thuoc_do"] <= tot * (1 + NGUONG_S)]
    return {"S": dat[0], "nguong": NGUONG_S, "thuoc_do_tot_nhat": tot,
            "bang": {str(s): v for s, v in sorted(bang.items())}}


def chon_p(val: dict, ten_theo_p: dict[float, str]) -> dict:
    """Quy tắc chọn p_xoay_90: N3 seed 0 ở từng p, p có thước đo thấp nhất thắng."""
    bang = {}
    for p, ten in ten_theo_p.items():
        gm, so = tot_nhat(val["ket_qua"][ten])
        bang[p] = {"ten": ten, "giai_ma_tot_nhat": gm, "thuoc_do": so}
    # Bằng nhau tuyệt đối → giữ p lớn hơn (0,5 là giá trị chạy trước ở lượt dò S).
    p_chon = min(sorted(bang, reverse=True), key=lambda p: bang[p]["thuoc_do"])
    return {"p": p_chon, "bang": {f"{p:g}": v for p, v in sorted(bang.items())}}


def lap_chot(val: dict, cac_nhanh=("N0", "N1", "N2", "N3")) -> dict:
    """Chọn cách giải mã cho từng nhánh (trung bình qua seed) và tau cho N4; dựng mục ckpt của file chốt."""
    ket_qua, thong_tin = val["ket_qua"], val["ckpt"]
    ckpt, bang = {}, {}
    for nhanh in cac_nhanh:
        cac_ten = sorted(t for t in ket_qua if re.fullmatch(rf"{nhanh}_s\d+", t))
        if not cac_ten:
            raise ValueError(f"JSON val thiếu nhánh {nhanh}.")
        chung = set.intersection(*(set(ket_qua[t]) for t in cac_ten))
        trung_binh = {gm: sum(thuoc_do(ket_qua[t][gm]) for t in cac_ten) / len(cac_ten) for gm in chung}
        gm = min(sorted(trung_binh), key=lambda g: trung_binh[g])
        bang[nhanh] = {"seeds": cac_ten, "thuoc_do_trung_binh_seed": trung_binh, "giai_ma_chon": gm}
        for t in cac_ten:
            ckpt[t] = {"sha256": thong_tin[t]["sha256"], "path": thong_tin[t]["path"],
                       "giai_ma": list(dict.fromkeys(["argmax", gm]))}
    tau_n4, so_n4 = tot_nhat(ket_qua["E1"], chi_soft=True)
    bang["N4"] = {"giai_ma_chon": tau_n4, "thuoc_do": so_n4,
                  "E1_argmax": thuoc_do(ket_qua["E1"]["argmax"])}
    ckpt["E1"] = {"sha256": thong_tin["E1"]["sha256"], "path": thong_tin["E1"]["path"],
                  "giai_ma": ["argmax", tau_n4]}
    return {"ckpt": ckpt, "chon_giai_ma": bang}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", type=Path, required=True, help="JSON val của 12 lượt cuối + E1")
    ap.add_argument("--val-p", type=Path, required=True, help="JSON val của lượt chọn p")
    ap.add_argument("--val-s", type=Path, action="append", default=[], help="JSON val của lượt dò S (lặp được)")
    ap.add_argument("--p-ten", action="append", required=True, metavar="P=TEN", help="vd 0.3=N3p0.3_s0")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    doc = lambda p: json.loads(p.read_text(encoding="utf-8"))
    ten_theo_p = {float(a.split("=", 1)[0]): a.split("=", 1)[1] for a in args.p_ten}
    chot = {
        "quy_tac": "reports/tasks/P13.md — mục Quy trình bước 2–5 (thước đo: trung bình MAE 3 lớp trên val)",
        "chon_s": chon_s([doc(p) for p in args.val_s]) if args.val_s else None,
        "chon_p": chon_p(doc(args.val_p), ten_theo_p),
        **lap_chot(doc(args.val)),
        "nguon_val": {"val": str(args.val), "val_p": str(args.val_p), "val_s": [str(p) for p in args.val_s]},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(chot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: chot[k] for k in ("chon_s", "chon_p", "chon_giai_ma")}, ensure_ascii=False, indent=2))
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
