"""Đánh giá đầu–cuối lõi app trên bộ clip cố định có số rep thật (APP_T08).

Chạy ``DongCoApp`` (tầng 1 → 4, đúng như app) trên MỌI khung của từng clip rồi so
với nhãn tay. Mỗi clip chạy 2 chế độ: ``tu_dong`` (tầng 3 tự nhận bài) và ``khoa``
(khoá đúng bài như người dùng bấm trên web).

File nhãn CSV (UTF-8), mỗi dòng một clip — mẫu ở ``scripts/app/mau_nhan_dau_cuoi.csv``:

    file,bai_tap,so_rep_that,goc_quay,t_bat_dau_s,ghi_chu
    squat_cheo_01.mp4,squat,12,cheo,1.5,
    doi_bai_01.mp4,squat+lunge,10+8,cheo,2.0+31.0,đổi bài giữa clip

- ``bai_tap`` / ``so_rep_that`` / ``t_bat_dau_s``: nhiều đoạn ngăn bằng ``+``.
- ``t_bat_dau_s`` (tuỳ chọn): giây bắt đầu tập từng đoạn, dùng để đo độ trễ nhận
  bài. Bỏ trống → độ trễ đoạn đầu tính từ khung đầu tiên thấy người (ước lượng).
- ``goc_quay``: tự do (``chinh_dien`` / ``cheo`` / ``ngang``…), dùng để gộp kết quả.

Chỉ số:
- ``sai_so``: Σ|rep đếm − rep thật| trên các bài của clip + rep bị đếm sang bài
  KHÔNG có trong clip. MAE = trung bình ``sai_so``; OBO = tỉ lệ clip ``sai_so ≤ 1``.
- ``tre_nhan_bai_s``: từ lúc bắt đầu đoạn tới khung đầu tiên tầng 3 (``bai_mo_hinh``)
  ra đúng bài.
- ``thoi_gian_ms``: trung vị và p95 theo khâu (``tang1``/``tang2`` chỉ có với lõi thật).
- ``bao_phu_tb``: trung bình độ bao phủ dữ liệu của các rep đã chấm.

Ví dụ:
    python -X utf8 scripts/app/danh_gia_dau_cuoi.py --nhan nhan.csv --thu-muc data_ca_nhan/eval --out kq.json
    # chỉ đo thời gian từng khâu trên một clip (không cần nhãn):
    python -X utf8 scripts/app/danh_gia_dau_cuoi.py --video clip.mp4 --out kq.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

CAC_BAI = ("squat", "pushup", "lunge", "jumpingjack")


# ----------------------------------------------------------------- nhãn ----
def _tach(o: str | None) -> list[str]:
    return [x.strip() for x in (o or "").split("+")] if (o or "").strip() else []


def doc_nhan(duong: Path) -> list[dict]:
    """Đọc CSV nhãn → danh sách clip ``{file, goc_quay, ghi_chu, doan: [{bai, so_rep, t_bat_dau}]}``."""
    cac_clip: list[dict] = []
    with open(duong, encoding="utf-8-sig", newline="") as f:
        for so_dong, dong in enumerate(csv.DictReader(f), start=2):
            ten = (dong.get("file") or "").strip()
            if not ten or ten.startswith("#"):
                continue
            bai, so_rep, t_bd = _tach(dong.get("bai_tap")), _tach(dong.get("so_rep_that")), _tach(dong.get("t_bat_dau_s"))
            if not bai or len(bai) != len(so_rep) or (t_bd and len(t_bd) != len(bai)):
                raise ValueError(
                    f"Dòng {so_dong}: bai_tap / so_rep_that / t_bat_dau_s phải cùng số đoạn (ngăn bằng '+')."
                )
            for b in bai:
                if b not in CAC_BAI:
                    raise ValueError(f"Dòng {so_dong}: bài {b!r} không thuộc {CAC_BAI}.")
            cac_clip.append({
                "file": ten,
                "goc_quay": (dong.get("goc_quay") or "").strip() or "khong_ro",
                "ghi_chu": (dong.get("ghi_chu") or "").strip(),
                "doan": [
                    {"bai": b, "so_rep": int(n), "t_bat_dau": float(t_bd[i]) if t_bd else None}
                    for i, (b, n) in enumerate(zip(bai, so_rep))
                ],
            })
    return cac_clip


# ------------------------------------------------------------ chạy clip ----
def _bai_khoa_tai(doan: list[dict], t: float) -> str:
    """Bài cần khoá tại t: đoạn cuối cùng đã bắt đầu (thiếu t_bat_dau → chỉ dùng đoạn đầu)."""
    bai = doan[0]["bai"]
    for d in doan[1:]:
        if d["t_bat_dau"] is not None and t >= d["t_bat_dau"]:
            bai = d["bai"]
    return bai


def danh_gia_clip(dong_co, cac_khung: Iterable[tuple[float, np.ndarray]], doan: list[dict] | None,
                  che_do: str = "tu_dong") -> dict:
    """Chạy lõi trên một clip → số đo của clip.

    ``cac_khung``: (t giây, ảnh BGR) theo thứ tự. ``doan``: nhãn các đoạn (None = không
    có nhãn, chỉ đo thời gian và số rep). ``che_do``: ``tu_dong`` hoặc ``khoa``.
    """
    if che_do not in ("tu_dong", "khoa"):
        raise ValueError(f"che_do phải là tu_dong hoặc khoa, nhận {che_do!r}")
    if che_do == "khoa" and not doan:
        raise ValueError("Chế độ khoá cần nhãn bài.")
    dong_co.dat_lai()
    dong_co.khoa_bai(None)
    ms: dict[str, list[float]] = {}
    nhan_theo_t: list[tuple[float, str | None]] = []
    bao_phu: list[float] = []
    t_thay_nguoi: float | None = None
    so_khung = khong_nguoi = 0
    kq = None
    for t, anh in cac_khung:
        if che_do == "khoa":
            bai = _bai_khoa_tai(doan, t)
            if dong_co.bai_khoa != bai:
                dong_co.khoa_bai(bai)
        kq = dong_co.xu_ly(anh, t)
        so_khung += 1
        if kq.box is None:
            khong_nguoi += 1
        elif t_thay_nguoi is None:
            t_thay_nguoi = t
        nhan_theo_t.append((t, kq.bai_mo_hinh))
        for k, v in kq.thoi_gian_ms.items():
            ms.setdefault(k, []).append(float(v))
        bao_phu += [s.bao_phu for s in kq.rep_moi if getattr(s, "bao_phu", None) is not None]
    so_rep = dict(kq.so_rep) if kq is not None else {b: 0 for b in CAC_BAI}

    ra: dict = {
        "che_do": che_do,
        "so_khung": so_khung,
        "ty_le_khong_nguoi": khong_nguoi / so_khung if so_khung else None,
        "so_rep_dem": so_rep,
        "thoi_gian_ms": {
            k: {"trung_vi": float(np.median(v)), "p95": float(np.percentile(v, 95))} for k, v in ms.items()
        },
        "fps_xu_ly": 1000.0 / float(np.mean(ms["tong"])) if ms.get("tong") else None,
        "bao_phu_tb": float(np.mean(bao_phu)) if bao_phu else None,
    }
    if not doan:
        return ra

    that: dict[str, int] = {}
    for d in doan:
        that[d["bai"]] = that.get(d["bai"], 0) + d["so_rep"]
    sai_bai = sum(n for b, n in so_rep.items() if b not in that)
    ra["so_rep_that"] = that
    ra["rep_sai_bai"] = sai_bai
    ra["sai_so"] = sum(abs(so_rep.get(b, 0) - n) for b, n in that.items()) + sai_bai

    tre: list[dict] = []
    for i, d in enumerate(doan):
        t0, uoc_luong = d["t_bat_dau"], False
        if t0 is None:
            if i > 0:
                tre.append({"bai": d["bai"], "tre_s": None, "uoc_luong": True})
                continue
            t0, uoc_luong = (t_thay_nguoi if t_thay_nguoi is not None else 0.0), True
        t_dung = next((t for t, n in nhan_theo_t if t >= t0 and n == d["bai"]), None)
        tre.append({"bai": d["bai"], "tre_s": None if t_dung is None else t_dung - t0, "uoc_luong": uoc_luong})
    ra["tre_nhan_bai_s"] = tre
    return ra


def tong_hop(ket_qua: list[dict], che_do: str) -> dict:
    """Gộp các clip của một chế độ: MAE, OBO, độ trễ; theo bài và theo góc quay."""
    cac = [r for r in ket_qua if r.get(che_do) and "sai_so" in r[che_do]]

    def _gop(nhom: list[dict]) -> dict:
        if not nhom:
            return {"so_clip": 0}
        sai = [r[che_do]["sai_so"] for r in nhom]
        tre = [x["tre_s"] for r in nhom for x in r[che_do]["tre_nhan_bai_s"] if x["tre_s"] is not None]
        khong_nhan = sum(1 for r in nhom for x in r[che_do]["tre_nhan_bai_s"] if x["tre_s"] is None)
        return {
            "so_clip": len(nhom),
            "mae_rep": float(np.mean(sai)),
            "obo": float(np.mean([s <= 1 for s in sai])),
            "tre_nhan_bai_s_trung_vi": float(np.median(tre)) if tre else None,
            "tre_nhan_bai_s_p95": float(np.percentile(tre, 95)) if tre else None,
            "so_doan_khong_nhan_ra_bai": khong_nhan,
        }

    theo_bai: dict[str, list[dict]] = {}
    theo_goc: dict[str, list[dict]] = {}
    for r in cac:
        for b in {d["bai"] for d in r["doan"]}:
            theo_bai.setdefault(b, []).append(r)
        theo_goc.setdefault(r["goc_quay"], []).append(r)
    return {
        "tat_ca": _gop(cac),
        "theo_bai": {b: _gop(v) for b, v in sorted(theo_bai.items())},
        "theo_goc_quay": {g: _gop(v) for g, v in sorted(theo_goc.items())},
    }


# ------------------------------------------------------------------ main ----
def _khung_video(duong: Path):
    from fitcoach.video.io import iter_frames, video_info

    fps = video_info(duong)["fps"]
    for khung in iter_frames(duong):
        yield khung.index / fps, khung.image


def _so(x, n=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{n}f}"


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Đánh giá đầu–cuối lõi app trên clip có số rep thật.")
    nguon = bo_doc.add_mutually_exclusive_group(required=True)
    nguon.add_argument("--nhan", type=Path, help="CSV nhãn (xem docstring)")
    nguon.add_argument("--video", type=Path, help="một clip không nhãn: chỉ đo thời gian + số rep")
    bo_doc.add_argument("--thu-muc", type=Path, default=None, help="thư mục chứa clip (mặc định: thư mục của CSV)")
    bo_doc.add_argument("--out", type=Path, required=True, help="file JSON kết quả")
    bo_doc.add_argument("--device", default="auto", help="auto | cpu | cuda")
    bo_doc.add_argument("--chi-tu-dong", action="store_true", help="bỏ chế độ khoá (chạy nhanh gấp đôi)")
    args = bo_doc.parse_args(argv)

    from fitcoach.app.dong_co import DongCoApp

    dong_co = DongCoApp(device=args.device)
    if args.video is not None:
        cac_clip = [{"file": str(args.video), "goc_quay": "khong_ro", "ghi_chu": "", "doan": None}]
        thu_muc = Path(".")
    else:
        cac_clip = doc_nhan(args.nhan)
        thu_muc = args.thu_muc if args.thu_muc is not None else args.nhan.parent
    cac_che_do = ["tu_dong"] if (args.chi_tu_dong or args.video is not None) else ["tu_dong", "khoa"]

    ket_qua: list[dict] = []
    bat_dau = time.perf_counter()
    for i, clip in enumerate(cac_clip, start=1):
        duong = Path(clip["file"]) if Path(clip["file"]).is_absolute() else thu_muc / clip["file"]
        if not duong.is_file():
            print(f"[{i}/{len(cac_clip)}] BỎ QUA — không thấy file {duong}")
            continue
        dong = dict(clip)
        for che_do in cac_che_do:
            dong[che_do] = danh_gia_clip(dong_co, _khung_video(duong), clip["doan"], che_do)
        tt = dong["tu_dong"]
        print(
            f"[{i}/{len(cac_clip)}] {duong.name}: đếm {tt['so_rep_dem']}"
            + (f" · thật {tt['so_rep_that']} · sai số {tt['sai_so']}" if "sai_so" in tt else "")
            + f" · {_so(tt['fps_xu_ly'], 1)} fps"
        )
        ket_qua.append(dong)

    tom_tat = {
        "thong_tin_loi": dong_co.thong_tin,
        "so_clip": len(ket_qua),
        "thoi_gian_chay_s": time.perf_counter() - bat_dau,
        "tong_hop": {cd: tong_hop(ket_qua, cd) for cd in cac_che_do} if args.nhan is not None else None,
        "cac_clip": ket_qua,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tom_tat, ensure_ascii=False, indent=2), encoding="utf-8")

    if ket_qua:
        tg = ket_qua[0]["tu_dong"]["thoi_gian_ms"]
        print("Thời gian (clip đầu, trung vị ms): " + " · ".join(f"{k} {_so(v['trung_vi'], 1)}" for k, v in tg.items()))
    if tom_tat["tong_hop"]:
        for cd, th in tom_tat["tong_hop"].items():
            a = th["tat_ca"]
            if a["so_clip"]:
                print(
                    f"{cd}: {a['so_clip']} clip · MAE {_so(a['mae_rep'])} rep · OBO {_so(a['obo'] * 100, 0)}% · "
                    f"trễ nhận bài trung vị {_so(a['tre_nhan_bai_s_trung_vi'])} s"
                )
    print(f"Đã ghi {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
