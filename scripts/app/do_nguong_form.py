"""Đo ngưỡng chấm form từ cache N1 trên UCF101 — APP1_T03 bước 2 (+ kiểm tra bước 5).

Chạy (python -X utf8, CWD bất kỳ, cần FITCOACH_DATA):

    python scripts/app/do_nguong_form.py               # train g08–g25 → reports/results/APP_nguong_form.json
    python scripts/app/do_nguong_form.py --split test  # test  g01–g07 → reports/results/APP_form_ucf101_test.json

Cột ``official_split`` của manifest đang trống → chia theo nhóm người như split 1
chính thức của UCF101: train = g08–g25, test = g01–g07 (từ cột ``group``, ví dụ
``ucf101:g01``). Ngưỡng chỉ đo trên train; test chỉ để kiểm điểm (UCF101 không có
nhãn form → chỉ là kiểm tra hợp lý).

Giả định khi chọn ngưỡng (ghi rõ trong báo cáo): người trong UCF101 đa số tập
đúng → tiêu chí "≤ ngưỡng" (``sau``, ``khep``) lấy p80, tiêu chí "≥ ngưỡng"
(``duoi``, ``than_thang``, ``dang``, ``tay_cao``) lấy p20 của số đo trên các rep;
biên độ trừ điểm = |p80 − p20| của chính số đo đó.

Rep được đếm đúng như lúc app chạy: ``fill_gaps`` → tín hiệu ``reps._TIN_HIEU``
→ ``count_reps`` (ngưỡng ``NGUONG`` mặc định); số đo rep dùng chung
``cham_form.so_do_rep`` với lúc chấm. Rep có > 50% khung NaN ở một số đo → bỏ
khỏi thống kê số đo đó. Đọc cache TỪNG CLIP (máy ít RAM).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "seq"))

import extract_keypoints as ek  # noqa: E402
from fitcoach.app.cham_form import CAC_BAI, TIEU_CHI, cham_rep, so_do_rep  # noqa: E402
from fitcoach.paths import cache_dir, data_root  # noqa: E402
from fitcoach.seq.features import fill_gaps  # noqa: E402
from fitcoach.seq.reps import count_reps, _TIN_HIEU  # noqa: E402

IT_DU_LIEU_REP = 30  # dưới 30 rep cho một bài → đánh dấu "it_du_lieu"


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO,
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        return None


def _so_nhom(group: str) -> int | None:
    m = re.search(r"g(\d+)$", str(group))
    return int(m.group(1)) if m else None


def _doc_clip(f_npz: Path) -> np.ndarray | None:
    if not f_npz.is_file():
        return None
    return ek.doc_npz(f_npz)["kps17"].astype(np.float64)


def _cac_rep(kps: np.ndarray, fps: float, kind: str):
    """Đếm rep đúng như lúc app chạy: fill_gaps → tín hiệu → count_reps (NGUONG mặc định)."""
    kps_filled = fill_gaps(kps)
    tin = _TIN_HIEU[kind](kps_filled)
    return count_reps(tin, fps, kind), kps_filled


def chay_train(manifest: Path, thu_muc_cache: Path, out_json: Path) -> None:
    """Đo ngưỡng trên nhóm g08–g25 → json + bảng console."""
    gia_tri: dict[str, dict[str, list[float]]] = {b: defaultdict(list) for b in CAC_BAI}
    clip_gop: dict[str, dict[str, set[str]]] = {b: defaultdict(set) for b in CAC_BAI}
    tong_rep: dict[str, int] = {b: 0 for b in CAC_BAI}
    clip_co_rep: dict[str, set[str]] = {b: set() for b in CAC_BAI}

    t0 = time.perf_counter()
    so_clip_dung = so_clip_thieu = 0
    for i, r in enumerate(csv.DictReader(open(manifest, encoding="utf-8-sig"))):
        kind = r["label"]
        if kind not in CAC_BAI:
            continue
        so_g = _so_nhom(r["group"])
        if so_g is None or not (8 <= so_g <= 25):
            continue  # train = g08–g25 (split 1 UCF101)
        kps = _doc_clip(thu_muc_cache / (ek.ten_an_toan(r["clip_id"]) + ".npz"))
        if kps is None:
            so_clip_thieu += 1
            continue
        so_clip_dung += 1
        reps, _ = _cac_rep(kps, float(r["fps"]), kind)
        for a, b in reps:
            tong_rep[kind] += 1
            clip_co_rep[kind].add(r["clip_id"])
            so_do, ty_le = so_do_rep(kps[a : b + 1], kind)
            for ma, khoa, _, _ in TIEU_CHI[kind]:
                if np.isfinite(so_do[khoa]) and ty_le[khoa] <= 0.5:
                    gia_tri[kind][ma].append(float(so_do[khoa]))
                    clip_gop[kind][ma].add(r["clip_id"])
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1} dòng manifest đã đọc ({time.perf_counter() - t0:.0f}s)", flush=True)

    theo_bai: dict[str, dict] = {}
    for kind in CAC_BAI:
        muc: dict[str, dict] = {}
        for ma, khoa, cao, _ in TIEU_CHI[kind]:
            v = np.asarray(gia_tri[kind][ma], dtype=np.float64)
            if v.size == 0:
                muc[ma] = {
                    "nguong": None, "bien_do": None, "p5": None, "p20": None, "p50": None,
                    "p80": None, "p95": None, "so_rep": 0, "so_clip": 0, "it_du_lieu": True,
                }
                continue
            p5, p20, p50, p80, p95 = (float(x) for x in np.percentile(v, [5, 20, 50, 80, 95]))
            muc[ma] = {
                # "≤ ngưỡng" (cao=False) chặn phần TỐT ở trên → ngưỡng = p80 (phần đúng của
                # phân bố); "≥ ngưỡng" (cao=True) → p20. bien_do = |p80 − p20| cùng số đo.
                "nguong": round(p80 if not cao else p20, 4),
                "bien_do": round(abs(p80 - p20), 4),
                "p5": round(p5, 4), "p20": round(p20, 4), "p50": round(p50, 4),
                "p80": round(p80, 4), "p95": round(p95, 4),
                "so_rep": int(v.size),
                "so_clip": len(clip_gop[kind][ma]),
                "it_du_lieu": int(v.size) < IT_DU_LIEU_REP,
            }
        muc["tong_rep"] = tong_rep[kind]
        muc["so_clip_co_rep"] = len(clip_co_rep[kind])
        muc["it_du_lieu"] = tong_rep[kind] < IT_DU_LIEU_REP
        theo_bai[kind] = muc

    ket_qua = {
        "phieu": "APP1_T03",
        "ngay": date.today().isoformat(),
        "lenh": "python -X utf8 scripts/app/do_nguong_form.py",
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "manifest": str(manifest),
        "cache": "kps_fitcoach_n1",
        "chia": {"train": "g08-g25", "test": "g01-g07 (không dùng để đo ngưỡng)"},
        "gia_dinh": "Người trong UCF101 đa số tập đúng → p80 cho tiêu chí ≤ ngưỡng, "
                    "p20 cho tiêu chí ≥ ngưỡng; bien_do = |p80 − p20| của số đo đó.",
        "so_clip_train_dung": so_clip_dung,
        "so_clip_train_thieu_cache": so_clip_thieu,
        "thoi_gian_chay_giay": round(time.perf_counter() - t0, 3),
        "theo_bai": theo_bai,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== NGƯỠNG FORM (train g08–g25, cache kps_fitcoach_n1) — {out_json} ===")
    for kind in CAC_BAI:
        print(f"[{kind}] tổng rep đếm được: {tong_rep[kind]} trên {len(clip_co_rep[kind])} clip"
              + ("  — IT DỮ LIỆU (<30 rep)" if theo_bai[kind]["it_du_lieu"] else ""))
        for ma, _, cao, _ in TIEU_CHI[kind]:
            q = theo_bai[kind][ma]
            if q["nguong"] is None:
                print(f"  {ma:<11} KHÔNG CÓ REP ĐO ĐƯỢC")
                continue
            huong = "≥" if cao else "≤"
            print(
                f"  {ma:<11} ngưỡng {huong} {q['nguong']:8.2f} | bien_do {q['bien_do']:7.2f} | "
                f"p5 {q['p5']:8.2f} p20 {q['p20']:8.2f} p50 {q['p50']:8.2f} "
                f"p80 {q['p80']:8.2f} p95 {q['p95']:8.2f} | rep {q['so_rep']} clip {q['so_clip']}"
            )


def chay_test(manifest: Path, thu_muc_cache: Path, out_json: Path) -> None:
    """Chấm điểm các rep trên nhóm test g01–g07 bằng NGUONG_FORM → json + console."""
    from fitcoach.app.cham_form import NGUONG_FORM

    phan_bo: dict[str, list[int]] = {b: [] for b in CAC_BAI}
    so_none: dict[str, int] = {b: 0 for b in CAC_BAI}
    tong_rep: dict[str, int] = {b: 0 for b in CAC_BAI}
    clip_co_rep: dict[str, set[str]] = {b: set() for b in CAC_BAI}

    t0 = time.perf_counter()
    for i, r in enumerate(csv.DictReader(open(manifest, encoding="utf-8-sig"))):
        kind = r["label"]
        if kind not in CAC_BAI:
            continue
        so_g = _so_nhom(r["group"])
        if so_g is None or not (1 <= so_g <= 7):
            continue  # test = g01–g07
        kps = _doc_clip(thu_muc_cache / (ek.ten_an_toan(r["clip_id"]) + ".npz"))
        if kps is None:
            continue
        reps, _ = _cac_rep(kps, float(r["fps"]), kind)
        for a, b in reps:
            tong_rep[kind] += 1
            clip_co_rep[kind].add(r["clip_id"])
            diem, _, _ = cham_rep(kps[a : b + 1], kind)
            if diem is None:
                so_none[kind] += 1
            else:
                phan_bo[kind].append(int(diem))
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1} dòng manifest đã đọc ({time.perf_counter() - t0:.0f}s)", flush=True)

    ket_qua = {
        "phieu": "APP1_T03",
        "ngay": date.today().isoformat(),
        "lenh": "python -X utf8 scripts/app/do_nguong_form.py --split test",
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "manifest": str(manifest),
        "cache": "kps_fitcoach_n1",
        "chia": {"test": "g01-g07", "train_da_do_nguong": "g08-g25"},
        "ghi_chu": "UCF101 không có nhãn form → đây chỉ là KIỂM TRA HỢP LÝ "
                   "(phân bố điểm phải nằm trong khoảng hợp, đa số rep được chấm), "
                   "không phải độ chính xác.",
        "thoi_gian_chay_giay": round(time.perf_counter() - t0, 3),
        "theo_bai": {
            kind: {
                "tong_rep": tong_rep[kind],
                "so_clip_co_rep": len(clip_co_rep[kind]),
                "so_rep_cham_duoc": len(phan_bo[kind]),
                "so_rep_none": so_none[kind],
                "ty_le_none": round(so_none[kind] / tong_rep[kind], 4) if tong_rep[kind] else None,
                "trung_vi_diem": round(float(np.median(phan_bo[kind])), 1) if phan_bo[kind] else None,
                "p10_diem": round(float(np.percentile(phan_bo[kind], 10)), 1) if phan_bo[kind] else None,
                "p90_diem": round(float(np.percentile(phan_bo[kind], 90)), 1) if phan_bo[kind] else None,
                "ty_le_diem_tren_80": (
                    round(float(np.mean(np.asarray(phan_bo[kind]) >= 80)), 4)
                    if phan_bo[kind] else None
                ),
                "diem_min": min(phan_bo[kind]) if phan_bo[kind] else None,
                "diem_max": max(phan_bo[kind]) if phan_bo[kind] else None,
            }
            for kind in CAC_BAI
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== PHÂN BỐ ĐIỂM FORM trên tập TEST g01–g07 — {out_json} ===")
    for kind in CAC_BAI:
        q = ket_qua["theo_bai"][kind]
        print(
            f"[{kind}] rep {q['tong_rep']} (clip {q['so_clip_co_rep']}) | chấm được "
            f"{q['so_rep_cham_duoc']} | None {q['so_rep_none']} ({q['ty_le_none']}) | "
            f"trung vị {q['trung_vi_diem']} | p10–p90 {q['p10_diem']}–{q['p90_diem']} | "
            f"≥80: {q['ty_le_diem_tren_80']} | min–max {q['diem_min']}–{q['diem_max']}"
        )


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Đo ngưỡng form / kiểm điểm trên UCF101 (APP1_T03).")
    bo_doc.add_argument("--split", choices=["train", "test"], default="train",
                        help="train = đo ngưỡng g08–g25; test = chấm điểm g01–g07")
    bo_doc.add_argument("--manifest", default=None, help="mặc định FITCOACH_DATA/manifests/ucf101.csv")
    bo_doc.add_argument("--cache", default="kps_fitcoach_n1")
    bo_doc.add_argument("--out", default=None, help="ghi đè đường dẫn json đầu ra")
    args = bo_doc.parse_args(argv)

    manifest = Path(args.manifest) if args.manifest else data_root() / "manifests" / "ucf101.csv"
    if not manifest.is_file():
        raise FileNotFoundError(f"Không có manifest: {manifest}")
    thu_muc_cache = cache_dir(args.cache)
    if args.split == "train":
        out = Path(args.out) if args.out else REPO / "reports" / "results" / "APP_nguong_form.json"
        chay_train(manifest, thu_muc_cache, out)
    else:
        out = Path(args.out) if args.out else REPO / "reports" / "results" / "APP_form_ucf101_test.json"
        chay_test(manifest, thu_muc_cache, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
