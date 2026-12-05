"""Đo độ chính xác đếm rep trên nhãn UCFRep (squat, jumping jack) — APP2_T04.

Đến nay v2 chưa có số đo độ chính xác đếm rep (UCF101 không nhãn số rep; A05 chỉ
đo độ đồng thuận hai nguồn khớp). Repo cũ có nhãn **UCFRep** (CHỈ ĐỌC):
``<repo cũ>/data/repcount/ucf526_annotations/annotations/`` —
``repetition_label/<Lớp>.txt`` (tên clip + dãy khung) và ``train|val/*.mat``.

**Nghĩa của dãy khung trong nhãn (đã xác định, không đoán):** dãy là **MỐC TỪNG
REP** → số rep thật = SỐ PHẦN TỬ của dãy. Bằng chứng: struct ``label`` trong
.mat có trường thứ 4 là số rep và trường thứ 5 là dãy khung; kiểm toàn bộ
45/45 clip 2 lớp có .mat (21 squat + 24 JJ; 5 squat + 1 JJ chỉ có txt) thì số
rep đó ĐÚNG bằng số phần tử dãy (vd ``v_BodyWeightSquats_g01_c01``: số rep 5 ↔
dãy ``19 83 144 208 267``; ``v_JumpingJack_g01_c01``: 3 ↔ ``1 33 64``).

Đo: với mỗi clip có nhãn và có trong manifest ``ucf101.csv``, đếm bằng
``reps.count_from_keypoints`` (đúng như app: ``fill_gaps`` rồi đếm, cùng
``NGUONG``) trên hai cache khớp ``kps_fitcoach_n1`` (N1) và ``kps_mediapipe``
(MP); tính MAE, OBO (|sai| ≤ 1), tỉ lệ đúng tuyệt đối, sai số có dấu trung bình,
tách nhóm ``g01–g07 → test`` / ``g08–g25 → train`` (quy ước phiếu APP2_T04,
không phải official split UCF101 — chỉ để nhìn lệch ngưỡng).

Chạy (máy ít RAM: OPENBLAS_NUM_THREADS=1, không import torch):
    OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe -X utf8 scripts/seq/do_reps_ucfrep.py
→ ``reports/results/APP_reps_ucfrep.json`` + bảng console + 2 hình tín hiệu
``reports/figures/app/APP2_T04_<lop>.png`` (clip sai N1 nhiều nhất mỗi lớp).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # máy ít RAM — đặt TRƯỚC import numpy

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "seq"))

import extract_keypoints as ek  # noqa: E402
from fitcoach.paths import cache_dir, data_root  # noqa: E402
from fitcoach.seq import reps  # noqa: E402

# Nhãn UCFRep nằm trong repo cũ — CHỈ ĐỌC, không copy vào repo v2.
DUONG_NHAN_MAC_DINH = Path(
    "E:/Đại học/kì 1 năm 5/Xu_li_anh/data/repcount/ucf526_annotations/annotations"
)
CAC_LOP = (("BodyWeightSquats", "squat"), ("JumpingJack", "jumpingjack"))
NGUON = ("kps_fitcoach_n1", "kps_mediapipe")
# Khoá trong "tung_clip" cho từng nguồn (đúng tên phiếu: rep N1, rep MP).
KHOA_NGUON = {"kps_fitcoach_n1": "rep_n1", "kps_mediapipe": "rep_mp"}


def doc_nhan_txt(tep: Path) -> dict[str, list[int]]:
    """Đọc ``repetition_label/<Lớp>.txt`` → {tên clip: dãy khung mốc rep}.

    Định dạng: dòng tên clip (bắt đầu ``v_``), dòng kế là dãy chỉ số khung cách
    nhau khoảng trắng; giữa các cặp có một/mấy dòng trống. Clip không có dãy số
    sau tên → bỏ qua với cảnh báo ra console (không im lặng).
    """
    dong = tep.read_text(encoding="utf-8").splitlines()
    ket_qua: dict[str, list[int]] = {}
    i = 0
    while i < len(dong):
        s = dong[i].strip()
        if not s.startswith("v_"):
            i += 1
            continue
        ten = s
        i += 1
        while i < len(dong) and not dong[i].strip():
            i += 1
        if i < len(dong) and dong[i].strip() and not dong[i].strip().startswith("v_"):
            try:
                ket_qua[ten] = [int(x) for x in dong[i].split()]
            except ValueError:
                print(f"CẢNH BÁO: dòng dãy không phải số cho {ten} trong {tep.name} — bỏ qua")
            i += 1  # dòng dãy đã dùng xong
        else:
            # Không có dãy: giữ i tại tên clip kế (nếu có) để vòng sau xử lý.
            print(f"CẢNH BÁO: {ten} không có dòng dãy khung trong {tep.name} — bỏ qua")
    return ket_qua


def phan_nhom(ten_clip: str) -> str:
    """Nhóm từ tên clip: ``g01–g07 → 'test'``, ``g08 trở đi → 'train'`` (quy ước phiếu)."""
    m = re.search(r"g(\d+)", ten_clip)
    if m is None:
        return "khong_nhom"
    return "test" if int(m.group(1)) <= 7 else "train"


def do_muc_sai(rep_du_bao: list[int], rep_that: list[int]) -> dict:
    """MAE, OBO (|sai| ≤ 1), tỉ lệ đúng tuyệt đối, sai số có dấu trung bình.

    Sai số có dấu > 0 = đếm THỪA, < 0 = đếm THIẾU. Danh sách rỗng → mọi chỉ số
    None (không đo được, không phải 0).
    """
    a = np.asarray(rep_du_bao, dtype=np.float64)
    b = np.asarray(rep_that, dtype=np.float64)
    if a.size == 0:
        return {
            "so_clip": 0, "mae": None, "obo": None,
            "dung_tuyet_doi": None, "sai_co_dau": None,
        }
    lech = a - b
    return {
        "so_clip": int(a.size),
        "mae": float(np.mean(np.abs(lech))),
        "obo": float(np.mean(np.abs(lech) <= 1.0)),
        "dung_tuyet_doi": float(np.mean(lech == 0.0)),
        "sai_co_dau": float(np.mean(lech)),
    }


def kiem_tra_nghia_day_mat(duong_nhan: Path) -> tuple[int, int]:
    """Đối chiếu trường số rep trong .mat train/val với số phần tử dãy trong txt.

    Trả (số clip có .mat, số clip mà trường số rep == số phần tử dãy). Đây là
    bằng chứng cho kết luận "dãy là mốc từng rep" trong JSON/báo cáo.
    """
    import scipy.io as sio  # import chậm — chỉ dùng khi chạy đo thật

    tong = khop = 0
    for lop_txt, _kind in CAC_LOP:
        for ten, day in doc_nhan_txt(duong_nhan / "repetition_label" / f"{lop_txt}.txt").items():
            mat = None
            for nhom in ("train", "val"):
                p = duong_nhan / nhom / f"{ten}.mat"
                if p.is_file():
                    mat = p
                    break
            if mat is None:
                continue  # clip chỉ có txt — không đối chiếu được
            so_rep = int(sio.loadmat(str(mat))["label"][0, 0][3].ravel()[0])
            tong += 1
            khop += 1 if so_rep == len(day) else 0
    return tong, khop


def _git_commit_ngan(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout.strip()
    except Exception:
        return None


def _doc_cache(nguon: str, ten_clip: str) -> np.ndarray | None:
    """Đọc cache khớp của clip; thiếu file → None (caller phải ghi vào thiếu_cache)."""
    f = cache_dir(nguon) / (ek.ten_an_toan("ucf101:" + ten_clip) + ".npz")
    if not f.is_file():
        return None
    return ek.doc_npz(f)["kps17"].astype(np.float64)


def _hien_thi_met(met: dict) -> str:
    if met["so_clip"] == 0:
        return "n=0 —"
    return (
        f"n={met['so_clip']} MAE={met['mae']:.2f} OBO={met['obo'] * 100:.0f}% "
        f"đúng={met['dung_tuyet_doi'] * 100:.0f}% sai d={met['sai_co_dau']:+.2f}"
    )


def _ve_hinh(tin_hieu, moc_that: list[int], reps_dem: list[tuple[int, int]],
             ten_clip: str, kind: str, duong_luu: Path) -> None:
    """Hình tín hiệu + mốc rep thật (đỏ) vs rep đếm được (xanh) cho 1 clip sai nhiều nhất."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=100)
    T = tin_hieu.size
    ax.plot(np.arange(T), tin_hieu, lw=1.0, color="black", label="tín hiệu (fill_gaps)")
    for m in moc_that:
        ax.axvline(m, color="red", lw=0.8, alpha=0.7)
    ax.axvline(moc_that[0], color="red", lw=0.8, alpha=0.7,
               label=f"mốc rep thật (n={len(moc_that)})")
    for a, _b in reps_dem:
        ax.axvline(a, color="tab:blue", lw=0.8, alpha=0.8)
    if reps_dem:
        ax.axvline(reps_dem[0][0], color="tab:blue", lw=0.8, alpha=0.8,
                   label=f"rep đếm được N1 (n={len(reps_dem)})")
    ax.set_xlim(0, T - 1)
    ax.set_xlabel("khung")
    ten_tin = {"squat": "góc gối (°)", "jumpingjack": "độ dang chân / rộng vai"}
    ax.set_ylabel(ten_tin.get(kind, kind))
    ax.set_title(f"{ten_clip} — tín hiệu vs mốc rep (clip sai N1 nhiều nhất)")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    duong_luu.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(duong_luu))
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Đo độ chính xác đếm rep trên nhãn UCFRep (APP2_T04).")
    bo_doc.add_argument("--duong-nhan", type=Path, default=DUONG_NHAN_MAC_DINH,
                        help="thư mục annotations của UCFRep (chỉ đọc)")
    bo_doc.add_argument("--ket-qua", type=Path,
                        default=REPO / "reports" / "results" / "APP_reps_ucfrep.json")
    bo_doc.add_argument("--bo-hinh", action="store_true", help="không vẽ hình tín hiệu")
    args = bo_doc.parse_args(argv)
    if not args.duong_nhan.is_dir():
        bo_doc.error(f"Không có thư mục nhãn: {args.duong_nhan}")

    # Manifest: map tên clip (v_<Lớp>_gNN_cNN) → (label, fps).
    manifest: dict[str, tuple[str, float]] = {}
    with (data_root() / "manifests" / "ucf101.csv").open(encoding="utf-8") as tep:
        for r in csv.DictReader(tep):
            ten = r["clip_id"].split(":", 1)[-1]
            manifest[ten] = (r["label"], float(r["fps"]))

    tong_mat, khop_mat = kiem_tra_nghia_day_mat(args.duong_nhan)

    tung_clip: list[dict] = []
    thieu_cache: list[dict] = []
    cac_rep: dict[str, dict[str, list[tuple]]] = {}
    # cac_rep[kind][nguon] = [(rep_that, rep_du_bao, ten_clip, tin_hieu, reps_dem), ...]
    nhan_theo_lop: dict[str, dict[str, list[int]]] = {}
    for lop_txt, kind in CAC_LOP:
        cac_rep[kind] = {n: [] for n in NGUON}
        nhan = doc_nhan_txt(args.duong_nhan / "repetition_label" / f"{lop_txt}.txt")
        nhan_theo_lop[kind] = nhan
        for ten_clip, day in sorted(nhan.items()):
            rep_that = len(day)  # dãy là mốc từng rep (xem "nghia_day_khung")
            if ten_clip not in manifest:
                thieu_cache.append({"lop": kind, "clip": ten_clip, "ly_do": "không có trong manifest ucf101.csv"})
                continue
            kind_mf, fps = manifest[ten_clip]
            if kind_mf != kind:
                thieu_cache.append({"lop": kind, "clip": ten_clip, "ly_do": f"manifest nhãn khác: {kind_mf}"})
                continue
            du_cac_nguon: dict[str, tuple[np.ndarray, list[tuple[int, int]]]] = {}
            du = True
            for nguon in NGUON:
                kps = _doc_cache(nguon, ten_clip)
                if kps is None:
                    thieu_cache.append({"lop": kind, "clip": ten_clip, "nguon": nguon, "ly_do": "thiếu cache npz"})
                    du = False
                    continue
                du_cac_nguon[nguon] = (kps, reps.count_from_keypoints(kps, fps, kind))
            if not du:
                continue
            ghi = {"lop": kind, "clip": ten_clip, "nhom": phan_nhom(ten_clip), "rep_that": rep_that}
            for nguon in NGUON:
                du_bao = len(du_cac_nguon[nguon][1])
                ghi[KHOA_NGUON[nguon]] = du_bao
                ghi["lech_" + KHOA_NGUON[nguon][4:]] = du_bao - rep_that
            tung_clip.append(ghi)
            for nguon in NGUON:
                kps, reps_dem = du_cac_nguon[nguon]
                tin = reps._TIN_HIEU[kind](reps.fill_gaps(kps))
                cac_rep[kind][nguon].append((rep_that, len(reps_dem), ten_clip, tin, reps_dem))

    # Tổng hợp: lớp × nguồn × (all / train / test).
    out: dict[str, dict[str, dict[str, dict]]] = {}
    for kind in cac_rep:
        out[kind] = {}
        for nguon in NGUON:
            ca = cac_rep[kind][nguon]
            theo_nhom: dict[str, list[tuple]] = {"all": ca, "train": [], "test": []}
            for muc in ca:
                theo_nhom[phan_nhom(muc[2])].append(muc)
            out[kind][nguon] = {
                ten: do_muc_sai([m[1] for m in v], [m[0] for m in v])
                for ten, v in theo_nhom.items()
            }

    ket_qua = {
        "mo_ta": "Độ chính xác đếm rep trên nhãn UCFRep (squat, jumpingjack): đếm bằng "
                 "reps.count_from_keypoints (đúng như app: fill_gaps + NGUONG) trên cache "
                 "kps_fitcoach_n1 (N1) và kps_mediapipe (MP), so với nhãn UCFRep của repo cũ.",
        "lenh_tao": "OPENBLAS_NUM_THREADS=1 .venv/Scripts/python.exe -X utf8 scripts/seq/do_reps_ucfrep.py",
        "tao_luc": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit_ngan(REPO),
        "duong_nhan": str(args.duong_nhan),
        "moi_truong": {"openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                       "khong_torch": True},
        "nguong": {k: list(v) for k, v in reps.NGUONG.items()},
        "quy_uoc_train_test": "từ tên clip: g01–g07 → test, g08–g25 → train (quy ước phiếu APP2_T04, "
                              "không phải official split UCF101 — chỉ để nhìn lệch ngưỡng)",
        "nghia_day_khung": {
            "ket_luan": "dãy khung trong file nhãn là MỐC TỪNG REP → số rep thật = số phần tử của dãy",
            "bang_chung": f"trường số rep (trường thứ 4 của struct label) trong .mat train/val đúng bằng "
                          f"số phần tử dãy cho {khop_mat}/{tong_mat} clip có .mat; ví dụ "
                          "v_BodyWeightSquats_g01_c01: 5 ↔ 19 83 144 208 267; v_JumpingJack_g01_c01: 3 ↔ 1 33 64",
        },
        "tong_theo_lop_va_nguon": out,
        "tung_clip": tung_clip,
        "thieu_cache": thieu_cache,
    }
    args.ket_qua.parent.mkdir(parents=True, exist_ok=True)
    args.ket_qua.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=1), encoding="utf-8")

    # Bảng console.
    print(f"Nghĩa dãy khung: MỐC TỪNG REP (số rep = số phần tử dãy) — bằng chứng {khop_mat}/{tong_mat} .mat")
    for kind in out:
        ten_vn = {"squat": "Squat", "jumpingjack": "JumpingJack"}[kind]
        print(f"\n== {ten_vn} ==")
        for nguon in NGUON:
            for nhom in ("all", "train", "test"):
                print(f"  {nguon:<16s} {nhom:<5s} {_hien_thi_met(out[kind][nguon][nhom])}")
    if thieu_cache:
        print(f"\nClip có nhãn nhưng thiếu dữ liệu: {len(thieu_cache)} (xem 'thieu_cache' trong JSON)")

    # Hình: clip sai N1 nhiều nhất mỗi lớp (tín hiệu N1 + mốc rep thật vs đếm được).
    if not args.bo_hinh:
        for kind in cac_rep:
            du_lieu = cac_rep[kind]["kps_fitcoach_n1"]
            if not du_lieu:
                continue
            rep_that_n, du_bao_n, ten_clip, tin, reps_dem = max(du_lieu, key=lambda m: abs(m[1] - m[0]))
            duong_hinh = REPO / "reports" / "figures" / "app" / f"APP2_T04_{kind}.png"
            _ve_hinh(tin, nhan_theo_lop[kind][ten_clip], reps_dem, ten_clip, kind, duong_hinh)
            print(f"Hình → {duong_hinh}")

    print("→", args.ket_qua)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
