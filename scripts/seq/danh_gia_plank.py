"""S6 — Đánh giá đo thời gian giữ plank bằng luật (``plank_hold``) trên video có nhãn tay.

Nhận dạng plank ở FitCoach dùng LUẬT hình học, không train lớp DL (dữ liệu plank công khai
quá ít, xem ``reports/data/plank_sources.md``). Luật trong ``fitcoach.seq.reps.plank_hold``:
thân vai–hông gần nằm ngang, góc vai–hông–gối đủ thẳng, gần đứng yên. Script này chấm ngưỡng
cũ A05 (25°/150°/0,10) và dò lưới ngưỡng bằng kiểm tra chéo để riêng từng người — xem
``reports/tasks/S6.md``.

Nhãn: ``reports/data/nhan_plank_s6.csv`` — mỗi dòng một đoạn của một clip:
  - ``plank``   : đoạn [bat_dau_s, ket_thuc_s] đang giữ plank (``cuoi`` = hết clip);
  - ``bo_qua``  : đoạn không chấm (vd camera không thấy đủ người);
  - ``am_tinh`` : cả clip không có plank (mẫu âm, vd hít đất).
Khung không thuộc đoạn nào = không plank.

Mỗi clip giải mã MỘT lần (lấy mẫu ~10 fps, cạnh dài ≤ 1280), cùng khung đưa qua cả hai
nguồn khớp: N1 của app (detector + pose) và MediaPipe Pose. Keypoint được cache ở
``FITCOACH_DATA/cache/plank_s6/`` để chạy lại nhanh.

Chạy (cwd phải là đường dẫn ASCII vì MediaPipe — xem KINH_NGHIEM):
    cd /d E:\\fitcoach_data
    "<repo>\\.venv\\Scripts\\python.exe" -X utf8 "<repo>\\scripts\\seq\\danh_gia_plank.py"
Tuỳ chọn ``--video-thay <dir>``: ưu tiên bản sao cùng tên trong thư mục này (vd bản đã thu
nhỏ khi máy thiếu RAM với video 4K) — dòng thời gian phải giữ nguyên.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

REPO_GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_GOC / "src"))

from fitcoach.paths import cache_dir  # noqa: E402
from fitcoach.seq.reps import plank_hold  # noqa: E402

NHAN_MAC_DINH = REPO_GOC / "reports" / "data" / "nhan_plank_s6.csv"
KET_QUA_MAC_DINH = REPO_GOC / "reports" / "results" / "S6_plank_luat.json"
THU_MUC_VIDEO = {"ca_nhan": REPO_GOC / "data_ca_nhan", "pexels": REPO_GOC / "data_ca_nhan" / "pexels"}
NGUON_KHOP = ("n1", "mediapipe")
FPS_MUC_TIEU = 10.0
CANH_TOI_DA = 1280


# ---------------------------------------------------------------- nhãn
def doc_nhan(duong: Path) -> dict[str, dict]:
    """Gom các dòng nhãn theo file → {file: {nguon, goc_quay, ma_nguoi, doan: [(nhan, a, b)]}}."""
    clip: dict[str, dict] = {}
    with open(duong, encoding="utf-8", newline="") as f:
        for d in csv.DictReader(f):
            c = clip.setdefault(d["file"], {
                "nguon": d["nguon"], "goc_quay": d["goc_quay"], "ma_nguoi": d["ma_nguoi"], "doan": [],
            })
            if d["nhan"] not in ("plank", "bo_qua", "am_tinh"):
                raise ValueError(f"nhãn lạ {d['nhan']!r} ở {d['file']}")
            if d["nhan"] == "am_tinh":
                continue
            a = float(d["bat_dau_s"])
            b = float("inf") if d["ket_thuc_s"].strip() == "cuoi" else float(d["ket_thuc_s"])
            if not b > a:
                raise ValueError(f"đoạn rỗng {a}–{b} ở {d['file']}")
            c["doan"].append((d["nhan"], a, b))
    return clip


def mat_na_nhan(t: np.ndarray, doan: list[tuple[str, float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(đúng là plank, bỏ qua) cho từng khung theo thời điểm ``t`` (giây)."""
    that = np.zeros(t.size, bool)
    bo = np.zeros(t.size, bool)
    for nhan, a, b in doan:
        trong = (t >= a) & (t < b)
        (that if nhan == "plank" else bo)[trong] = True
    return that & ~bo, bo


# ---------------------------------------------------------------- trích khớp
def tim_video(file: str, nguon: str, video_thay: Path | None) -> Path:
    if video_thay is not None and (video_thay / file).is_file():
        return video_thay / file
    p = THU_MUC_VIDEO[nguon] / file
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def trich_khop(video: Path, device: str) -> dict[str, dict]:
    """Một lượt giải mã → keypoint N1 và MediaPipe cùng khung, cùng dấu thời gian."""
    import cv2
    import mediapipe as mp

    from fitcoach.pose.app import tao_pipeline_app
    from fitcoach.pose.keypoints import mp33_to_coco17
    from fitcoach.pose.mediapipe_backend import make_landmarker

    from fitcoach.video.io import iter_frames, video_info

    # Lấy mẫu theo BƯỚC NGUYÊN (mỗi ``buoc`` khung gốc lấy 1) để khoảng cách khung đều nhau:
    # plank_hold tính tốc độ theo số khung / fps, lấy mẫu không đều (vd 25 → 10 fps) làm
    # khoảng cách thật lúc 0,08 s lúc 0,12 s → tốc độ và thời lượng sai.
    buoc = max(1, int(round(video_info(video)["fps"] / FPS_MUC_TIEU)))
    pipeline, _ = tao_pipeline_app(device=device)
    pipeline.reset()
    lm = make_landmarker("video")
    t_ms, k_n1, k_mp = [], [], []
    ts_truoc = -1
    try:
        for khung in iter_frames(video, max_side=CANH_TOI_DA):
            if khung.index % buoc:
                continue
            kq = pipeline.process(khung.image, khung.timestamp_ms / 1000)
            t_ms.append(float(khung.timestamp_ms))
            k = kq["keypoints"]
            k_n1.append(np.zeros((17, 3), np.float32) if k is None else np.asarray(k, np.float32))
            cao, rong = khung.image.shape[:2]
            ts = max(int(round(khung.timestamp_ms)), ts_truoc + 1)  # MediaPipe cần tăng ngặt
            ts_truoc = ts
            anh = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(khung.image, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(anh, ts)
            a = np.zeros((17, 3), np.float32)
            if r.pose_landmarks:
                p = r.pose_landmarks[0]
                a = mp33_to_coco17(np.array([[q.x, q.y] for q in p]),
                                   np.array([q.visibility for q in p])).astype(np.float32)
                a[:, 0] *= rong
                a[:, 1] *= cao
            k_mp.append(a)
    finally:
        lm.close()
    t = np.asarray(t_ms) / 1000.0
    return {"n1": {"kps17": np.stack(k_n1), "t": t}, "mediapipe": {"kps17": np.stack(k_mp), "t": t}}


def lay_khop(video: Path, device: str, thu_cache: Path, lam_lai: bool) -> dict[str, dict]:
    duong = {n: thu_cache / n / f"{video.stem}.npz" for n in NGUON_KHOP}
    if not lam_lai and all(p.is_file() for p in duong.values()):
        return {n: dict(np.load(p)) for n, p in duong.items()}
    kq = trich_khop(video, device)
    for n, p in duong.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **kq[n])
    return kq


# ---------------------------------------------------------------- chấm
MAC_DINH = {"toc_do_max": 0.10, "lech_ngang_max": 25.0, "goc_hong_min": 150.0, "cua_so_toc_do_s": 0.0}
LUOI = {
    "toc_do_max": (0.10, 0.20, 0.30, 0.50),
    "lech_ngang_max": (25.0, 30.0, 35.0, 40.0),
    "goc_hong_min": (130.0, 140.0, 150.0),
    "cua_so_toc_do_s": (0.0, 0.5, 1.0),
}


def cac_bo_tham_so() -> list[dict]:
    ten = list(LUOI)
    return [dict(zip(ten, gt)) for gt in product(*(LUOI[k] for k in ten))]


def khoa_tham_so(ts: dict) -> str:
    return "|".join(f"{k}={ts[k]:g}" for k in LUOI)


def mat_na_du_doan(kps: np.ndarray, fps: float, **tham_so) -> np.ndarray:
    du = np.zeros(kps.shape[0], bool)
    for a, b, _ in plank_hold(kps, fps, **tham_so):
        du[a:b + 1] = True
    return du


def cham_clip(t: np.ndarray, du: np.ndarray, that: np.ndarray, bo: np.ndarray) -> dict:
    """Chỉ số một clip; thời lượng mỗi khung = khoảng lấy mẫu trung vị (lấy mẫu bước nguyên → đều)."""
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0 / FPS_MUC_TIEU
    xet = ~bo
    tp = int((du & that & xet).sum())
    fp = int((du & ~that & xet).sum())
    fn = int((~du & that & xet).sum())
    kq = {
        "so_khung_cham": int(xet.sum()),
        "giay_that": round(float((that & xet).sum()) * dt, 2),
        "giay_du_doan": round(float((du & xet).sum()) * dt, 2),
        "giay_dung": round(tp * dt, 2),
        "giay_bao_nham": round(fp * dt, 2),
        "giay_bo_sot": round(fn * dt, 2),
    }
    kq["sai_so_giay"] = round(kq["giay_du_doan"] - kq["giay_that"], 2)
    # Độ trễ bắt đầu: chỉ khi nhãn bắt đầu sau khung đầu (có đoạn vào thế)
    if that.any() and not that[0]:
        bd_that = float(t[np.argmax(that)])
        trong = du & that
        kq["tre_bat_dau_s"] = round(float(t[np.argmax(trong)]) - bd_that, 2) if trong.any() else None
    return kq


def tong_hop(cac: list[dict], loc=lambda c: True) -> dict:
    chon = [c for c in cac if loc(c)]
    if not chon:
        return {"so_clip": 0}
    g = lambda k: sum(c[k] for c in chon)  # noqa: E731
    tp, fp, fn = g("giay_dung"), g("giay_bao_nham"), g("giay_bo_sot")
    p = tp / (tp + fp) if tp + fp > 0 else None
    r = tp / (tp + fn) if tp + fn > 0 else None
    f1 = 2 * p * r / (p + r) if p and r else None
    sai = [abs(c["sai_so_giay"]) for c in chon if c["giay_that"] > 0]
    tl = [abs(c["sai_so_giay"]) / c["giay_that"] for c in chon if c["giay_that"] > 0]
    return {
        "so_clip": len(chon),
        "giay_that": round(g("giay_that"), 1),
        "giay_du_doan": round(g("giay_du_doan"), 1),
        "do_chinh_xac_khung": None if p is None else round(p, 3),
        "do_phu_khung": None if r is None else round(r, 3),
        "f1_khung": None if f1 is None else round(f1, 3),
        "sai_so_tuyet_doi_trung_vi_s": round(float(np.median(sai)), 2) if sai else None,
        "sai_so_tuong_doi_trung_vi": round(float(np.median(tl)), 3) if tl else None,
        "giay_bao_nham": round(fp, 1),
    }


def f1_gop(cac: list[dict]) -> float:
    """Điểm chọn tham số: F1 khung gộp (mẫu âm góp vào báo nhầm)."""
    tp = sum(c["giay_dung"] for c in cac)
    fp = sum(c["giay_bao_nham"] for c in cac)
    fn = sum(c["giay_bo_sot"] for c in cac)
    return 2 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0


def nhom_clip(nhan: dict) -> dict[str, str]:
    """Nhóm để kiểm tra chéo: mã người cho clip dương; mẫu âm chia xen kẽ 2 nhóm AM1/AM2."""
    nhom, i_am = {}, 0
    for file, c in nhan.items():
        if c["doan"]:
            nhom[file] = c["ma_nguoi"] or file
        else:
            nhom[file] = f"AM{i_am % 2 + 1}"
            i_am += 1
    return nhom


def bang_tong(cac: list[dict]) -> dict:
    return {
        "duong_tinh_tat_ca": tong_hop(cac, lambda c: not c["am_tinh"]),
        "duong_tinh_ngang_cheo": tong_hop(cac, lambda c: not c["am_tinh"] and c["goc_quay"] in ("ngang", "cheo")),
        "duong_tinh_chinh_dien": tong_hop(cac, lambda c: not c["am_tinh"] and c["goc_quay"] == "chinh_dien"),
        "am_tinh_hit_dat": tong_hop(cac, lambda c: c["am_tinh"]),
    }


def danh_gia_nguon(clip: list[dict], nhom: dict[str, str]) -> dict:
    """Một nguồn khớp: (1) ngưỡng mặc định A05; (2) kiểm tra chéo để riêng từng nhóm;
    (3) ngưỡng tốt nhất trên toàn bộ (lạc quan, chỉ để tham khảo)."""
    cac_ts = cac_bo_tham_so()
    # điểm từng clip với từng bộ tham số — tính một lần
    diem: dict[str, list[dict]] = {}
    for ts in cac_ts + [MAC_DINH]:
        k = khoa_tham_so(ts)
        if k in diem:
            continue
        diem[k] = [{**c["meta"], **cham_clip(c["t"], mat_na_du_doan(c["kps"], c["fps"], **ts), c["that"], c["bo"])}
                   for c in clip]

    mac_dinh = diem[khoa_tham_so(MAC_DINH)]
    # kiểm tra chéo: với mỗi nhóm, chọn bộ tham số F1 cao nhất trên các nhóm còn lại
    cac_nhom = sorted(set(nhom.values()))
    du_doan_cheo = [None] * len(clip)
    da_chon = {}
    for g in cac_nhom:
        trong = [i for i, c in enumerate(clip) if nhom[c["meta"]["file"]] != g]
        tot = max(cac_ts, key=lambda ts: (f1_gop([diem[khoa_tham_so(ts)][i] for i in trong]),
                                          -abs(ts["toc_do_max"] - 0.3)))  # hoà điểm: ưu tiên giữa lưới
        da_chon[g] = khoa_tham_so(tot)
        for i, c in enumerate(clip):
            if nhom[c["meta"]["file"]] == g:
                du_doan_cheo[i] = {**diem[khoa_tham_so(tot)][i], "tham_so": khoa_tham_so(tot)}
    tot_toan_bo = max(cac_ts, key=lambda ts: f1_gop(diem[khoa_tham_so(ts)]))
    dem_chon: dict[str, int] = {}
    for k in da_chon.values():
        dem_chon[k] = dem_chon.get(k, 0) + 1
    return {
        "mac_dinh_a05": {"tham_so": khoa_tham_so(MAC_DINH), "tong": bang_tong(mac_dinh), "theo_clip": mac_dinh},
        "kiem_tra_cheo_theo_nguoi": {
            "so_nhom": len(cac_nhom), "tham_so_chon_moi_nhom": da_chon,
            "so_lan_chon": dict(sorted(dem_chon.items(), key=lambda x: -x[1])),
            "tong": bang_tong(du_doan_cheo), "theo_clip": du_doan_cheo,
        },
        "tot_nhat_toan_bo_lac_quan": {"tham_so": khoa_tham_so(tot_toan_bo),
                                     "tong": bang_tong(diem[khoa_tham_so(tot_toan_bo)])},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nhan", type=Path, default=NHAN_MAC_DINH)
    ap.add_argument("--ra", type=Path, default=KET_QUA_MAC_DINH)
    ap.add_argument("--video-thay", type=Path, help="thư mục bản sao video cùng tên (ưu tiên nếu có)")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--lam-lai", action="store_true", help="bỏ cache keypoint, trích lại")
    args = ap.parse_args(argv)

    nhan = doc_nhan(args.nhan)
    nhom = nhom_clip(nhan)
    thu_cache = cache_dir("plank_s6") / "buoc_nguyen"
    bat_dau = time.time()
    clip_theo_nguon: dict[str, list[dict]] = {n: [] for n in NGUON_KHOP}
    for i, (file, c) in enumerate(nhan.items()):
        video = tim_video(file, c["nguon"], args.video_thay)
        khop = lay_khop(video, args.device, thu_cache, args.lam_lai)
        for nguon in NGUON_KHOP:
            t, kps = np.asarray(khop[nguon]["t"]), np.asarray(khop[nguon]["kps17"])
            fps = 1.0 / float(np.median(np.diff(t)))
            that, bo = mat_na_nhan(t, c["doan"])
            clip_theo_nguon[nguon].append({
                "t": t, "kps": kps, "fps": fps, "that": that, "bo": bo,
                "meta": {"file": file, "nguon_video": c["nguon"], "ma_nguoi": c["ma_nguoi"],
                         "nhom": nhom[file], "goc_quay": c["goc_quay"], "am_tinh": not c["doan"],
                         "fps": round(fps, 2)},
            })
        print(f"[{i:02d}] {file[:40]} — {len(t)} khung, {fps:.2f} fps", flush=True)

    ket_qua: dict = {
        "cau_hinh": {
            "fps_muc_tieu": FPS_MUC_TIEU, "lay_mau": "bước nguyên round(fps_goc/10)", "canh_toi_da": CANH_TOI_DA,
            "file_nhan": str(args.nhan.relative_to(REPO_GOC)) if args.nhan.is_relative_to(REPO_GOC) else str(args.nhan),
            "luoi_tham_so": {k: list(v) for k, v in LUOI.items()}, "mac_dinh_a05": MAC_DINH,
            "chon_tham_so": "F1 khung gộp (mẫu âm tính vào báo nhầm), kiểm tra chéo để riêng từng người; "
                            "mẫu âm chia xen kẽ 2 nhóm AM1/AM2",
            "min_hold_s": 1.0, "gap_s": 0.5,
        },
        "so_clip": {"duong_tinh": sum(1 for c in nhan.values() if c["doan"]),
                    "am_tinh": sum(1 for c in nhan.values() if not c["doan"]),
                    "so_nhom": len(set(nhom.values()))},
    }
    for nguon in NGUON_KHOP:
        ket_qua[nguon] = danh_gia_nguon(clip_theo_nguon[nguon], nhom)
    am = [c for c in clip_theo_nguon[NGUON_KHOP[0]] if c["meta"]["am_tinh"]]
    ket_qua["phut_am_tinh"] = round(sum(c["t"].size / c["fps"] for c in am) / 60, 2)
    ket_qua["thoi_gian_chay_s"] = round(time.time() - bat_dau, 1)
    args.ra.parent.mkdir(parents=True, exist_ok=True)
    args.ra.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=1), encoding="utf-8")
    for nguon in NGUON_KHOP:
        for che_do in ("mac_dinh_a05", "kiem_tra_cheo_theo_nguoi", "tot_nhat_toan_bo_lac_quan"):
            print(nguon, che_do, json.dumps(ket_qua[nguon][che_do]["tong"], ensure_ascii=False))
    print(f"→ {args.ra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
