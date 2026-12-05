"""Đo quy ước trái/phải của nhãn Penn Action so với MediaPipe (COCO-17 giải phẫu).

CHỈ ĐẠO LEADER P07 lần 2 mục 1 — KHÔNG đoán: chạy MediaPipe Pose (``run_clip``
của A02 — mỗi chuỗi một landmarker VIDEO mới, timestamp = i*1000/fps) trên TOÀN
BỘ 280 chuỗi test + 20 chuỗi train ngẫu nhiên seed 0; với mỗi chuỗi tính PCK@0.2
(bbox) giữa MediaPipe và GT Penn→COCO-17 theo 2 cách:
  (a) ánh xạ thẳng ``penn13_to_coco17`` (nhãn trái/phải giữ nguyên như Penn);
  (b) ánh xạ rồi ĐỔI CHÉO 6 cặp trái/phải thân (vai/khuỷu/cổ tay/hông/gối/cổ chân).
PCK chỉ tính khớp COCO 5–16 (nose là xấp xỉ head — loại; mắt/tai Penn không có).
Khung MediaPipe không phát hiện người được ép TRƯỢT cho cả 2 cách để không thiên
vị cách nào (``ep_tru_khong_phat_hien`` của eval script).

Ghi ``reports/results/penn_lr_convention.json``: số chuỗi (b) tốt hơn / (a) tốt
hơn / hoà, tách theo lớp và theo hướng người suy từ độ tin cậy MẶT của MediaPipe:
"co_mat" (nose HOẶC cả 2 mắt conf ≥ 0.5 ở ≥ 50% khung) / "khong_suy_duoc" —
Penn Action không có nhãn mắt/tai nên LƯNG và NGHIÊNG không phân biệt được từ
nhãn → UNKNOWN theo chỉ đạo leader.

Ví dụ:
    python -X utf8 scripts/pose/check_penn_lr.py              # đầy đủ 300 chuỗi
    python -X utf8 scripts/pose/check_penn_lr.py --max-seq 6  # thử nhanh
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

# Tái dùng các hàm GT / đọc khung / ép trượt của script eval (cùng thư mục).
_DUONG_EVAL = Path(__file__).resolve().parent / "eval_mediapipe_penn.py"
_spec_eval = importlib.util.spec_from_file_location("eval_mediapipe_penn", _DUONG_EVAL)
e0 = importlib.util.module_from_spec(_spec_eval)
_spec_eval.loader.exec_module(e0)

from fitcoach.pose.keypoints import FLIP_PAIRS  # noqa: E402
from fitcoach.pose.mediapipe_backend import MODEL_NAME, mediapipe_version, run_clip  # noqa: E402
from fitcoach.pose.metrics import pck  # noqa: E402

THU_TU_LOP = ("squat", "pushup", "jumpingjack")

# 6 cặp trái/phải THÂN (vai/khuỷu/cổ tay/hông/gối/cổ chân) — bỏ cặp mắt/tai
# (COCO 1–4: Penn không có nhãn, vis 0, đổi chéo vô nghĩa).
CAP_THAN = tuple(cap for cap in FLIP_PAIRS if cap[0] >= 5)

EPSILON_HOA = 1e-9  # PCK theo chuỗi là tỉ số khớp nhị phân — hoà khi chênh đúng 0


def doi_cho_trai_phai(gt17: np.ndarray) -> np.ndarray:
    """Đổi chéo 6 cặp trái/phải THÂN trên (..., 17, 3) — chỉ đổi NHÃN bên
    trái↔phải (khớp i ↔ j của ``CAP_THAN``), KHÔNG đảo toạ độ x."""
    ket_qua = gt17.copy()
    for i, j in CAP_THAN:
        ket_qua[..., i, :] = gt17[..., j, :]
        ket_qua[..., j, :] = gt17[..., i, :]
    return ket_qua


def huong_nguoi(pred17: np.ndarray, nguong: float = 0.5) -> str:
    """NHÓM chuỗi theo TÍN HIỆU ĐO ĐƯỢC: độ tin cậy MẶT của MediaPipe.
    "co_mat" = (nose ≥ ngưỡng HOẶC cả 2 mắt ≥ ngưỡng) ở ≥ 50% số khung;
    "khong_suy_duoc" = phần còn lại. Tên nhóm KHÔNG khẳng định hướng người thực:
    nhãn Penn không có khớp mặt nên quan hệ với hướng người (mặt/lưng/nghiêng)
    là UNKNOWN (phản hồi [vua] checker lần 2 — mô tả theo tín hiệu đo được)."""
    conf = pred17[:, [0, 1, 2], 2].astype(np.float64)
    co_mat_khung = (conf[:, 0] >= nguong) | ((conf[:, 1] >= nguong) & (conf[:, 2] >= nguong))
    return "co_mat" if co_mat_khung.mean() >= 0.5 else "khong_suy_duoc"


def pck_chuoi_khop_than(pred17: np.ndarray, gt17: np.ndarray, bbox: np.ndarray, thr: float) -> dict:
    """PCK@thr (bbox) của chuỗi, chỉ tính 12 khớp thân COCO 5–16 (vis cột 0 = 0)."""
    vis = gt17[:, :, 2].copy()
    vis[:, 0] = 0.0  # nose = xấp xỉ head Penn — loại (chỉ đo 6 cặp thân)
    return pck(pred17[:, :, :2], gt17[:, :, :2], vis, bbox, thr=thr, norm="bbox")


def do_mot_chuoi(r: dict, thr: float) -> dict:
    """Đo một chuỗi: MediaPipe (run_clip) vs GT theo cách (a) thẳng và (b) đổi chéo."""
    gt_gt17 = e0.gt_coco17_cho_chuoi(r)
    T = min(gt_gt17["gt17"].shape[0], len(gt_gt17["frames"]))
    gt_a = gt_gt17["gt17"][:T]
    bbox = gt_gt17["bbox"][:T]
    kq = run_clip(e0.bo_dau_khung(gt_gt17["frames"][:T]), r["fps"])
    # Ép trượt khung không phát hiện SO VỚI GT CÁCH (a) — khoảng lệch lớn hơn
    # nhiều ngưỡng nên cách (b) (đổi nhãn cặp) cũng trượt, không thiên vị.
    pred = e0.ep_tru_khong_phat_hien(kq["kps17"][:T], gt_a, bbox, kq["detected"][:T])
    gt_b = doi_cho_trai_phai(gt_a)
    pck_a = pck_chuoi_khop_than(pred, gt_a, bbox, thr)
    pck_b = pck_chuoi_khop_than(pred, gt_b, bbox, thr)
    if pck_a["n"] == 0 or not math.isfinite(pck_a["mean"]) or not math.isfinite(pck_b["mean"]):
        ket_luan = "khong_ket_luan"
    elif pck_b["mean"] > pck_a["mean"] + EPSILON_HOA:
        ket_luan = "b_tot_hon"
    elif pck_a["mean"] > pck_b["mean"] + EPSILON_HOA:
        ket_luan = "a_tot_hon"
    else:
        ket_luan = "hoa"
    return {
        "seq_id": r["seq_id"],
        "lop": r["label"],
        "so_khung": int(T),
        "so_khung_khong_phat_hien": int((~kq["detected"][:T]).sum()),
        "huong": huong_nguoi(kq["kps17"][:T]),
        "pck_a_mean": float(pck_a["mean"]),
        "pck_b_mean": float(pck_b["mean"]),
        "n": int(pck_a["n"]),
        "ket_luan": ket_luan,
    }


def tong_hop(mau_list: list[dict]) -> dict:
    """Gộp số chuỗi theo kết luận + PCK trung bình của từng cách."""
    dem = Counter(k["ket_luan"] for k in mau_list)
    so_kl = dem["b_tot_hon"] + dem["a_tot_hon"] + dem["hoa"]
    pck_a = [k["pck_a_mean"] for k in mau_list if math.isfinite(k["pck_a_mean"])]
    pck_b = [k["pck_b_mean"] for k in mau_list if math.isfinite(k["pck_b_mean"])]
    return {
        "so_chuoi": len(mau_list),
        "so_b_tot_hon": dem["b_tot_hon"],
        "so_a_tot_hon": dem["a_tot_hon"],
        "so_hoa": dem["hoa"],
        "so_khong_ket_luan": dem["khong_ket_luan"],
        "so_co_ket_luan": so_kl,
        "ti_le_b_tot_hon_trong_co_ket_luan": (dem["b_tot_hon"] / so_kl) if so_kl else None,
        "pck_a_trung_binh": float(np.mean(pck_a)) if pck_a else None,
        "pck_b_trung_binh": float(np.mean(pck_b)) if pck_b else None,
    }


def tong_hop_nhom(mau_list: list[dict]) -> dict:
    """Tổng hợp + tách theo lớp (THU_TU_LOP) và theo hướng người."""
    theo_lop = {}
    for lop in THU_TU_LOP:
        con = [k for k in mau_list if k["lop"] == lop]
        if con:
            theo_lop[lop] = tong_hop(con)
    theo_huong = {}
    for huong in ("co_mat", "khong_suy_duoc"):
        con = [k for k in mau_list if k["huong"] == huong]
        if con:
            theo_huong[huong] = tong_hop(con)
    return {"tong": tong_hop(mau_list), "theo_lop": theo_lop, "theo_huong": theo_huong}


def doc_rows(manifest: str | Path) -> tuple[list[dict], list[dict]]:
    """Đọc manifest → (test, train) mỗi mục {"seq_id", "label", "fps"}, sắp theo seq_id."""
    test: list[dict] = []
    train: list[dict] = []
    with open(manifest, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            muc = {
                "seq_id": row["clip_id"].split(":", 1)[1],
                "label": row["label"],
                "fps": float(row["fps"]),
            }
            (test if row["official_split"] == "test" else train).append(muc)
    return sorted(test, key=lambda r: r["seq_id"]), sorted(train, key=lambda r: r["seq_id"])


def chon_train(train: list[dict], so: int, seed: int) -> list[dict]:
    """Chọn ``so`` chuỗi train ngẫu nhiên (seed cố định) — chỉ đạo leader mục 1."""
    rng = np.random.default_rng(seed)
    vi_tri = rng.choice(len(train), size=min(so, len(train)), replace=False)
    return [train[i] for i in sorted(vi_tri.tolist())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        default=None,
        help="mặc định reports/results/penn_lr_convention.json; có --max-seq mà không --out → "
        "reports/results/_penn_lr_thu.json (không ghi đè json chính thức)",
    )
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--so-train", type=int, default=20, help="số chuỗi train chọn ngẫu nhiên")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=None, help="thử nhanh: tối đa N chuỗi MỖI nhóm")
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    from fitcoach.paths import data_root

    manifest = Path(args.manifest) if args.manifest else data_root() / "manifests" / "penn_action.csv"
    test, train = doc_rows(manifest)
    train_chon = chon_train(train, args.so_train, args.seed)
    if args.max_seq is not None:
        test = test[: args.max_seq]
        train_chon = train_chon[: args.max_seq]
    print(
        f"manifest: {manifest} — test {len(test)} chuỗi, train chọn {len(train_chon)}"
        f" (seed {args.seed})",
        flush=True,
    )

    t_toan = time.perf_counter()
    ket_qua_test: list[dict] = []
    for i, r in enumerate(test, 1):
        ket_qua_test.append(do_mot_chuoi(r, args.thr))
        k = ket_qua_test[-1]
        print(
            f"[test {i}/{len(test)}] {k['lop']} {k['seq_id']}: a = {k['pck_a_mean']:.4f}"
            f" | b = {k['pck_b_mean']:.4f} | {k['huong']} | {k['ket_luan']}"
            f" | tổng {time.perf_counter() - t_toan:.0f}s",
            flush=True,
        )
    ket_qua_train: list[dict] = []
    for i, r in enumerate(train_chon, 1):
        ket_qua_train.append(do_mot_chuoi(r, args.thr))
        k = ket_qua_train[-1]
        print(
            f"[train {i}/{len(train_chon)}] {k['lop']} {k['seq_id']}: a = {k['pck_a_mean']:.4f}"
            f" | b = {k['pck_b_mean']:.4f} | {k['huong']} | {k['ket_luan']}"
            f" | tổng {time.perf_counter() - t_toan:.0f}s",
            flush=True,
        )

    ket_qua = {
        "cfg": {
            "mediapipe": mediapipe_version(),
            "model": MODEL_NAME,
            "device": "cpu",
            "pck_thr": args.thr,
            "pck_norm": "bbox",
            "khop_do": "12 khớp thân COCO 5–16 (6 cặp trái/phải; nose loại vì head xấp xỉ)",
            "cach_a": "ánh xạ thẳng penn13_to_coco17 (nhãn Penn giữ nguyên)",
            "cach_b": "ánh xạ + ĐỔI CHÉO 6 cặp trái/phải thân",
            "huong_nguoi": "NHÓM THEO TÍN HIỆU ĐO ĐƯỢC: 'co_mat' = nose HOẶC cả 2 mắt conf ≥ 0.5 ở ≥ 50% khung (độ tin cậy mặt MediaPipe); 'khong_suy_duoc' = phần còn lại. Quan hệ giữa nhóm này và hướng người thực (mặt/lưng/nghiêng) UNKNOWN — nhãn Penn không có khớp mặt (phản hồi checker lần 2)",
            "so_train_chon": len(train_chon),
            "seed": args.seed,
        },
        "test": tong_hop_nhom(ket_qua_test),
        "train": tong_hop_nhom(ket_qua_train),
        "chuoi": {"test": ket_qua_test, "train": ket_qua_train},
        "tong_thoi_gian_s": time.perf_counter() - t_toan,
    }
    if args.out is None:
        args.out = (
            "reports/results/_penn_lr_thu.json"
            if args.max_seq is not None
            else "reports/results/penn_lr_convention.json"
        )
    duong_out = Path(args.out)
    duong_out.parent.mkdir(parents=True, exist_ok=True)
    with open(duong_out, "w", encoding="utf-8") as f:
        json.dump(e0._so_json(ket_qua), f, ensure_ascii=False, indent=2)
    print(f"đã ghi {duong_out}", flush=True)
    for ten_nhom, khoi in (("test", ket_qua["test"]), ("train", ket_qua["train"])):
        tong = khoi["tong"]
        print(
            f"{ten_nhom}: b_tot_hon {tong['so_b_tot_hon']} / a_tot_hon {tong['so_a_tot_hon']}"
            f" / hoa {tong['so_hoa']} / khong_ket_luan {tong['so_khong_ket_luan']}"
            f" (ti_le_b = {tong['ti_le_b_tot_hon_trong_co_ket_luan']})",
            flush=True,
        )
        for lop, v in khoi["theo_lop"].items():
            print(
                f"  {lop}: b {v['so_b_tot_hon']} / a {v['so_a_tot_hon']} / hoa {v['so_hoa']}"
                f" (ti_le_b = {v['ti_le_b_tot_hon_trong_co_ket_luan']})",
                flush=True,
            )
        for huong, v in khoi["theo_huong"].items():
            print(
                f"  [{huong}]: b {v['so_b_tot_hon']} / a {v['so_a_tot_hon']} / hoa {v['so_hoa']}"
                f" (ti_le_b = {v['ti_le_b_tot_hon_trong_co_ket_luan']})",
                flush=True,
            )


if __name__ == "__main__":
    main()
