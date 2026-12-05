"""E0 — mốc MediaPipe Pose trên Penn Action test (PCK@0.2, MAE góc, FPS).

Chạy MediaPipe Pose Landmarker (model FULL, CPU) trên khung ảnh Penn Action thuộc
TẬP TEST chính thức (3 lớp squat / pushup / jumpingjack), MỖI CHUỖI một landmarker
VIDEO mới, timestamp = ``i * 1000 / fps`` (KINH_NGHIEM A.2/R-20 — dùng
``fitcoach.pose.mediapipe_backend.run_clip``).

Đo và ghi ``reports/results/E0_mediapipe_penn.json``:
- PCK@0.2 chuẩn hoá bbox GT (từ .mat Penn — ĐO: định dạng x1,y1,x2,y2): tổng +
  từng khớp + từng lớp. PCK chính chỉ tính khớp COCO-17 có nhãn CHUẨN của Penn
  (khớp 5–16); khớp 0 (nose ↔ head Penn) là XẤP XỈ → loại khỏi PCK chính và
  BÁO RIÊNG ``pck_head`` theo phiếu.
- MAE góc gối / hông / khuỷu / vai (qua ``fitcoach.pose.metrics.angle_mae``).
- Tỉ lệ khung không phát hiện người (detected = False).
- FPS: số khung / tổng thời gian xử lý (gồm cả đọc ảnh khung — ghi rõ
  ``fps_e2e``); kèm cấu hình máy (CPU, số luồng, model, phiên bản mediapipe).

Ví dụ:
    python -X utf8 scripts/pose/eval_mediapipe_penn.py            # đầy đủ 280 chuỗi
    python -X utf8 scripts/pose/eval_mediapipe_penn.py --max-seq 6  # thử nhanh

LƯU Ý Windows (KINH_NGHIEM §B — bẫy A02): MediaPipe Tasks crash nếu thư mục làm
việc có ký tự Unicode → chạy script với CWD thuần ASCII (ví dụ ``cd /d
E:\\fitcoach_data`` trước khi chạy).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np

from fitcoach.data.penn_action import load_sequence
from fitcoach.pose.keypoints import COCO17, FLIP_PAIRS, mp33_to_coco17, penn13_to_coco17
from fitcoach.pose.mediapipe_backend import MODEL_NAME, make_landmarker, mediapipe_version
from fitcoach.pose.metrics import angle_mae, pck

# Thứ tự lớp chính của đề tài (đề xuất 01: squat / push-up / jumping-jack).
THU_TU_LOP = ("squat", "pushup", "jumpingjack")

# PCK chính chỉ tính khớp COCO-17 có nhãn CHUẨN của Penn Action (khớp 5–16 qua
# ánh xạ PENN13_TO_COCO17). Khớp 0 (nose) là xấp xỉ của head Penn → loại khỏi
# PCK chính, BÁO RIÊNG (phiếu P07); khớp 1–4 (mắt/tai) Penn không có → vis 0,
# tự bị loại trong pck.
PCK_KHOP_CHINH = tuple(range(5, 17))

# Nhóm MAE góc theo phiếu (gối / hông / khuỷu / vai) — trung bình cặp trái/phải.
MAE_NHOM = {
    "knee": ("l_knee", "r_knee"),
    "hip": ("l_hip", "r_hip"),
    "elbow": ("l_elbow", "r_elbow"),
    "shoulder": ("l_shoulder", "r_shoulder"),
}


def doc_manifest_test(duong_csv: str | Path) -> list[dict]:
    """Đọc manifest Penn Action → các chuỗi TẬP TEST chính thức, sắp theo seq_id.

    Mỗi phần tử ``{"seq_id", "label", "fps"}`` (seq_id tách từ clip_id ``penn:<seq>``).
    """
    ket_qua: list[dict] = []
    with open(duong_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["official_split"] == "test":
                ket_qua.append(
                    {
                        "seq_id": row["clip_id"].split(":", 1)[1],
                        "label": row["label"],
                        "fps": float(row["fps"]),
                    }
                )
    return sorted(ket_qua, key=lambda r: r["seq_id"])


def chon_chuoi_test(rows: list[dict], max_seq: int | None = None) -> list[dict]:
    """Chọn tối đa ``max_seq`` chuỗi theo VÒNG TRÒN giữa các lớp (thứ tự ``THU_TU_LOP``).

    Giữ thứ tự ổn định trong từng lớp (``rows`` đã sắp theo seq_id); ``max_seq``
    None hoặc ≥ số chuỗi → trả nguyên danh sách. Chọn vòng tròn để mỗi lần thử
    nhanh vẫn đủ cả 3 lớp (số theo lớp có nghĩa).
    """
    if max_seq is None or max_seq >= len(rows):
        return list(rows)
    if max_seq <= 0:
        return []
    theo_lop = {lop: [r for r in rows if r["label"] == lop] for lop in THU_TU_LOP}
    ket_qua: list[dict] = []
    buoc = 0
    while len(ket_qua) < max_seq:
        da_them = False
        for lop in THU_TU_LOP:
            if len(ket_qua) >= max_seq:
                break
            if buoc < len(theo_lop[lop]):
                ket_qua.append(theo_lop[lop][buoc])
                da_them = True
        if not da_them:
            break
        buoc += 1
    return ket_qua


def gt_coco17_cho_chuoi(seq: dict) -> dict:
    """GT Penn Action → COCO-17 cho một chuỗi.

    Trả ``{"gt17" (T,17,3) (x,y,vis 0/1), "bbox" (T,4) (x1,y1,x2,y2),
    "frames" list[Path]}``:
    - gt17 qua ``penn13_to_coco17`` (head → nose là XẤP XỈ; mắt/tai vis 0).
    - bbox từ .mat (ĐO trên dữ liệu thật 2026-11-18: định dạng x1,y1,x2,y2 —
      bao khớp với viền đối xứng); khung không có bbox hợp lệ → hộp bao khớp
      CÓ NHÃN của khung đó; khung không khớp nào có nhãn → (0,0,0,0) (scale 0
      → tự bị bỏ trong ``pck``).
    ``seq`` có thể chứa ``root`` (thư mục Penn Action — cho test dữ liệu giả).
    """
    du_lieu = load_sequence(seq["seq_id"], seq.get("root"))
    joints = du_lieu["joints"]  # (T, 13, 2) float32
    vis13 = du_lieu["visibility"].astype(np.float64)  # (T, 13) 0/1
    T = joints.shape[0]
    gt17 = penn13_to_coco17(joints, vis13)
    bbox_raw = du_lieu["bbox"]  # (T, 4) — có thể đệm NaN (D04)
    bbox_valid = du_lieu["bbox_valid"]
    bbox = np.zeros((T, 4), dtype=np.float64)
    for i in range(T):
        if bbox_valid[i] and np.isfinite(bbox_raw[i]).all():
            bbox[i] = bbox_raw[i]
        else:
            diem = gt17[i][gt17[i][:, 2] > 0][:, :2]
            if diem.shape[0] > 0:
                bbox[i] = (
                    diem[:, 0].min(),
                    diem[:, 1].min(),
                    diem[:, 0].max(),
                    diem[:, 1].max(),
                )
    return {"gt17": gt17, "bbox": bbox, "frames": du_lieu["frames"]}


def tinh_metrics(
    cac_mau: list[dict], thr: float = 0.2, *, can_chinh_lr_mae: bool = False
) -> dict:
    """Gộp metrics từ list mẫu (mỗi mẫu một chuỗi) — hàm thuần numpy, test được.

    Mẫu: ``{"lop", "pred17" (T,17,3) (x,y,conf), "gt17" (T,17,3) (x,y,vis 0/1),
    "gt17_lr" (T,17,3) gt đã ĐỔI CHÉO 6 cặp thân trái/phải (cho bản nới bất
    biến trái/phải), "bbox" (T,4) (x1,y1,x2,y2), "detected" (T,) bool,
    "thoi_gian_infer_s", "thoi_gian_dau_cuoi_s" (float)}``.

    Khung MediaPipe không phát hiện người được ÉP TRƯỢT trước khi ghép mẫu
    (``ep_tru_khong_phat_hien`` — toạ độ lệch xa GT, conf 0): PCK tính là SAI
    với mẫu số giữ nguyên, góc NaN bị bỏ khỏi MAE.

    E0 giữ MAE ghép thẳng. E1 bật ``can_chinh_lr_mae`` để dùng chung lựa chọn
    theo khung của PCK bất biến, đồng thời lưu MAE ghép thẳng để so với E0.
    """
    if not cac_mau:
        raise ValueError("không có mẫu nào để gộp")
    pred = np.concatenate([m["pred17"] for m in cac_mau]).astype(np.float64)
    gt = np.concatenate([m["gt17"] for m in cac_mau]).astype(np.float64)
    bbox = np.concatenate([m["bbox"] for m in cac_mau]).astype(np.float64)
    detected = np.concatenate([np.asarray(m["detected"], dtype=bool) for m in cac_mau])
    N = pred.shape[0]
    vis = gt[:, :, 2].astype(np.float64)

    # PCK chính: loại khớp 0 (nose ↔ head — xấp xỉ, báo riêng).
    vis_chinh = vis.copy()
    vis_chinh[:, 0] = 0.0
    pck_chinh = pck(pred[..., :2], gt[..., :2], vis_chinh, bbox, thr=thr, norm="bbox")

    # Khớp đầu báo riêng: pred nose (COCO 0) so với GT head Penn (cột 0 gt17).
    pck_head = pck(
        pred[:, [0], :2], gt[:, [0], :2], vis[:, [0]], bbox, thr=thr, norm="bbox"
    )

    # BẢN NỚI — PCK bất biến trái/phải (chỉ đạo leader P07 lần 2 mục 2; sửa theo
    # phản hồi checker lần 2 [nặng]): chọn cách ghép TỐT HƠN THEO TỪNG KHUNG
    # (a thẳng / b đổi chéo) trên 12 khớp thân, CHẤM MỖI CÁCH bằng visibility đi
    # cùng nhãn của chính nó (doi_cho_trai_phai_than đổi cả vis — 13,655/18,271
    # khung test có ít nhất một cặp vis bất đối xứng) và KHÔNG gồm khớp đầu
    # (nose không đổi chéo — pck_head đã báo riêng) → mẫu số khớp với pck_n của
    # bản thẳng. Khung mất người: pred đã ép trượt (ep_tru) → cả hai cách đều
    # trượt. KHÔNG dùng được lúc chạy thật — chỉ là trần tham chiếu.
    gt_lr = np.concatenate([m["gt17_lr"] for m in cac_mau]).astype(np.float64)
    vis_b = gt_lr[:, :, 2].astype(np.float64)
    scales = np.maximum(bbox[:, 2] - bbox[:, 0], bbox[:, 3] - bbox[:, 1])
    vis_a_than = vis.copy()
    vis_a_than[:, 0] = 0.0  # loại nose khỏi bản nới (chỉ 12 khớp thân)
    vis_b_than = vis_b.copy()
    vis_b_than[:, 0] = 0.0
    scales_khop = scales[:, None]
    sai_a = np.linalg.norm(pred[:, :, :2] - gt[:, :, :2], axis=2)
    sai_b = np.linalg.norm(pred[:, :, :2] - gt_lr[:, :, :2], axis=2)
    # Leader sửa sau BLOCKED (phản hồi checker lần 3 [vừa]): khung mất người bị
    # buộc trượt bằng CỜ ``detected`` ở CẢ HAI cách ghép — không dựa vào việc dịch
    # toạ độ của ep_tru (toạ độ dịch có thể trùng GT đã đổi bên). Mẫu số = số khớp
    # thân có nhãn của cách được chọn (scale > 0, như ``pck``) — không đổi.
    phat_hien = detected[:, None]
    scale_ok = scales_khop > 0
    co_nhan_a = (vis_a_than > 0) & scale_ok
    co_nhan_b = (vis_b_than > 0) & scale_ok
    dung_a = (sai_a <= thr * scales_khop) & co_nhan_a & phat_hien
    dung_b = (sai_b <= thr * scales_khop) & co_nhan_b & phat_hien
    chon_b = dung_b.sum(axis=1) > dung_a.sum(axis=1)
    dung_chon = np.where(chon_b[:, None], dung_b, dung_a)
    n_lrb = int(np.where(chon_b[:, None], co_nhan_b, co_nhan_a).sum())
    pck_lrb = {
        "mean": float(dung_chon.sum() / n_lrb) if n_lrb > 0 else float("nan"),
        "n": n_lrb,
    }

    mae_thang = angle_mae(pred, gt)
    mae = mae_thang
    mae_bo_sung = {}
    if can_chinh_lr_mae:
        # Hoà thì giữ ghép thẳng, đúng như PCK bất biến. Đổi cả toạ độ và vis.
        gt_chon = np.where(chon_b[:, None, None], gt_lr, gt)
        mae = angle_mae(pred, gt_chon)
        # Confidence SimCC là đỉnh softmax, khác thang độ tin cậy MediaPipe.
        # Đo thêm hình học trên các điểm dự đoán hữu hạn, vẫn bỏ khung mất hộp.
        pred_hinh_hoc = pred.copy()
        pred_hinh_hoc[:, :, 2] = phat_hien & np.isfinite(pred[:, :, :2]).all(axis=2)
        mae_hinh_hoc = angle_mae(pred_hinh_hoc, gt_chon)
        mae_bo_sung = {
            "mae_goc_thang_mean": mae_thang["mean"],
            "mae_goc_thang_per_angle": mae_thang["per_angle"],
            "mae_goc_hinh_hoc_mean": mae_hinh_hoc["mean"],
            "mae_goc_hinh_hoc_per_angle": mae_hinh_hoc["per_angle"],
        }
    nhom: dict[str, float] = {}
    for ten, (a, b) in MAE_NHOM.items():
        cap = [mae["per_angle"].get(a, float("nan")), mae["per_angle"].get(b, float("nan"))]
        hop_le = [v for v in cap if np.isfinite(v)]
        nhom[ten] = float(np.mean(hop_le)) if hop_le else float("nan")

    thoi_gian_infer = float(sum(m["thoi_gian_infer_s"] for m in cac_mau))
    thoi_gian_dau_cuoi = float(sum(m["thoi_gian_dau_cuoi_s"] for m in cac_mau))
    return {
        "so_khung": int(N),
        "pck_mean": float(pck_chinh["mean"]),
        # per_joint theo thứ tự COCO17 (khớp không có mẫu → NaN → null khi ghi json)
        "pck_per_joint": [float(v) for v in pck_chinh["per_joint"]],
        "pck_n": int(pck_chinh["n"]),
        "pck_head": float(pck_head["mean"]),
        "pck_head_n": int(pck_head["n"]),
        "pck_lr_bat_bien": float(pck_lrb["mean"]),
        "pck_lr_bat_bien_n": int(pck_lrb["n"]),
        "so_khung_chon_b": int(chon_b.sum()),
        "so_khung_chon_a": int(N - int(chon_b.sum())),
        "mae_goc_mean": float(mae["mean"]),
        "mae_goc_per_angle": {k: float(v) for k, v in mae["per_angle"].items()},
        "mae_goc_nhom": nhom,
        **mae_bo_sung,
        "ti_le_khung_chua_phat_hien": float(1.0 - detected.mean()) if N > 0 else float("nan"),
        # FPS đo 2 mức, tên rõ (chỉ đạo leader P07 lần 2 mục 4):
        "fps_infer": float(N / thoi_gian_infer) if thoi_gian_infer > 0 else float("nan"),
        "fps_dau_cuoi": float(N / thoi_gian_dau_cuoi) if thoi_gian_dau_cuoi > 0 else float("nan"),
        "thoi_gian_infer_s": thoi_gian_infer,
        "thoi_gian_dau_cuoi_s": thoi_gian_dau_cuoi,
        "ten_khop": list(COCO17),
    }


# 6 cặp trái/phải THÂN COCO (vai/khuỷu/cổ tay/hông/gối/cổ chân) — chỉ số đứng
# trước (left_) và đứng sau (right_) theo FLIP_PAIRS (bỏ cặp mắt/tai 1–4).
CAP_THAN_LR = tuple(cap for cap in FLIP_PAIRS if cap[0] >= 5)


def doi_cho_trai_phai_than(gt17: np.ndarray) -> np.ndarray:
    """Đổi chéo 6 cặp trái/phải THÂN trên (..., 17, 3) — chỉ đổi NHÃN bên
    trái↔phải, KHÔNG đảo toạ độ x (dùng cho bản nới bất biến trái/phải)."""
    ket_qua = gt17.copy()
    for i, j in CAP_THAN_LR:
        ket_qua[..., i, :] = gt17[..., j, :]
        ket_qua[..., j, :] = gt17[..., i, :]
    return ket_qua


def ep_tru_khong_phat_hien(pred17, gt17, bbox, detected):
    """Khung MediaPipe KHÔNG phát hiện người → ép dự đoán TRƯỢT PCK cho mọi khớp
    có nhãn (phản hồi [nhẹ] checker lần 1: toạ độ (0,0) của khung mất người
    không được tính đúng khi GT gần gốc) — dịch toạ độ pred đi một khoảng lớn
    hơn nhiều ngưỡng (2 × cạnh dài bbox + 100 px) so với GT; giữ conf = 0 để
    góc trở thành NaN và bị bỏ khỏi MAE. Nhãn hợp lệ vẫn nằm trong mẫu số
    của PCK (thân lẫn khớp đầu)."""
    pred = np.asarray(pred17).copy()
    chua = ~np.asarray(detected, dtype=bool)
    for i in np.flatnonzero(chua):
        canh = max(bbox[i][2] - bbox[i][0], bbox[i][3] - bbox[i][1], 1.0)
        offset = 2.0 * canh + 100.0
        pred[i, :, :2] = gt17[i, :, :2] + offset
        pred[i, :, 2] = 0.0
    return pred


def chay_clip_do_thoi_gian(cac_khung, fps):
    """Chạy MỘT chuỗi qua MediaPipe Pose, đo thời gian TỪNG GIAI ĐOẠN.

    Logic giống ``run_clip`` của A02 (ĐỌC): mỗi chuỗi một landmarker VIDEO mới,
    timestamp = ``i * 1000 / fps`` tăng ngặt (int ms), ảnh BGR→RGB qua
    ``mp.Image(SRGB)``, đầu ra ``mp33_to_coco17`` nhân width/height ảnh gốc →
    (T, 17, 3) pixel + ``detected`` (T,). Khác: đo riêng 4 giai đoạn để FPS chỉ
    bao quanh SUY LUẬN (chỉ đạo leader P07 lần 2 mục 4):
      ``t_doc`` đọc ảnh JPEG · ``t_prep`` cvtColor + mp.Image ·
      ``t_infer`` detect_for_video (suy luận) · ``t_map`` ánh xạ nhãn + nhân pixel.
    Tạo/đóng landmarker KHÔNG nằm trong bất kỳ bộ đếm nào.
    """
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    import mediapipe as mp  # import trễ — nặng

    landmarker = make_landmarker("video", 1)
    T = len(cac_khung)
    kps17 = np.zeros((T, 17, 3), dtype=np.float32)
    detected = np.zeros(T, dtype=bool)
    t_doc = t_prep = t_infer = t_map = 0.0
    ts_int_truoc = -1
    try:
        for i, duong in enumerate(cac_khung):
            t0 = time.perf_counter()
            img = cv2.imread(str(duong))
            if img is None:
                raise RuntimeError(f"Không đọc được khung ảnh: {duong}")
            t_doc += time.perf_counter() - t0
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            anh_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t_prep += time.perf_counter() - t0
            ts_ms = i * 1000.0 / float(fps)
            ts_int = int(round(ts_ms))
            if ts_int <= ts_int_truoc:
                raise ValueError(
                    f"timestamp int trùng/tụt ({ts_int} sau {ts_int_truoc}) — fps quá cao ({fps})"
                )
            ts_int_truoc = ts_int
            t0 = time.perf_counter()
            kq = landmarker.detect_for_video(anh_mp, ts_int)
            t_infer += time.perf_counter() - t0
            t0 = time.perf_counter()
            cac_diem = getattr(kq, "pose_landmarks", None)
            cao, rong = img.shape[:2]
            if cac_diem:
                detected[i] = True
                lm = cac_diem[0]  # num_poses=1 → đúng 1 người
                toa_do = np.array([[p.x, p.y] for p in lm], dtype=np.float64)
                tin_cay = np.array([p.visibility for p in lm], dtype=np.float64)
                kps17[i] = mp33_to_coco17(toa_do, tin_cay)
                kps17[i, :, 0] *= rong  # chuẩn hoá → pixel ảnh gốc
                kps17[i, :, 1] *= cao
            t_map += time.perf_counter() - t0
    finally:
        dong = getattr(landmarker, "close", None)
        if callable(dong):
            dong()
    return {
        "kps17": kps17,
        "detected": detected,
        "t_doc": t_doc,
        "t_prep": t_prep,
        "t_infer": t_infer,
        "t_map": t_map,
    }


def _so_json(gia_tri):
    """Chuyển giá trị sang kiểu JSON an toàn: NaN/inf → None, mảng → list."""
    if isinstance(gia_tri, dict):
        return {k: _so_json(v) for k, v in gia_tri.items()}
    if isinstance(gia_tri, (list, tuple)):
        return [_so_json(v) for v in gia_tri]
    if isinstance(gia_tri, np.ndarray):
        return _so_json(gia_tri.tolist())
    if isinstance(gia_tri, (np.floating, float)):
        v = float(gia_tri)
        return v if np.isfinite(v) else None
    if isinstance(gia_tri, np.integer):
        return int(gia_tri)
    return gia_tri


def thong_tin_may(thr: float) -> dict:
    """Cấu hình máy + môi trường chạy (ghi vào json làm bằng chứng ĐO).

    Số luồng MediaPipe: API Python không cho truy xuất số luồng XNNPACK dùng →
    ghi UNKNOWN (chỉ đạo leader P07 lần 2 mục 4).
    """
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "so_bo_xu_ly_logic": os.cpu_count(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "luong_mediapipe": "UNKNOWN — API Python MediaPipe không cho truy xuất số luồng (XNNPACK tự quản)",
        "mediapipe": mediapipe_version(),
        "model": MODEL_NAME,
        "model_full": True,
        "device": "cpu",
        "pck_thr": thr,
        "pck_norm": "bbox",
        "pck_lr_bat_bien_mo_ta": (
            "BẢN NỚI — PCK bất biến trái/phải: chọn cách ghép tốt hơn THEO TỪNG KHUNG "
            "(a = ánh xạ thẳng, b = đổi chéo 6 cặp thân trái/phải) trên 12 khớp thân, "
            "chấm mỗi cách bằng visibility đi cùng nhãn của chính nó, KHÔNG gồm khớp "
            "đầu (nose không đổi chéo — báo riêng); KHÔNG dùng được lúc chạy thật, "
            "chỉ là trần tham chiếu. Lợi ích đổi chéo khác nhau giữa các chuỗi/lớp "
            "(ĐO ở reports/results/penn_lr_convention.json — script "
            "scripts/pose/check_penn_lr.py): đổi chéo tốt hơn 71.8% chuỗi test có kết "
            "luận < 95% → KHÔNG sửa ánh xạ chung PENN13_TO_COCO17 (chỉ đạo leader "
            "P07 lần 2 mục 2); quan hệ với hướng người thực (mặt/lưng/nghiêng) "
            "UNKNOWN — nhóm 'co_mat' chỉ là tín hiệu độ tin cậy mặt MediaPipe"
        ),
        "fps_do_gi": (
            "fps_infer = chỉ detect_for_video (suy luận, không gồm đọc ảnh / ánh xạ nhãn / "
            "tạo-đóng landmarker); fps_dau_cuoi = toàn chuỗi kể cả đọc ảnh + tạo-đóng "
            "landmarker + ánh xạ nhãn"
        ),
    }


def bo_dau_khung(cac_khung):
    """Sinh khung BGR từ list Path — cv2.imread (path FITCOACH_DATA không dấu)."""
    for p in cac_khung:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Không đọc được khung ảnh: {p}")
        yield img


def tong_hop_theo_lop(
    cac_mau: list[dict], thr: float = 0.2, *, can_chinh_lr_mae: bool = False
) -> tuple[dict, dict]:
    """Tách ``cac_mau`` (một danh sách trộn các lớp) theo trường ``lop`` rồi gộp
    metrics từng lớp — đúng luồng ``main`` dùng (tách hàm để test được, leader sửa
    sau BLOCKED: phản hồi [nhẹ] checker lần 3). Trả về ``(theo_lop, so_chuoi_lop)``."""
    theo_lop: dict[str, dict] = OrderedDict()
    so_chuoi_lop: dict[str, int] = OrderedDict()
    for lop in sorted({m["lop"] for m in cac_mau}):
        cua_lop = [m for m in cac_mau if m["lop"] == lop]
        theo_lop[lop] = tinh_metrics(cua_lop, thr, can_chinh_lr_mae=can_chinh_lr_mae)
        so_chuoi_lop[lop] = len(cua_lop)
    return theo_lop, so_chuoi_lop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-seq", type=int, default=None, help="chỉ chạy N chuỗi (thử nhanh)")
    ap.add_argument(
        "--out",
        default=None,
        help="file json kết quả (mặc định: reports/results/E0_mediapipe_penn.json; "
        "khi có --max-seq mà không --out: reports/results/_E0_thu.json — KHÔNG ghi đè "
        "json chính thức, phản hồi [nhẹ] checker lần 2)",
    )
    ap.add_argument("--thr", type=float, default=0.2, help="ngưỡng PCK (mặc định 0.2)")
    ap.add_argument(
        "--threads", type=int, default=None, help="đặt số luồng CPU (OMP/MKL/cv2); mặc định giữ nguyên"
    )
    ap.add_argument(
        "--manifest", default=None, help="file manifest (mặc định FITCOACH_DATA/manifests/penn_action.csv)"
    )
    ap.add_argument(
        "--mae-day-du", action="store_true",
        help="báo thêm MAE góc ghép trái/phải và MAE hình học (mọi khớp hữu hạn) như E1; "
        "cần --out riêng để không ghi đè E0 chính thức",
    )
    args = ap.parse_args()
    if args.mae_day_du and args.out is None:
        ap.error("--mae-day-du cần --out riêng (không ghi đè E0_mediapipe_penn.json)")

    if args.threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        os.environ["MKL_NUM_THREADS"] = str(args.threads)
        cv2.setNumThreads(args.threads)

    from fitcoach.paths import data_root

    manifest = Path(args.manifest) if args.manifest else data_root() / "manifests" / "penn_action.csv"
    rows = doc_manifest_test(manifest)
    chon = chon_chuoi_test(rows, args.max_seq)
    print(f"manifest: {manifest} — {len(rows)} chuỗi test, chọn {len(chon)} chuỗi", flush=True)
    if args.out is None:
        args.out = (
            "reports/results/_E0_thu.json"
            if args.max_seq is not None
            else "reports/results/E0_mediapipe_penn.json"
        )
    duong_out = Path(args.out)
    duong_out.parent.mkdir(parents=True, exist_ok=True)

    t_toan = time.perf_counter()
    cac_mau: list[dict] = []
    for i, r in enumerate(chon, 1):
        t0 = time.perf_counter()
        gt = gt_coco17_cho_chuoi(r)
        T = min(gt["gt17"].shape[0], len(gt["frames"]))
        if T < gt["gt17"].shape[0]:
            print(f"  CẢNH BÁO {r['seq_id']}: .mat {gt['gt17'].shape[0]} khung nhưng chỉ có {len(gt['frames'])} file khung", flush=True)
        kq = chay_clip_do_thoi_gian(gt["frames"][:T], r["fps"])
        pred = ep_tru_khong_phat_hien(
            kq["kps17"][:T], gt["gt17"][:T], gt["bbox"][:T], kq["detected"][:T]
        )
        t_clip = time.perf_counter() - t0
        cac_mau.append(
            {
                "lop": r["label"],
                "seq_id": r["seq_id"],
                "pred17": pred,
                "gt17": gt["gt17"][:T],
                "gt17_lr": doi_cho_trai_phai_than(gt["gt17"][:T]),
                "bbox": gt["bbox"][:T],
                "detected": kq["detected"][:T],
                "thoi_gian_infer_s": kq["t_infer"],
                "thoi_gian_dau_cuoi_s": t_clip,
            }
        )
        chua_ph = int((~kq["detected"][:T]).sum())
        fps_infer_clip = T / kq["t_infer"] if kq["t_infer"] > 0 else float("nan")
        print(
            f"[{i}/{len(chon)}] {r['label']} {r['seq_id']}: {T} khung | "
            f"chưa phát hiện {chua_ph} | infer {fps_infer_clip:.1f} fps | "
            f"tổng {time.perf_counter() - t_toan:.0f}s",
            flush=True,
        )

    # E1 so MAE trên mọi khớp hữu hạn (SimCC không có thang tin cậy như MediaPipe);
    # --mae-day-du đo E0 theo cùng cách để so công bằng.
    metrics = tinh_metrics(cac_mau, args.thr, can_chinh_lr_mae=args.mae_day_du)
    theo_lop, so_chuoi_lop = tong_hop_theo_lop(cac_mau, args.thr, can_chinh_lr_mae=args.mae_day_du)

    ket_qua = {
        "cfg": thong_tin_may(args.thr),
        "so_chuoi": len(cac_mau),
        "so_chuoi_theo_lop": so_chuoi_lop,
        "tong": metrics,
        "theo_lop": theo_lop,
        "tong_thoi_gian_s": time.perf_counter() - t_toan,
    }
    with open(duong_out, "w", encoding="utf-8") as f:
        json.dump(_so_json(ket_qua), f, ensure_ascii=False, indent=2)
    print(f"đã ghi {duong_out}", flush=True)
    print("TÓM TẮT:", flush=True)
    print(
        f"  PCK@{args.thr} (bbox, 12 khớp có nhãn chuẩn): {metrics['pck_mean']:.4f} "
        f"(n = {metrics['pck_n']})",
        flush=True,
    )
    print(
        f"  PCK khớp đầu (nose↔head, xấp xỉ): {metrics['pck_head']:.4f} "
        f"(n = {metrics['pck_head_n']})",
        flush=True,
    )
    print(
        f"  PCK bất biến trái/phải (BẢN NỚI — chọn cách ghép tốt hơn theo khung): "
        f"{metrics['pck_lr_bat_bien']:.4f} (n = {metrics['pck_lr_bat_bien_n']}, "
        f"chọn đổi chéo {metrics['so_khung_chon_b']}/{metrics['so_khung_chon_b'] + metrics['so_khung_chon_a']} khung)",
        flush=True,
    )
    print(f"  MAE góc nhóm: {metrics['mae_goc_nhom']}", flush=True)
    print(
        f"  fps_infer: {metrics['fps_infer']:.2f} | fps_dau_cuoi: {metrics['fps_dau_cuoi']:.2f} | "
        f"chưa phát hiện: {metrics['ti_le_khung_chua_phat_hien']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
