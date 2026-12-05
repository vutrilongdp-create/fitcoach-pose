"""Metric pose: PCK@thr, sai số góc khớp (MAE), OKS-AP (bọc pycocotools).

Quy ước chung: pred/gt là mảng (N, K, 2 hoặc 3) — N mẫu, K khớp COCO-17,
toạ độ pixel; vis (N, K) — chỉ khớp vis > 0 được tính (KINH_NGHIEM.md §D).
Mọi metric bỏ qua khớp không có nhãn, không gán vị trí.
"""

from __future__ import annotations

import json

import numpy as np

from fitcoach.pose.keypoints import joint_angles

__all__ = ["pck", "angle_mae", "oks_ap"]

# Chỉ số COCO-17 dùng cho chuẩn hoá "torso": vai trái (5) – hông phải (12).
VAI_TRAI = 5
HONG_PHAI = 12


def _scale_moi_mau(
    gt: np.ndarray, vis: np.ndarray, bbox, norm: str
) -> np.ndarray:
    """Scale chuẩn hoá (N,) cho từng mẫu theo ``norm``."""
    N = gt.shape[0]
    if norm == "bbox":
        if bbox is None:
            # Suy bbox từ khớp CÓ NHÃN của GT (hộp bao); mẫu không có khớp nào
            # có nhãn → scale 0 (bỏ khỏi metric).
            scales = np.zeros(N, dtype=np.float64)
            for i in range(N):
                diem = gt[i][vis[i] > 0][:, :2]
                if diem.shape[0] == 0:
                    continue
                x1, y1 = diem.min(axis=0)
                x2, y2 = diem.max(axis=0)
                scales[i] = max(x2 - x1, y2 - y1)
            return scales
        bbox = np.asarray(bbox, dtype=np.float64).reshape(N, 4)
        return np.maximum(bbox[:, 2] - bbox[:, 0], bbox[:, 3] - bbox[:, 1])
    if norm == "torso":
        # Chỉ dùng khi CẢ vai trái và hông phải có nhãn, toạ độ hữu hạn và
        # khoảng cách dương; ngược lại scale = 0 → mẫu bị bỏ khỏi metric
        # (khớp không có nhãn không được quyết định kết quả).
        co_nhan = (vis[:, VAI_TRAI] > 0) & (vis[:, HONG_PHAI] > 0)
        vec = gt[:, HONG_PHAI, :2] - gt[:, VAI_TRAI, :2]
        do_dai = np.linalg.norm(vec, axis=1)
        hop_le = co_nhan & np.isfinite(do_dai) & (do_dai > 0)
        return np.where(hop_le, do_dai, 0.0)
    raise ValueError(f"norm phải là 'bbox' hoặc 'torso', nhận được {norm!r}")


def pck(
    pred,
    gt,
    vis,
    bbox=None,
    thr: float = 0.2,
    norm: str = "bbox",
) -> dict:
    """PCK@thr: tỉ lệ khớp dự đoán sai số ≤ thr × scale chuẩn hoá.

    Tham số:
        pred, gt: (N, K, 2 hoặc 3) toạ độ pixel (cột thứ 3 nếu có bị bỏ qua);
        vis: (N, K) — khớp vis > 0 mới được tính;
        bbox: (N, 4) = (x1, y1, x2, y2) bbox GT từng mẫu; ``None`` → suy từ
            hộp bao khớp có nhãn của GT;
        thr: ngưỡng (mặc định 0.2);
        norm: "bbox" (max(w, h) của bbox GT — cách phổ biến cho Penn Action)
            hoặc "torso" (khoảng cách vai trái – hông phải).

    Trả về ``{"mean": float, "per_joint": (K,) float có thể NaN, "n": int}``
    — ``n`` là số khớp được tính; per_joint NaN khi một khớp không có mẫu nào.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    vis = np.asarray(vis, dtype=np.float64)
    if gt.ndim != 3 or pred.shape[:2] != gt.shape[:2] or vis.shape[:2] != gt.shape[:2]:
        raise ValueError(
            f"pred/gt phải (N, K, 2|3) và vis (N, K) cùng N, K — "
            f"pred {pred.shape}, gt {gt.shape}, vis {vis.shape}"
        )
    scales = _scale_moi_mau(gt, vis, bbox, norm)
    sai = np.linalg.norm(pred[:, :, :2] - gt[:, :, :2], axis=2)  # (N, K)
    co_nhan = vis > 0
    hop_le = co_nhan & (scales[:, None] > 0)  # mẫu scale 0 → bỏ
    dung = (sai <= thr * scales[:, None]) & hop_le
    n = int(hop_le.sum())
    K = gt.shape[1]
    per_joint = np.full(K, np.nan)
    for k in range(K):
        so = int(hop_le[:, k].sum())
        if so > 0:
            per_joint[k] = dung[:, k].sum() / so
    mean = float(dung.sum() / n) if n > 0 else float("nan")
    return {"mean": mean, "per_joint": per_joint, "n": n}


def angle_mae(pred_kps, gt_kps) -> dict:
    """MAE góc khớp (độ) giữa pred và gt, dùng ``joint_angles`` của keypoints.

    ``pred_kps``/``gt_kps``: (N, 17, 3) = (x, y, vis/conf). Góc NaN ở mẫu nào
    (khớp kém tin cậy / suy biến) bị bỏ khỏi MAE của góc đó. Trả về
    ``{"mean": float, "per_angle": {tên góc: MAE}}``; mean = trung bình các
    MAE góc có giá trị.
    """
    pred_kps = np.asarray(pred_kps, dtype=np.float64)
    gt_kps = np.asarray(gt_kps, dtype=np.float64)
    if pred_kps.shape != gt_kps.shape or pred_kps.shape[-2:] != (17, 3):
        raise ValueError(
            f"pred/gt phải (N, 17, 3) cùng hình — pred {pred_kps.shape}, gt {gt_kps.shape}"
        )
    goc_pred = joint_angles(pred_kps)
    goc_gt = joint_angles(gt_kps)
    per_angle: dict[str, float] = {}
    cac_mae = []
    for ten, goc_g in goc_gt.items():
        p = goc_pred[ten]
        g = goc_g
        hop_le = np.isfinite(p) & np.isfinite(g)
        if not hop_le.any():
            per_angle[ten] = float("nan")
            continue
        mae = float(np.abs(p[hop_le] - g[hop_le]).mean())
        per_angle[ten] = mae
        cac_mae.append(mae)
    mean = float(np.mean(cac_mae)) if cac_mae else float("nan")
    return {"mean": mean, "per_angle": per_angle}


def oks_ap(pred_records, gt_json_path) -> dict:
    """OKS-AP bọc ``pycocotools`` COCOeval (keypoints).

    ``gt_json_path``: json GT định dạng COCO (images / annotations / categories,
    annotation cần keypoints (51 số), bbox, area).
    ``pred_records``: list dự đoán định dạng kết quả COCO — mỗi phần tử
    ``{"image_id", "category_id", "keypoints" (51 số), "score", "bbox"}``.
    [SUY LUẬN — phiếu không cố định định dạng pred, chọn chuẩn COCO results]

    Trả về ``{"AP", "AP50", "AP75", "AR"}`` — AR là AR trung bình qua các
    ngưỡng OKS tại maxDets (COCOeval keypoints mặc định ``maxDets = [20]`` nên
    đây là AR@20); GT/pred rỗng → toàn NaN (không crash).
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    nan_ket_qua = {
        "AP": float("nan"),
        "AP50": float("nan"),
        "AP75": float("nan"),
        "AR": float("nan"),
    }
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    if not gt_data.get("annotations") or not pred_records:
        return nan_ket_qua
    coco_gt = COCO(str(gt_json_path))
    coco_dt = coco_gt.loadRes(list(pred_records))
    ev = COCOeval(coco_gt, coco_dt, iouType="keypoints")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    # AR = AR trung bình qua các ngưỡng OKS tại maxDets — COCOeval keypoints
    # mặc định maxDets = [20] → đây là AR@20 (stats[5]); stats[6] là AR50,
    # KHÔNG phải AR (lỗi v1: nhánh fallback lấy nhầm stats[6]).
    return {
        "AP": float(ev.stats[0]),
        "AP50": float(ev.stats[1]),
        "AP75": float(ev.stats[2]),
        "AR": float(ev.stats[5]),
    }
