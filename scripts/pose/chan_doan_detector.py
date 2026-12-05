r"""Chẩn đoán vì sao detector người yếu: mỗi giả thuyết một phép đo, chỉ ĐO, không sửa mô hình.

Ba phần (bài học đi kèm: docs/hoc/02_CHAN_DOAN_DETECTOR.md):
- A. Thống kê nhãn COCO/Penn (không cần ảnh): người nhỏ, người nằm ngang, hai người trùng ô lưới.
- B. Mô hình trên tập con COCO (cache/coco_det): thước đo có khắt khe không, "không thấy" hay "lệch khung",
     thiếu sức chứa (underfit) hay học vẹt (overfit).
- C. Mô hình trên Penn Action test: lỗi theo hướng người, thí nghiệm xoay ảnh 90°, phân rã lỗi từng khung,
     hình heatmap.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\chan_doan_detector.py

Chỉ chạy một phần (ví dụ phần A, không cần GPU):
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\chan_doan_detector.py --phan A
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.penn_action import load_sequence  # noqa: E402
from fitcoach.paths import REPO_ROOT, cache_dir, data_root, raw_dir  # noqa: E402
from fitcoach.pose.dataset import doc_anh_unicode  # noqa: E402
from fitcoach.pose.detector import (  # noqa: E402
    EVAL_SCORE_THRESHOLD, INPUT_SIZE, SCORE_THRESHOLD, STRIDE, PersonDetector, _dien_tich, _iou, ap50,
    detector_tensor, letterbox, recall_largest,
)
from fitcoach.pose.detector_data import items_for_split, xoay_hop_90, xoay_hop_90_nguoc  # noqa: E402

# Nhóm chiều cao người sau letterbox về 256 px. Một ô lưới rộng 16 px, nên "<16" là người nhỏ hơn một ô.
CANH_H256 = [16, 32, 64, 128]
TEN_H256 = ["<16", "16-32", "32-64", "64-128", ">=128"]
# Nhóm tỉ lệ rộng/cao. Người đứng thường w/h 0,3–0,6; người nằm (push-up, plank) w/h > 1,3.
CANH_WH = [0.5, 0.8, 1.3, 2.0]
TEN_WH = ["<0.5", "0.5-0.8", "0.8-1.3", "1.3-2", ">=2"]
LOAI_LOI = ["a_dung", "b_khong_thay", "c_chon_nham", "d_lech_khung", "e_cho_khac"]


# ---------- Hàm thuần (có test) ----------

def nhom(gia_tri, canh, ten):
    """Xếp một giá trị vào nhóm. Cận dưới thuộc nhóm (16 → "16-32")."""
    return ten[int(np.searchsorted(canh, gia_tri, side="right"))]


def phan_loai_loi(iou_top1, iou_max, co_hop, chua_tam):
    """Xếp một khung vào đúng một loại lỗi, xét theo thứ tự (a) → (e)."""
    if co_hop and iou_top1 >= 0.5:
        return "a_dung"
    if not co_hop:
        return "b_khong_thay"  # không hộp nào đạt ngưỡng app
    if iou_max >= 0.5:
        return "c_chon_nham"  # người đúng có hộp, nhưng hộp điểm cao nhất lại là người/vật khác
    if chua_tam and iou_top1 >= 0.1:
        return "d_lech_khung"  # đúng người nhưng hộp to/nhỏ/lệch quá
    return "e_cho_khac"


def ty_le_phan_tram(series, ten):
    """Phân bố % theo thứ tự nhóm cố định (nhóm trống vẫn có mặt với 0)."""
    dem = series.value_counts()
    return {t: round(100 * float(dem.get(t, 0)) / max(1, len(series)), 2) for t in ten}


# ---------- Phần A: thống kê nhãn ----------

def doc_nguoi_coco(split):
    """Mỗi người (không crowd) một dòng: kích thước ảnh, hộp, h256, w/h."""
    with (raw_dir("coco2017_keypoints") / f"person_keypoints_{split}2017.json").open(encoding="utf-8") as f:
        coco = json.load(f)
    kich_thuoc = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    dong = []
    for a in coco["annotations"]:
        if a.get("iscrowd", 0) or a["category_id"] != 1:
            continue
        x, y, w, h = a["bbox"]
        W, H = kich_thuoc[a["image_id"]]
        dong.append((a["image_id"], W, H, x, y, w, h))
    del coco  # file train ~240 MB, giải phóng sớm vì máy ít RAM ảo
    bang = pd.DataFrame(dong, columns=["image_id", "W", "H", "x", "y", "w", "h"])
    bang["h256"] = bang["h"] * INPUT_SIZE / bang[["W", "H"]].max(axis=1)
    bang["wh"] = bang["w"] / bang["h"].clip(lower=1e-6)
    return bang


def trung_o(bang_val):
    """% người có ô tâm 16×16 trùng người khác, và % người mất đích size (encode_targets chỉ giữ người to nhất)."""
    # Lọc giống items_from_coco: kẹp vào ảnh, bỏ cạnh < 8 px.
    x1, y1 = bang_val["x"].clip(lower=0), bang_val["y"].clip(lower=0)
    x2 = np.minimum(bang_val["W"], bang_val["x"] + bang_val["w"])
    y2 = np.minimum(bang_val["H"], bang_val["y"] + bang_val["h"])
    giu = ((x2 - x1) >= 8) & ((y2 - y1) >= 8)
    s = INPUT_SIZE / bang_val[["W", "H"]].max(axis=1)
    pad_x, pad_y = (INPUT_SIZE - bang_val["W"] * s) / 2, (INPUT_SIZE - bang_val["H"] * s) / 2
    o = pd.DataFrame({
        "image_id": bang_val["image_id"],
        "ix": (((x1 + x2) / 2 * s + pad_x) // STRIDE).clip(upper=INPUT_SIZE // STRIDE - 1),
        "iy": (((y1 + y2) / 2 * s + pad_y) // STRIDE).clip(upper=INPUT_SIZE // STRIDE - 1),
    })[giu]
    k = o.groupby(["image_id", "ix", "iy"])["ix"].transform("size")  # số người cùng ô với mỗi người
    n = len(o)
    return {"so_nguoi": n,
            "pt_trung_o": round(100 * float((k > 1).sum()) / n, 2),
            # Ô có k người thì k − 1 người mất đích size; chia đều (k − 1)/k cho từng người rồi cộng lại.
            "pt_mat_dich_size": round(100 * float(((k - 1) / k).sum()) / n, 2)}


def phan_a(khung_penn):
    train, val = doc_nguoi_coco("train"), doc_nguoi_coco("val")
    ket_qua = {"A1_h256_pt": {}, "A2_wh_pt": {}}
    for ten, bang in (("coco_train", train), ("coco_val", val)):
        ket_qua["A1_h256_pt"][ten] = ty_le_phan_tram(bang["h256"].map(lambda v: nhom(v, CANH_H256, TEN_H256)), TEN_H256)
    nhom_wh = lambda b: b["wh"].map(lambda v: nhom(v, CANH_WH, TEN_WH))  # noqa: E731
    ket_qua["A2_wh_pt"]["coco_train_moi_nguoi"] = ty_le_phan_tram(nhom_wh(train), TEN_WH)
    ket_qua["A2_wh_pt"]["coco_train_h256>=32"] = ty_le_phan_tram(nhom_wh(train[train["h256"] >= 32]), TEN_WH)
    for lop, b in khung_penn.groupby("lop"):
        ket_qua["A2_wh_pt"][f"penn_{lop}"] = ty_le_phan_tram(nhom_wh(b), TEN_WH)
    # Số tuyệt đối người nằm ngang to rõ trong COCO train: đây là "lượng bài giảng" mạng có cho tư thế nằm.
    to = train[train["h256"] >= 32]
    ket_qua["A2_so_nguoi_coco_train_wh>=1.3_h256>=32"] = int((to["wh"] >= 1.3).sum())
    ket_qua["A3_trung_o_coco_val"] = trung_o(val)

    print("\n== A1. Chiều cao người COCO sau letterbox 256 (% số người) ==")
    print(pd.DataFrame(ket_qua["A1_h256_pt"]).T.to_string())
    print("\n== A2. Tỉ lệ rộng/cao của hộp người (%) ==")
    print(pd.DataFrame(ket_qua["A2_wh_pt"]).T.to_string())
    print("Số người COCO train cao ≥ 32 px và w/h ≥ 1,3:", ket_qua["A2_so_nguoi_coco_train_wh>=1.3_h256>=32"])
    print("\n== A3. Trùng ô lưới 16×16 (COCO val) ==", ket_qua["A3_trung_o_coco_val"])
    return ket_qua


# ---------- Phần B: mô hình trên COCO ----------

def du_doan(det, items):
    """Chạy detector (ngưỡng thấp) trên từng ảnh; trả hộp dự đoán và kích thước ảnh."""
    preds, kich_thuoc = [], []
    for item in items:
        anh = doc_anh_unicode(item["file"])
        preds.append(det.detect(anh))
        kich_thuoc.append(anh.shape[:2])
    return preds, kich_thuoc


def ap50_pycocotools(coco_root, items, preds):
    """AP50 chính thức: pycocotools bỏ qua vùng crowd, không phạt hộp trúng đám đông."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools in rất nhiều dòng
        gt = COCO(str(Path(coco_root) / "annotations_val.json"))
        ket_qua = [{"image_id": int(Path(it["file"]).stem), "category_id": 1, "score": float(b[4]),
                    "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
                   for it, boxes in zip(items, preds) for b in boxes]
        danh_gia = COCOeval(gt, gt.loadRes(ket_qua), "bbox")
        danh_gia.params.catIds = [1]
        danh_gia.params.imgIds = [int(Path(it["file"]).stem) for it in items]
        danh_gia.evaluate()
        danh_gia.accumulate()
        danh_gia.summarize()
    # precision[T, R, K, A, M]: T=0 là IoU 0,5; A = all/small/medium/large; M=2 là maxDets 100.
    p = danh_gia.eval["precision"][0, :, 0, :, 2]
    ap = {ten: float(p[:, a][p[:, a] > -1].mean()) if (p[:, a] > -1).any() else None
          for a, ten in enumerate(["all", "small", "medium", "large"])}
    ap["stats_1"] = float(danh_gia.stats[1])
    return ap


def recall_theo_co(items, preds, kich_thuoc):
    """Mỗi người GT: IoU tốt nhất với hộp ≥0,05 và ≥0,3. Recall ở IoU 0,5 và 0,3 theo nhóm h256."""
    dong = []
    for item, pred, (H, W) in zip(items, preds, kich_thuoc):
        boxes = item["boxes"]
        if not len(boxes):
            continue
        lon_nhat = _dien_tich(boxes).argmax()
        for k, gt in enumerate(boxes):
            h256 = (gt[3] - gt[1]) * INPUT_SIZE / max(W, H)
            dong_k = {"nhom": nhom(h256, CANH_H256, TEN_H256), "lon_nhat": k == lon_nhat}
            for nguong in (EVAL_SCORE_THRESHOLD, SCORE_THRESHOLD):
                p = pred[pred[:, 4] >= nguong]
                dong_k[f"iou_{nguong}"] = float(_iou(gt, p).max()) if len(p) else 0.0
            dong.append(dong_k)
    bang = pd.DataFrame(dong)

    def tom_tat(b):
        out = {"so_nguoi": len(b)}
        for nguong in (EVAL_SCORE_THRESHOLD, SCORE_THRESHOLD):
            for muc in (0.5, 0.3):
                out[f"recall_iou{muc}_diem{nguong}"] = round(float((b[f"iou_{nguong}"] >= muc).mean()), 3)
        return out

    ket_qua = {t: tom_tat(bang[bang["nhom"] == t]) for t in TEN_H256 if (bang["nhom"] == t).any()}
    ket_qua["nguoi_lon_nhat_moi_anh"] = tom_tat(bang[bang["lon_nhat"]])
    ket_qua["tat_ca"] = tom_tat(bang)
    return ket_qua


def phan_b(det, coco_root):
    items_val = items_for_split(coco_root, "val")
    items_train = items_for_split(coco_root, "train")
    det.score_thr = EVAL_SCORE_THRESHOLD
    preds_val, kt_val = du_doan(det, items_val)
    preds_train, _ = du_doan(det, items_train)
    gts_val = [it["boxes"] for it in items_val]
    gts_train = [it["boxes"] for it in items_train]
    ket_qua = {
        "B1_ap50": {"tu_viet": round(ap50(preds_val, gts_val), 4),
                    "pycocotools": {k: (round(v, 4) if v is not None else None)
                                    for k, v in ap50_pycocotools(coco_root, items_val, preds_val).items()}},
        "B2_recall_theo_h256": recall_theo_co(items_val, preds_val, kt_val),
        "B3_train_vs_val": {
            "ap50_train": round(ap50(preds_train, gts_train), 4), "ap50_val": round(ap50(preds_val, gts_val), 4),
            "recall_largest_train": round(recall_largest(preds_train, gts_train), 4),
            "recall_largest_val": round(recall_largest(preds_val, gts_val), 4),
            "so_anh": {"train": len(items_train), "val": len(items_val)}},
    }
    print("\n== B1. AP50 trên", len(items_val), "ảnh val ==", json.dumps(ket_qua["B1_ap50"], ensure_ascii=False))
    print("(Nhóm small/medium/large của pycocotools tính theo diện tích trên ảnh đã co ≤384 px.)")
    print("\n== B2. Recall theo chiều cao người (h256) ==")
    print(pd.DataFrame(ket_qua["B2_recall_theo_h256"]).T.to_string())
    print("\n== B3. Ảnh train (mô hình đã thấy) vs ảnh val ==", ket_qua["B3_train_vs_val"])
    print("Đọc: AP train ≈ AP val → thiếu sức chứa (underfit), train thêm ít tác dụng; "
          "AP train ≫ AP val → học vẹt (overfit).")
    return ket_qua


# ---------- Phần C: Penn Action ----------

def khung_penn_test(moi):
    """Chọn khung giống hệt eval_detector_penn.py để kết quả so chéo được."""
    penn = pd.read_csv(data_root() / "manifests" / "penn_action.csv")
    penn = penn[penn["official_split"] == "test"]
    dong = []
    for _, clip in penn.iterrows():
        seq_id = clip["path"].split("/")[-1]
        seq = load_sequence(seq_id)
        for t in range(0, len(seq["frames"]), moi):
            if not seq["bbox_valid"][t] or not np.isfinite(seq["bbox"][t]).all():
                continue
            x1, y1, x2, y2 = seq["bbox"][t]
            dong.append({"lop": clip["label"], "seq": seq_id, "t": t, "file": seq["frames"][t],
                         "gt": seq["bbox"][t].astype(np.float32), "wh": (x2 - x1) / max(y2 - y1, 1e-6)})
    return pd.DataFrame(dong)


def do_mot_khung(det, anh, gt):
    """Các số đo của một khung ở ngưỡng app 0,3 (và 0,1 cho C5). det phải đặt score_thr = 0,05."""
    boxes = det.detect(anh)
    b03, b01 = boxes[boxes[:, 4] >= SCORE_THRESHOLD], boxes[boxes[:, 4] >= 0.1]
    iou_all = _iou(gt, boxes) if len(boxes) else np.zeros(0)
    out = {"co_hop": len(b03) > 0,
           "iou_max03": float(_iou(gt, b03).max()) if len(b03) else 0.0,
           "iou_max01": float(_iou(gt, b01).max()) if len(b01) else 0.0,
           # Điểm cao nhất trong các hộp chạm đúng người (IoU ≥ 0,3): mạng có "thấy mờ" không.
           "diem_gan_gt": float(boxes[iou_all >= 0.3, 4].max()) if (iou_all >= 0.3).any() else np.nan}
    if len(b03):
        top = b03[0]
        giao = float(_dien_tich(np.array([max(top[0], gt[0]), max(top[1], gt[1]),
                                          min(top[2], gt[2]), min(top[3], gt[3])])))
        cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
        out.update(iou_top1=float(_iou(top, gt[None])[0]), diem_top1=float(top[4]),
                   chua_tam=bool(top[0] <= cx <= top[2] and top[1] <= cy <= top[3]),
                   ioa_gt=giao / max(float(_dien_tich(gt)), 1e-6), ioa_top=giao / max(float(_dien_tich(top)), 1e-6),
                   dt_top_tren_gt=float(_dien_tich(top)) / max(float(_dien_tich(gt)), 1e-6))
    else:
        out.update(iou_top1=0.0, diem_top1=np.nan, chua_tam=False, ioa_gt=0.0, ioa_top=0.0, dt_top_tren_gt=np.nan)
    return out


def do_penn(det, khung):
    """Đo mọi khung: ảnh gốc và ảnh xoay 90° (C2)."""
    det.score_thr = EVAL_SCORE_THRESHOLD
    dong = []
    for i, k in enumerate(khung.itertuples(index=False)):
        anh = doc_anh_unicode(k.file)
        H, W = anh.shape[:2]
        goc = do_mot_khung(det, anh, k.gt)
        # Xoay cả hai chiều: người nằm quay mặt trái hoặc phải, nên một chiều xoay có thể làm người lộn ngược.
        xoay = do_mot_khung(det, cv2.rotate(anh, cv2.ROTATE_90_CLOCKWISE), xoay_hop_90(k.gt, W, H))
        nguoc = do_mot_khung(det, cv2.rotate(anh, cv2.ROTATE_90_COUNTERCLOCKWISE), xoay_hop_90_nguoc(k.gt, W, H))
        dong.append({**goc, "h256": (k.gt[3] - k.gt[1]) * INPUT_SIZE / max(W, H),
                     "loai": phan_loai_loi(goc["iou_top1"], goc["iou_max03"], goc["co_hop"], goc["chua_tam"]),
                     "dung_xoay": xoay["co_hop"] and xoay["iou_top1"] >= 0.5, "co_hop_xoay": xoay["co_hop"],
                     "dung_nguoc": nguoc["co_hop"] and nguoc["iou_top1"] >= 0.5, "co_hop_nguoc": nguoc["co_hop"]})
        if (i + 1) % 500 == 0:
            print(f"  đã đo {i + 1}/{len(khung)} khung", flush=True)
    bang = pd.concat([khung.reset_index(drop=True), pd.DataFrame(dong)], axis=1)
    bang["dung"] = bang["loai"] == "a_dung"
    bang["nhom_wh"] = bang["wh"].map(lambda v: nhom(v, CANH_WH, TEN_WH))
    bang["nhom_h256"] = bang["h256"].map(lambda v: nhom(v, CANH_H256, TEN_H256))
    return bang


def bang_ty_le(bang, cot_nhom, thu_tu):
    """Tỉ lệ đúng (%) và số khung theo nhóm."""
    g = bang.groupby(cot_nhom)["dung"].agg(["size", "mean"])
    return {t: {"so_khung": int(g.loc[t, "size"]), "pt_dung": round(100 * float(g.loc[t, "mean"]), 1)}
            for t in thu_tu if t in g.index}


def tom_tat_penn(bang):
    ket_qua = {"so_khung": len(bang)}
    ket_qua["C1_theo_wh_gop"] = bang_ty_le(bang, "nhom_wh", TEN_WH)
    ket_qua["C1_theo_wh_tung_lop"] = {lop: bang_ty_le(b, "nhom_wh", TEN_WH) for lop, b in bang.groupby("lop")}
    ket_qua["C1_theo_h256_gop"] = bang_ty_le(bang, "nhom_h256", TEN_H256)
    ket_qua["C2_xoay_90"] = {lop: {"so_khung": len(b),
                                   "pt_dung_goc": round(100 * float(b["dung"].mean()), 1),
                                   "pt_dung_xoay_thuan": round(100 * float(b["dung_xoay"].mean()), 1),
                                   "pt_dung_xoay_nguoc": round(100 * float(b["dung_nguoc"].mean()), 1),
                                   # Trần trên: khung đúng ở ít nhất một chiều (≈ chiều làm người đứng thẳng đầu lên).
                                   "pt_dung_mot_trong_hai": round(100 * float((b["dung_xoay"] | b["dung_nguoc"]).mean()), 1),
                                   "pt_khong_thay_goc": round(100 * float((~b["co_hop"]).mean()), 1),
                                   "pt_khong_thay_xoay_thuan": round(100 * float((~b["co_hop_xoay"]).mean()), 1),
                                   "pt_khong_thay_xoay_nguoc": round(100 * float((~b["co_hop_nguoc"]).mean()), 1)}
                             for lop, b in bang.groupby("lop")}
    ket_qua["C3_phan_ra_loi_pt"] = {lop: ty_le_phan_tram(b["loai"], LOAI_LOI) for lop, b in bang.groupby("lop")}
    ket_qua["C3_phan_ra_loi_pt"]["tong"] = ty_le_phan_tram(bang["loai"], LOAI_LOI)

    d = bang[bang["loai"] == "d_lech_khung"]
    to_bao = (d["ioa_gt"] >= 0.9) & (d["dt_top_tren_gt"] >= 1.5)
    nho_trong = (d["ioa_top"] >= 0.9) & (d["dt_top_tren_gt"] <= 0.67)
    ket_qua["C4_trong_loai_d"] = {
        lop: {"so_khung": int(m.sum()), "pt_hop_to_bao_trum": round(100 * float(to_bao[m].mean()), 1),
              "pt_hop_nho_ben_trong": round(100 * float(nho_trong[m].mean()), 1)}
        for lop in sorted(d["lop"].unique()) for m in [d["lop"] == lop]}

    b = bang[bang["loai"] == "b_khong_thay"]
    ket_qua["C5_trong_loai_b"] = {
        "so_khung": len(b),
        "pt_co_hop_diem>=0.1_iou>=0.5": round(100 * float((b["iou_max01"] >= 0.5).mean()), 1) if len(b) else None,
        "pt_co_hop_bat_ky_iou>=0.3": round(100 * float(b["diem_gan_gt"].notna().mean()), 1) if len(b) else None,
        "diem_gan_gt_p50": float(np.nanpercentile(b["diem_gan_gt"], 50)) if b["diem_gan_gt"].notna().any() else None,
        "diem_gan_gt_p90": float(np.nanpercentile(b["diem_gan_gt"], 90)) if b["diem_gan_gt"].notna().any() else None,
    }
    return ket_qua


def in_penn(kq):
    print(f"\n== C. Penn Action test: {kq['so_khung']} khung ==")
    print("C1. % đúng theo w/h (gộp):", kq["C1_theo_wh_gop"])
    for lop, v in kq["C1_theo_wh_tung_lop"].items():
        print(f"    {lop}: {v}")
    print("C1. % đúng theo h256 (gộp):", kq["C1_theo_h256_gop"])
    print("C2. Xoay 90°:")
    print(pd.DataFrame(kq["C2_xoay_90"]).T.to_string())
    print("C3. Phân rã lỗi (%):")
    print(pd.DataFrame(kq["C3_phan_ra_loi_pt"]).T.to_string())
    print("C4. Trong loại d:", kq["C4_trong_loai_d"])
    print("C5. Trong loại b:", kq["C5_trong_loai_b"])


def so_cheo(kq, duong_dan_penn):
    """So tỉ lệ (a) với kết quả eval_detector_penn.py để chắc hai script đo cùng một thứ."""
    if not duong_dan_penn.is_file():
        return
    cu = json.loads(duong_dan_penn.read_text(encoding="utf-8"))["theo_lop"]
    for lop, v in kq["C3_phan_ra_loi_pt"].items():
        if lop in cu:
            lech = v["a_dung"] - 100 * cu[lop]["ty_le_dung"]
            print(f"  so chéo {lop}: {v['a_dung']:.1f}% vs {100 * cu[lop]['ty_le_dung']:.1f}% → "
                  f"{'KHỚP' if abs(lech) < 0.05 else f'LỆCH {lech:+.2f}'}")


# ---------- Hình ----------

def o_hinh(det, anh, gt, chu, heatmap=True):
    """Một ô 256×256: ảnh letterbox, (tuỳ chọn) heatmap, hộp GT xanh lá, hộp top-1 đỏ, chữ ASCII."""
    vuong, scale, pad_x, pad_y = letterbox(anh)
    doi = np.array([scale, scale, scale, scale]), np.array([pad_x, pad_y, pad_x, pad_y])
    gt_lb = gt[:4] * doi[0] + doi[1]
    with torch.inference_mode():
        out = det.model(detector_tensor(vuong)[None].to(det.device))
    hm = torch.sigmoid(out["heatmap"].float())[0, 0].cpu().numpy()
    hm_lon = cv2.resize(hm, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST)
    o = vuong.copy()
    if heatmap:
        mau = cv2.applyColorMap((hm_lon * 255).astype(np.uint8), cv2.COLORMAP_JET)
        o = cv2.addWeighted(o, 0.55, mau, 0.45, 0)
    x1, y1, x2, y2 = (int(v) for v in np.clip(gt_lb, 0, INPUT_SIZE - 1))
    max_hm = float(hm_lon[y1:y2 + 1, x1:x2 + 1].max()) if x2 > x1 and y2 > y1 else 0.0
    cv2.rectangle(o, (x1, y1), (x2, y2), (0, 255, 0), 2)
    boxes = det.detect(anh)
    boxes = boxes[boxes[:, 4] >= SCORE_THRESHOLD]
    if len(boxes):
        tb = [int(v) for v in boxes[0, :4] * doi[0] + doi[1]]
        cv2.rectangle(o, (tb[0], tb[1]), (tb[2], tb[3]), (0, 0, 255), 2)
    for k, dong in enumerate([chu, f"max hm trong GT {max_hm:.2f}"]):
        cv2.putText(o, dong, (4, 14 + 16 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return o


def chon_khung(bang, lop, loai, n):
    """Chọn tất định n khung rải đều, mỗi seq tối đa 1 khung."""
    ung_vien = bang[(bang["lop"] == lop) & (bang["loai"] == loai)].drop_duplicates("seq")
    if not len(ung_vien):
        return ung_vien
    return ung_vien.iloc[np.unique(np.linspace(0, len(ung_vien) - 1, min(n, len(ung_vien))).round().astype(int))]


def luoi(o_list, cot):
    while len(o_list) % cot:
        o_list.append(np.zeros_like(o_list[0]))
    return np.vstack([np.hstack(o_list[i:i + cot]) for i in range(0, len(o_list), cot)])


def ve_hinh(det, bang, thu_muc):
    thu_muc.mkdir(parents=True, exist_ok=True)
    o_list = []
    for _, k in pd.concat([chon_khung(bang, "pushup", "b_khong_thay", 8),
                           chon_khung(bang, "pushup", "a_dung", 4)]).iterrows():
        o_list.append(o_hinh(det, doc_anh_unicode(k["file"]), k["gt"], f"{k['lop']} {k['loai']}"))
    if o_list:
        cv2.imencode(".jpg", luoi(o_list, 4))[1].tofile(str(thu_muc / "c6_heatmap.jpg"))
    o_list = []
    for _, k in chon_khung(bang, "pushup", "b_khong_thay", 4).iterrows():
        anh = doc_anh_unicode(k["file"])
        H, W = anh.shape[:2]
        o_list.append(o_hinh(det, anh, k["gt"], "goc", heatmap=False))
        o_list.append(o_hinh(det, cv2.rotate(anh, cv2.ROTATE_90_CLOCKWISE), xoay_hop_90(k["gt"], W, H),
                             "xoay 90", heatmap=False))
    if o_list:
        cv2.imencode(".jpg", luoi(o_list, 4))[1].tofile(str(thu_muc / "c2_xoay.jpg"))
    print("Hình:", thu_muc)


# ---------- Chạy ----------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Chẩn đoán detector người.")
    parser.add_argument("--ckpt", type=Path, default=data_root() / "models" / "detector" / "run1" / "best.pth")
    parser.add_argument("--moi", type=int, default=5, help="Lấy 1 khung Penn mỗi N khung.")
    parser.add_argument("--coco-root", type=Path, default=cache_dir("coco_det"))
    parser.add_argument("--phan", choices=("A", "B", "C", "all"), default="all")
    args = parser.parse_args(argv)

    ten = args.ckpt.resolve().parent.name
    duong_dan = REPO_ROOT / "reports" / "results" / f"DET_{ten}_chan_doan.json"
    ket_qua = json.loads(duong_dan.read_text(encoding="utf-8")) if duong_dan.is_file() else {}
    ket_qua.update({"ckpt": str(args.ckpt), "moi_n_khung": args.moi})
    khung = khung_penn_test(args.moi)

    if args.phan in ("A", "all"):
        ket_qua["A"] = phan_a(khung)
    if args.phan in ("B", "C", "all"):
        det = PersonDetector.load(args.ckpt, "cuda" if torch.cuda.is_available() else "cpu")
        if args.phan in ("B", "all"):
            ket_qua["B"] = phan_b(det, args.coco_root)
        if args.phan in ("C", "all"):
            bang = do_penn(det, khung)
            ket_qua["C"] = tom_tat_penn(bang)
            in_penn(ket_qua["C"])
            so_cheo(ket_qua["C"], REPO_ROOT / "reports" / "results" / f"DET_{ten}_penn.json")
            ve_hinh(det, bang, REPO_ROOT / "reports" / "figures" / f"det_{ten}")

    duong_dan.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nKết quả:", duong_dan)


if __name__ == "__main__":
    main()
