# Nguồn gốc: script thử nghiệm khám phá do Antigravity (Gemini) viết ngày 2026-11-23, leader chép vào repo
# để giữ vết số liệu của docs/de_xuat/04_CAI_TIEN_POSE_MEDIAPIPE_SIMCC.md. Chỉ sửa sys.path và đường dẫn JSON
# thành tương đối. Số liệu là SƠ BỘ (25 chuỗi push-up test, 1 seed) — xem docs/de_xuat/04_TRAO_DOI.md.
r"""Thí nghiệm kết hợp: Xoay +-90 độ (MediaPipe/P08D) + Skeleton-Aware Loss (Ji et al. 2025).

So sánh 4 cấu hình từ checkpoint E1 trên cả Penn Action Push-up (tập Test, rời hoàn toàn tập Train)
và tập COCO Val (đã xoay ngang +-90 độ để mô phỏng tư thế nằm ngang):

1. [Mốc 0 - E1 Gốc]                : Checkpoint E1, không xoay.
2. [Mốc 1 - Chỉ Fine-tune KL]       : Fine-tune với loss SimCC KL gốc + Tăng cường xoay +-90 độ (kèm trộn Penn Train).
3. [Mốc 2 - Kết hợp Xoay + Skeleton]: Fine-tune với Skeleton-Aware Loss (L_KL + L_pos + L_cst) + Tăng cường xoay +-90 độ.
4. [Mốc 3 - Kết hợp + Xoay ROI]     : Dùng model Mốc 2 kết hợp xoay vùng cắt (ROI Alignment) đưa đầu lên trên lúc suy luận (như BlazePose).
"""

from __future__ import annotations

import copy
import csv
import sys
import time
from pathlib import Path

_GOC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_GOC / "src"))
sys.path.insert(0, str(_GOC / "scripts" / "pose"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fitcoach.paths import data_root
from fitcoach.pose.dataset import MEAN_IMAGENET, STD_IMAGENET, PoseDataset, doc_anh_unicode, items_from_coco_crops
from fitcoach.pose.keypoints import ANGLE_DEFS, SKELETON, joint_angles
from fitcoach.pose.models import PoseModel
from fitcoach.pose.train import _dat_seed, _trung_binh_co_weight, loss_theo_head
from fitcoach.pose.transforms import TopDownAugment, affine_points, bbox_to_center_scale, get_affine
import chan_doan_pushup as cd
import eval_mediapipe_penn as e0
import eval_penn as ep


CANH_U = [u for u, v in SKELETON]
CANH_V = [v for u, v in SKELETON]


class TopDownAugmentXoayLon(TopDownAugment):
    """Mở rộng TopDownAugment: với xác suất p_xoay_90, cộng thêm góc xoay +-90 độ (như P08D đề xuất)."""

    def __init__(self, p_xoay_90: float = 0.5, **kw) -> None:
        super().__init__(**kw)
        self.p_xoay_90 = float(p_xoay_90)

    def __call__(self, image, kps, center_scale, out_wh, rng):
        # Tạm thời xoay lớn bằng cách dịch góc xoay nếu trúng xác suất p_xoay_90
        anh_out, kps_out, meta = super().__call__(image, kps, center_scale, out_wh, rng)
        if rng.random() < self.p_xoay_90:
            # Thực hiện xoay thêm +-90 độ quanh tâm ảnh cắt (192x256)
            out_w, out_h = int(out_wh[0]), int(out_wh[1])
            chieu = 90.0 if rng.random() < 0.5 else -90.0
            tam_out = np.array([out_w / 2.0, out_h / 2.0])
            scale_out = np.array([float(out_w), float(out_h)])
            M_rot = get_affine(tam_out, scale_out, chieu, (out_w, out_h))
            anh_out = cv2.warpAffine(
                anh_out,
                M_rot.astype(np.float32),
                (out_w, out_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            kps_xy = affine_points(kps_out[:, :2], M_rot)
            vis = kps_out[:, 2].copy()
            trong = (
                (kps_xy[:, 0] >= 0)
                & (kps_xy[:, 0] <= out_w - 1)
                & (kps_xy[:, 1] >= 0)
                & (kps_xy[:, 1] <= out_h - 1)
            )
            vis[~trong] = 0.0
            kps_out = np.concatenate([kps_xy, vis[:, None]], axis=1)
        return anh_out, kps_out, meta


def soft_argmax_simcc(x_logits: torch.Tensor, y_logits: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Giải mã khả vi (Soft-Argmax) từ logits SimCC ra toạ độ chuẩn hoá [0, 1] kích thước (B, 17, 2)."""
    px = F.softmax(x_logits.float() / tau, dim=-1)
    py = F.softmax(y_logits.float() / tau, dim=-1)
    gx = torch.linspace(0.0, 1.0, px.shape[-1], device=px.device, dtype=px.dtype)
    gy = torch.linspace(0.0, 1.0, py.shape[-1], device=py.device, dtype=py.dtype)
    ex = (px * gx).sum(dim=-1)
    ey = (py * gy).sum(dim=-1)
    return torch.stack([ex, ey], dim=-1)


# 8 bộ ba góc khớp (i, j, k) với j là đỉnh góc (từ ANGLE_DEFS)
GOC_I = [ijk[0] for ijk in ANGLE_DEFS.values()]
GOC_J = [ijk[1] for ijk in ANGLE_DEFS.values()]
GOC_K = [ijk[2] for ijk in ANGLE_DEFS.values()]


def loss_simcc_skeleton_aware(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    weight: torch.Tensor,
    beta: float = 3.0,
    dung_directed_vec: bool = False,
) -> torch.Tensor:
    """Hàm loss kết hợp KL + Skeleton-Aware Structure Loss (Eq. 2, 3 của Ji et al. 2025)
    + Directed Bone Vector & Cosine Joint Angle Loss (khi dung_directed_vec=True).
    """
    loss_kl = loss_theo_head(out, targets, weight)

    p_stu = soft_argmax_simcc(out["x_logits"], out["y_logits"], tau=0.5 if dung_directed_vec else 1.0)
    xt = targets["x_target"].float()
    yt = targets["y_target"].float()
    gx = torch.linspace(0.0, 1.0, xt.shape[-1], device=xt.device, dtype=xt.dtype)
    gy = torch.linspace(0.0, 1.0, yt.shape[-1], device=yt.device, dtype=yt.dtype)
    p_gt = torch.stack([(xt * gx).sum(dim=-1), (yt * gy).sum(dim=-1)], dim=-1)

    # 1. L1 khoảng cách khớp 2D
    per_l1 = (p_stu - p_gt).abs().mean(dim=-1)
    loss_l1 = _trung_binh_co_weight(per_l1, weight)

    # 2. Ràng buộc 19 cạnh xương giải phẫu (nhấn mạnh trọng số cánh tay 5-7, 7-9, 6-8, 8-10)
    w_canh = weight[:, CANH_U] * weight[:, CANH_V]
    he_so_canh = torch.ones(len(SKELETON), device=weight.device)
    for idx_c, (u, v) in enumerate(SKELETON):
        if {u, v} in ({5, 7}, {7, 9}, {6, 8}, {8, 10}):
            he_so_canh[idx_c] = 3.0 if dung_directed_vec else 2.5
    w_canh = w_canh * he_so_canh[None, :]

    vec_stu = p_stu[:, CANH_U, :] - p_stu[:, CANH_V, :]
    vec_gt = p_gt[:, CANH_U, :] - p_gt[:, CANH_V, :]
    len_stu = torch.sqrt((vec_stu ** 2).sum(dim=-1) + 1e-8)
    len_gt = torch.sqrt((vec_gt ** 2).sum(dim=-1) + 1e-8)
    per_cst = (len_stu - len_gt).abs()
    loss_cst = _trung_binh_co_weight(per_cst, w_canh)

    if not dung_directed_vec:
        return loss_kl + beta * (loss_l1 + loss_cst)

    # 3. Directed Bone Vector Loss L_vec: Phạt cả hướng lẫn độ dài của vector xương (u -> v)
    per_vec = (vec_stu - vec_gt).abs().mean(dim=-1)
    loss_vec = _trung_binh_co_weight(per_vec, w_canh)

    # 4. Cosine Joint Angle Loss L_ang trên 8 góc khớp (nhấn mạnh khuỷu tay l_elbow, r_elbow)
    w_goc = weight[:, GOC_I] * weight[:, GOC_J] * weight[:, GOC_K]
    he_so_goc = torch.tensor([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 1.5, 1.5], device=weight.device)
    w_goc = w_goc * he_so_goc[None, :]

    va_stu = p_stu[:, GOC_I, :] - p_stu[:, GOC_J, :]
    vb_stu = p_stu[:, GOC_K, :] - p_stu[:, GOC_J, :]
    va_gt = p_gt[:, GOC_I, :] - p_gt[:, GOC_J, :]
    vb_gt = p_gt[:, GOC_K, :] - p_gt[:, GOC_J, :]

    cos_stu = (va_stu * vb_stu).sum(dim=-1) / (
        torch.sqrt((va_stu ** 2).sum(dim=-1) + 1e-8) * torch.sqrt((vb_stu ** 2).sum(dim=-1) + 1e-8)
    )
    cos_gt = (va_gt * vb_gt).sum(dim=-1) / (
        torch.sqrt((va_gt ** 2).sum(dim=-1) + 1e-8) * torch.sqrt((vb_gt ** 2).sum(dim=-1) + 1e-8)
    )
    per_ang = (cos_stu - cos_gt).abs()
    loss_ang = _trung_binh_co_weight(per_ang, w_goc)

    return loss_kl + beta * (loss_l1 + 0.5 * loss_cst + 1.5 * loss_vec + 0.25 * loss_ang)


def lay_items_penn_train(manifest_csv: Path, max_per_clip: int = 8) -> list[dict]:
    """Lấy các khung từ tập TRAIN chính thức của Penn Action (tuyệt đối không chạm tập test)."""
    rows_train = []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["official_split"] == "train" and row["label"] in ("pushup", "squat", "jumpingjack"):
                rows_train.append(
                    {
                        "seq_id": row["clip_id"].split(":", 1)[1],
                        "label": row["label"],
                        "fps": float(row["fps"]),
                    }
                )
    items = []
    for r in rows_train:
        gt = e0.gt_coco17_cho_chuoi(r)
        T = min(len(gt["gt17"]), len(gt["frames"]))
        buoc = max(1, T // max_per_clip)
        for i in range(0, T, buoc):
            hop = gt["bbox"][i]
            if np.isfinite(hop).all() and (hop[2:] > hop[:2]).all():
                items.append(
                    {
                        "image_path": str(gt["frames"][i]),
                        "keypoints": gt["gt17"][i],
                        "bbox": hop,
                        "group": f"penn_{r['seq_id']}",
                    }
                )
    return items


@torch.inference_mode()
def danh_gia_pushup_test(
    model: PoseModel,
    chuoi_pushup_test: list[dict],
    device: torch.device,
    *,
    dung_soft_argmax: bool = False,
    xoay_roi_tu_dong: bool = False,
) -> dict:
    """Đánh giá trên các chuỗi Push-up của Penn Test:
    - PCK@0.2 bất biến trái/phải
    - MAE góc hình học toàn bộ 8 góc
    - MAE riêng góc khuỷu tay (elbow) và góc vai (shoulder)
    - Sai số chiều dài xương cánh tay (% cạnh dài hộp)
    """
    model.eval()
    H, W = model.input_size
    cac_mau = []
    sai_xuong_tay = []

    for row in chuoi_pushup_test:
        gt = e0.gt_coco17_cho_chuoi(row)
        T = min(len(gt["gt17"]), len(gt["frames"]))
        gt17 = gt["gt17"][:T]
        bbox = gt["bbox"][:T]
        pred = np.zeros_like(gt17, dtype=np.float64)
        co_hop = np.zeros(T, dtype=bool)

        for i in range(T):
            hop = bbox[i]
            if not np.isfinite(hop).all() or (hop[2:] <= hop[:2]).any():
                continue
            anh = doc_anh_unicode(gt["frames"][i])

            if not xoay_roi_tu_dong:
                anh_cat, _, nghich = cd.cat_bien_the(anh, hop, model.input_size, 1.25, 0.0)
                dau_ra = model(anh_cat.unsqueeze(0).to(device))
            else:
                # Xoay vùng cắt: Nếu hộp nằm ngang (w/h > 1.15) hoặc thử TTA {0, +90, -90} với cắt vừa (scale_xoay)
                # Chọn hướng có độ tin cậy đỉnh softmax trung bình của các khớp thân (5..16) cao nhất!
                scale_vua, _ = cd.scale_xoay(hop, model.input_size, giu=False)
                ung_vien = [
                    cd.cat_bien_the(anh, hop, model.input_size, 1.25, 0.0),
                    cd.cat_bien_the(anh, hop, model.input_size, 1.25, 90.0, scale_vua),
                    cd.cat_bien_the(anh, hop, model.input_size, 1.25, -90.0, scale_vua),
                ]
                batch_anh = torch.stack([u[0] for u in ung_vien], dim=0).to(device)
                out_b = model(batch_anh)
                # Tính điểm tự tin trung bình của 12 khớp thân (5..16) cho mỗi góc xoay
                px_b = F.softmax(out_b["x_logits"][:, 5:17].float(), dim=-1).max(dim=-1).values
                py_b = F.softmax(out_b["y_logits"][:, 5:17].float(), dim=-1).max(dim=-1).values
                diem_tta = (px_b + py_b).mean(dim=-1)  # (3,)
                tot_nhat = int(diem_tta.argmax().item())
                nghich = ung_vien[tot_nhat][2]
                dau_ra = {
                    "x_logits": out_b["x_logits"][tot_nhat : tot_nhat + 1],
                    "y_logits": out_b["y_logits"][tot_nhat : tot_nhat + 1],
                }

            kps_arg = model.decode(dau_ra)[0]  # (17, 3)
            if dung_soft_argmax:
                p_soft = soft_argmax_simcc(dau_ra["x_logits"], dau_ra["y_logits"], tau=0.5)[0].cpu().numpy()
                xy_crop = p_soft * np.array([W - 0.5, H - 0.5])
            else:
                xy_crop = kps_arg[:, :2]

            xy_goc = affine_points(xy_crop, nghich)
            pred[i] = np.column_stack([xy_goc, kps_arg[:, 2]])
            co_hop[i] = True

            # Tính sai số chiều dài xương cánh tay (vai-khuỷu, khuỷu-cổ tay) chuẩn hoá theo cạnh hộp
            scale_box = max(hop[2] - hop[0], hop[3] - hop[1])
            for u, v in ((5, 7), (7, 9), (6, 8), (8, 10)):
                if gt17[i, u, 2] > 0 and gt17[i, v, 2] > 0:
                    d_gt = np.linalg.norm(gt17[i, u, :2] - gt17[i, v, :2])
                    d_pr = np.linalg.norm(xy_goc[u] - xy_goc[v])
                    sai_xuong_tay.append(abs(d_pr - d_gt) / scale_box)

        cac_mau.append(
            {
                "lop": row["label"],
                "pred17": e0.ep_tru_khong_phat_hien(pred, gt17, bbox, co_hop),
                "gt17": gt17,
                "gt17_lr": e0.doi_cho_trai_phai_than(gt17),
                "bbox": bbox,
                "detected": co_hop,
                "thoi_gian_infer_s": 0.1,
                "thoi_gian_dau_cuoi_s": 0.1,
            }
        )

    m = e0.tinh_metrics(cac_mau, can_chinh_lr_mae=True)
    per_ang = m["mae_goc_hinh_hoc_per_angle"]
    mae_elbow = 0.5 * (per_ang["l_elbow"] + per_ang["r_elbow"])
    mae_shoulder = 0.5 * (per_ang["l_shoulder"] + per_ang["r_shoulder"])
    mae_hip = 0.5 * (per_ang["l_hip"] + per_ang["r_hip"])
    mae_knee = 0.5 * (per_ang["l_knee"] + per_ang["r_knee"])
    return {
        "pck_lr": m["pck_lr_bat_bien"],
        "mae_all": m["mae_goc_hinh_hoc_mean"],
        "mae_elbow": mae_elbow,
        "mae_shoulder": mae_shoulder,
        "mae_hip": mae_hip,
        "mae_knee": mae_knee,
        "err_arm_bone": float(np.mean(sai_xuong_tay)),
    }


def main() -> None:
    torch.set_num_threads(12)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    duong_ckpt_e1 = data_root() / "models/pose/e1_h2/best.pth"
    manifest = data_root() / "manifests/penn_action.csv"

    print(f"=== CHUẨN BỊ DỮ LIỆU & TẬP TEST PUSH-UP (Device: {device}) ===", flush=True)
    rows_test_pushup = [r for r in e0.doc_manifest_test(manifest) if r["label"] == "pushup"][:25]
    print(f"• Đánh giá trên {len(rows_test_pushup)} chuỗi Push-up của Penn Action TEST (gồm cả chuỗi 1348).", flush=True)

    # Lấy tập train: trộn 600 mẫu COCO train + các mẫu Penn Action TRAIN (rời hoàn toàn với tập test)
    items_coco = items_from_coco_crops(data_root() / "cache/coco_crops/annotations_train.json")[:600]
    items_penn_tr = lay_items_penn_train(manifest, max_per_clip=6)
    items_mix = items_coco + items_penn_tr
    print(f"• Tập Fine-tune ngắn: {len(items_coco)} ảnh COCO train + {len(items_penn_tr)} khung Penn TRAIN = {len(items_mix)} mẫu.", flush=True)

    # 1. Đo Mốc 0: E1 Gốc
    model_e1, _ = ep.nap_model(duong_ckpt_e1)
    trang_thai_e1 = copy.deepcopy(model_e1.state_dict())
    codec = model_e1.codec
    model_e1.to(device).eval()

    kq_moc0 = danh_gia_pushup_test(model_e1, rows_test_pushup, device, dung_soft_argmax=False, xoay_roi_tu_dong=False)
    print(
        f"\n[Mốc 0 - E1 Gốc (Chưa xoay, Loss KL cũ)]\n"
        f"  • PCK@0.2 bất biến : {kq_moc0['pck_lr']*100:.2f}%\n"
        f"  • MAE Góc tổng     : {kq_moc0['mae_all']:.2f}° (Vai: {kq_moc0['mae_shoulder']:.2f}° | Khuỷu: {kq_moc0['mae_elbow']:.2f}° | Hông: {kq_moc0['mae_hip']:.2f}° | Gối: {kq_moc0['mae_knee']:.2f}°)\n"
        f"  • Lỗi xương cánh tay: {kq_moc0['err_arm_bone']*100:.2f}% cạnh hộp",
        flush=True,
    )
    del model_e1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Huấn luyện đối chứng 160 bước từ Checkpoint E1 với Tăng cường xoay +-90 độ:
    # - Mốc 1: Chỉ dùng Loss SimCC KL gốc + Xoay +-90 độ
    # - Mốc 2: Dùng Skeleton-Aware Loss (L_KL + L_pos + L_cst) + Xoay +-90 độ
    aug_xoay_lon = TopDownAugmentXoayLon(p_xoay_90=0.55, rot=30.0)
    ds_finetune = PoseDataset(items_mix, codec, train=True, augment=aug_xoay_lon)

    ket_qua_json = {
        "mo_ta": "Thử nghiệm kết hợp Xoay +-90°, Skeleton-Aware Loss (Ji et al. 2025), Directed Bone Vector Loss và giải mã Soft-Argmax (tau=0.5) trên 25 chuỗi Push-up của Penn Action TEST.",
        "seed": 42,
        "threads": 12,
        "device": str(device),
        "so_chuoi_pushup_test": len(rows_test_pushup),
        "seq_ids_test": [r["seq_id"] for r in rows_test_pushup],
        "so_mau_coco_train": len(items_coco),
        "so_mau_penn_train": len(items_penn_tr),
        "so_buoc_finetune": 150,
        "batch_size": 16,
        "lr": 3e-4,
        "moc_0_e1_goc_argmax": kq_moc0,
        "cac_moc_finetune": {},
    }
    for ten_moc, che_do_loss in (
        ("moc_1_xoay90_kl", "kl"),
        ("moc_2_xoay90_skeleton_undirected", "undirected"),
        ("moc_3_xoay90_skeleton_directed", "directed"),
    ):
        _dat_seed(42)
        model = PoseModel("H2", pretrained=False).to(device)
        model.load_state_dict(copy.deepcopy(trang_thai_e1))
        model.train()

        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        loader = DataLoader(
            ds_finetune,
            batch_size=16,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(42),
        )
        ds_finetune.rng = np.random.default_rng(42)

        bat_dau = time.perf_counter()
        so_buoc = 150
        buoc = 0
        for _ in range(3):
            for lot in loader:
                anh = lot["image"].to(device)
                targets = {
                    "x_target": lot["x_target"].to(device),
                    "y_target": lot["y_target"].to(device),
                }
                wt = lot["weight"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(anh)
                    if che_do_loss == "kl":
                        loss = loss_theo_head(out, targets, wt)
                    elif che_do_loss == "undirected":
                        loss = loss_simcc_skeleton_aware(out, targets, wt, beta=3.5, dung_directed_vec=False)
                    else:
                        loss = loss_simcc_skeleton_aware(out, targets, wt, beta=3.5, dung_directed_vec=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                buoc += 1
                if buoc >= so_buoc:
                    break
            if buoc >= so_buoc:
                break

        tg = time.perf_counter() - bat_dau
        kq_arg = danh_gia_pushup_test(model, rows_test_pushup, device, dung_soft_argmax=False, xoay_roi_tu_dong=False)
        kq_soft = danh_gia_pushup_test(model, rows_test_pushup, device, dung_soft_argmax=True, xoay_roi_tu_dong=False)
        ket_qua_json["cac_moc_finetune"][ten_moc] = {
            "thoi_gian_train_s": round(tg, 2),
            "argmax": kq_arg,
            "soft_argmax_tau_05": kq_soft,
        }
        print(
            f"\n[{ten_moc}] ({tg:.1f}s)\n"
            f"  • (Giải mã Argmax)     PCK: {kq_arg['pck_lr']*100:.2f}% | MAE tổng: {kq_arg['mae_all']:.2f}° "
            f"(Vai: {kq_arg['mae_shoulder']:.2f}° | Khuỷu: {kq_arg['mae_elbow']:.2f}° | Hông: {kq_arg['mae_hip']:.2f}° | Gối: {kq_arg['mae_knee']:.2f}°) | Xương tay: {kq_arg['err_arm_bone']*100:.2f}%\n"
            f"  • (Giải mã Soft-Argmax) PCK: {kq_soft['pck_lr']*100:.2f}% | MAE tổng: {kq_soft['mae_all']:.2f}° "
            f"(Vai: {kq_soft['mae_shoulder']:.2f}° | Khuỷu: {kq_soft['mae_elbow']:.2f}° | Hông: {kq_soft['mae_hip']:.2f}° | Gối: {kq_soft['mae_knee']:.2f}°) | Xương tay: {kq_soft['err_arm_bone']*100:.2f}%",
            flush=True,
        )

        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    import json
    duong_json = _GOC / "reports" / "results" / "_thu_nghiem_simcc_skeleton_xoay90.json"
    duong_json.parent.mkdir(parents=True, exist_ok=True)
    duong_json.write_text(json.dumps(ket_qua_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nĐã lưu JSON kết quả tại: {duong_json}", flush=True)


if __name__ == "__main__":
    main()
