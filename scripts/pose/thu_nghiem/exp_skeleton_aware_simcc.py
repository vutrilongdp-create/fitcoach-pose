# Nguồn gốc: script thử nghiệm khám phá do Antigravity (Gemini) viết ngày 2026-11-23, leader chép vào repo
# để giữ vết số liệu của docs/de_xuat/04_CAI_TIEN_POSE_MEDIAPIPE_SIMCC.md. Chỉ sửa sys.path và đường dẫn JSON
# thành tương đối. Số liệu là SƠ BỘ (25 chuỗi push-up test, 1 seed) — xem docs/de_xuat/04_TRAO_DOI.md.
r"""Thử nghiệm thực nghiệm bài báo Ji et al. (2025): SimCC + Skeleton-Aware Structure Loss (Eq. 2 & 3).

So sánh có đối chứng (cùng seed, cùng dữ liệu, cùng số bước, cùng trạng thái khởi tạo):
1. Baseline: SimCC gốc (chỉ dùng KL / Soft Cross-Entropy loss trên 2 trục 1D độc lập).
2. Skeleton-Aware SimCC (Ji et al., 2025, Eq. 2 & 3):
   L_total = L_KL + gamma(t) * beta * (L_pos_L1 + L_cst)
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

_GOC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_GOC / "src"))
sys.path.insert(0, str(_GOC / "scripts" / "pose"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fitcoach.paths import data_root
from fitcoach.pose.dataset import PoseDataset, doc_anh_unicode, items_from_coco_crops
from fitcoach.pose.keypoints import COCO17, SKELETON, joint_angles
from fitcoach.pose.models import PoseModel
from fitcoach.pose.tracker import cat_nguoi
from fitcoach.pose.train import _dat_seed, _trung_binh_co_weight, loss_theo_head
from fitcoach.pose.transforms import affine_points, bbox_to_center_scale, get_affine
import eval_mediapipe_penn as e0
import eval_penn as ep


CANH_U = [u for u, v in SKELETON]
CANH_V = [v for u, v in SKELETON]


def soft_argmax_simcc(x_logits: torch.Tensor, y_logits: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Giải mã khả vi (Soft-Argmax) từ logits SimCC ra toạ độ chuẩn hoá [0, 1] kích thước (B, 17, 2)."""
    px = F.softmax(x_logits.float() / tau, dim=-1)
    py = F.softmax(y_logits.float() / tau, dim=-1)
    gx = torch.linspace(0.0, 1.0, px.shape[-1], device=px.device, dtype=px.dtype)
    gy = torch.linspace(0.0, 1.0, py.shape[-1], device=py.device, dtype=py.dtype)
    ex = (px * gx).sum(dim=-1)
    ey = (py * gy).sum(dim=-1)
    return torch.stack([ex, ey], dim=-1)


def loss_simcc_skeleton_aware(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    weight: torch.Tensor,
    beta: float = 2.0,
    gamma_t: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hàm loss kết hợp KL + Skeleton-Aware Structure Loss (Eq. 2, 3, 5 của Ji et al. 2025)."""
    loss_kl = loss_theo_head(out, targets, weight)

    p_stu = soft_argmax_simcc(out["x_logits"], out["y_logits"])
    xt = targets["x_target"].float()
    yt = targets["y_target"].float()
    gx = torch.linspace(0.0, 1.0, xt.shape[-1], device=xt.device, dtype=xt.dtype)
    gy = torch.linspace(0.0, 1.0, yt.shape[-1], device=yt.device, dtype=yt.dtype)
    p_gt = torch.stack([(xt * gx).sum(dim=-1), (yt * gy).sum(dim=-1)], dim=-1)

    # Eq.(2) vế 1: L1 khoảng cách khớp 2D
    per_l1 = (p_stu - p_gt).abs().mean(dim=-1)
    loss_l1 = _trung_binh_co_weight(per_l1, weight)

    # Eq.(3): Ràng buộc chiều dài 19 cạnh xương giải phẫu L_cst
    w_canh = weight[:, CANH_U] * weight[:, CANH_V]
    vec_stu = p_stu[:, CANH_U, :] - p_stu[:, CANH_V, :]
    vec_gt = p_gt[:, CANH_U, :] - p_gt[:, CANH_V, :]
    len_stu = torch.sqrt((vec_stu ** 2).sum(dim=-1) + 1e-8)
    len_gt = torch.sqrt((vec_gt ** 2).sum(dim=-1) + 1e-8)
    per_cst = (len_stu - len_gt).abs()
    loss_cst = _trung_binh_co_weight(per_cst, w_canh)

    loss_pos = loss_l1 + loss_cst
    loss_tong = loss_kl + (gamma_t * beta) * loss_pos
    return loss_tong, {
        "kl": float(loss_kl.detach()),
        "l1": float(loss_l1.detach()),
        "cst": float(loss_cst.detach()),
    }


def do_chi_so_val(model: PoseModel, val_ds: PoseDataset, chi_val, device: torch.device) -> dict:
    """Đo PCK@0.2 (argmax & soft-argmax), sai số vị trí khớp, sai số chiều dài xương và MAE góc khớp."""
    model.eval()
    dung_pck_arg = 0
    dung_pck_soft = 0
    tong_khop = 0
    sai_khop_arg = []
    sai_khop_soft = []
    sai_canh_arg = []
    sai_canh_soft = []
    sai_goc_arg = []
    sai_goc_soft = []

    H, W = model.input_size
    with torch.inference_mode():
        for i in chi_val:
            sample = val_ds[i]
            out = model(sample["image"].unsqueeze(0).to(device))
            # 1. Giải mã Argmax
            kps_arg = model.decode(out)[0, :, :2]
            diem_arg = affine_points(kps_arg, sample["meta"]["affine_inv"])

            # 2. Giải mã Soft-Argmax (Kỳ vọng phân bố)
            p_soft = soft_argmax_simcc(out["x_logits"], out["y_logits"])[0].cpu().numpy()
            kps_soft = p_soft * np.array([W - 0.5, H - 0.5])
            diem_soft = affine_points(kps_soft, sample["meta"]["affine_inv"])

            item = val_ds.items[i]
            gt = np.asarray(item["keypoints"], dtype=np.float64)
            bbox = np.asarray(item["bbox"], dtype=np.float64)
            scale_box = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            nguong = 0.2 * scale_box
            co_nhan = gt[:, 2] > 0

            err_a = np.linalg.norm(diem_arg - gt[:, :2], axis=1)
            err_s = np.linalg.norm(diem_soft - gt[:, :2], axis=1)
            dung_pck_arg += int((err_a[co_nhan] <= nguong).sum())
            dung_pck_soft += int((err_s[co_nhan] <= nguong).sum())
            tong_khop += int(co_nhan.sum())

            sai_khop_arg.extend((err_a[co_nhan] / scale_box).tolist())
            sai_khop_soft.extend((err_s[co_nhan] / scale_box).tolist())

            for u, v in SKELETON:
                if co_nhan[u] and co_nhan[v]:
                    d_gt = np.linalg.norm(gt[u, :2] - gt[v, :2])
                    d_a = np.linalg.norm(diem_arg[u] - diem_arg[v])
                    d_s = np.linalg.norm(diem_soft[u] - diem_soft[v])
                    sai_canh_arg.append(abs(d_a - d_gt) / scale_box)
                    sai_canh_soft.append(abs(d_s - d_gt) / scale_box)

            # Đo MAE 8 góc khớp hình học (trên các góc có đủ 3 khớp GT)
            gt_ang = joint_angles(gt, min_conf=0.1)
            pred_a_ang = joint_angles(np.column_stack([diem_arg, np.ones(17)]), min_conf=0.1)
            pred_s_ang = joint_angles(np.column_stack([diem_soft, np.ones(17)]), min_conf=0.1)
            for ten_goc, g_gt in gt_ang.items():
                if np.isfinite(g_gt):
                    if np.isfinite(pred_a_ang[ten_goc]):
                        sai_goc_arg.append(abs(float(pred_a_ang[ten_goc]) - float(g_gt)))
                    if np.isfinite(pred_s_ang[ten_goc]):
                        sai_goc_soft.append(abs(float(pred_s_ang[ten_goc]) - float(g_gt)))

    return {
        "pck_arg": dung_pck_arg / max(1, tong_khop),
        "pck_soft": dung_pck_soft / max(1, tong_khop),
        "err_joint_arg": float(np.mean(sai_khop_arg)),
        "err_joint_soft": float(np.mean(sai_khop_soft)),
        "err_bone_arg": float(np.mean(sai_canh_arg)),
        "err_bone_soft": float(np.mean(sai_canh_soft)),
        "mae_angle_arg": float(np.mean(sai_goc_arg)),
        "mae_angle_soft": float(np.mean(sai_goc_soft)),
    }


def main() -> None:
    print("=== 1. KIỂM TRA UNIT TEST ĐẠO HÀM & TÍNH ĐÚNG ĐẮN CỦA SKELETON-AWARE LOSS ===", flush=True)
    _dat_seed(42)
    B, J, WX, WY = 4, 17, 384, 512
    x_logits = torch.randn(B, J, WX, requires_grad=True)
    y_logits = torch.randn(B, J, WY, requires_grad=True)
    x_target = F.softmax(torch.randn(B, J, WX), dim=-1)
    y_target = F.softmax(torch.randn(B, J, WY), dim=-1)
    weight = torch.ones(B, J)
    weight[:, 1:5] = 0.0  # Giả lập thiếu mắt/tai như Penn Action

    loss, chi_tiet = loss_simcc_skeleton_aware(
        {"x_logits": x_logits, "y_logits": y_logits},
        {"x_target": x_target, "y_target": y_target},
        weight,
        beta=2.0,
    )
    loss.backward()
    assert torch.isfinite(loss), "Loss không hữu hạn!"
    assert x_logits.grad is not None and torch.isfinite(x_logits.grad).all(), "Grad x_logits lỗi!"
    assert y_logits.grad is not None and torch.isfinite(y_logits.grad).all(), "Grad y_logits lỗi!"
    assert torch.allclose(x_logits.grad[:, 1:5], torch.zeros_like(x_logits.grad[:, 1:5])), "Weight=0 vẫn có grad!"
    print(
        f"[PASS] Unit test đạo hàm: loss={loss.item():.4f} "
        f"(KL={chi_tiet['kl']:.4f}, L1={chi_tiet['l1']:.4f}, Bone_Cst={chi_tiet['cst']:.4f})",
        flush=True,
    )
    print("[PASS] Khớp ẩn (weight=0) có gradient bằng 0 tuyệt đối ở cả L_pos và L_cst.\n", flush=True)

    # Dùng CPU (12 luồng) hoặc CUDA với batch=16 + AMP để tránh OOM khi có tiến trình khác giữ VRAM
    torch.set_num_threads(12)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 2. THÍ NGHIỆM ĐỐI CHỨNG TRÊN COCO CROPS (Device: {device}) ===", flush=True)
    duong_train = data_root() / "cache/coco_crops/annotations_train.json"
    duong_val = data_root() / "cache/coco_crops/annotations_val.json"
    duong_ckpt_e1 = data_root() / "models/pose/e1_h2/best.pth"

    items_train = items_from_coco_crops(duong_train)[:960]
    items_val = items_from_coco_crops(duong_val)[:240]

    _dat_seed(42)
    base_init = PoseModel("H2", pretrained=True)
    trang_thai_goc = copy.deepcopy(base_init.state_dict())
    codec = base_init.codec
    del base_init
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ds_train = PoseDataset(items_train, codec, train=True)
    ds_val = PoseDataset(items_val, codec, train=False)

    print("\n--- Kịch bản A: Huấn luyện đối chứng 120 bước từ cùng trọng số khởi tạo (Pretrained ImageNet) ---", flush=True)
    for che_do in ("1_Baseline_SimCC_KL", "2_SkeletonAware_SimCC"):
        _dat_seed(42)
        model = PoseModel("H2", pretrained=False).to(device)
        model.load_state_dict(copy.deepcopy(trang_thai_goc))
        model.train()

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        loader = DataLoader(
            ds_train,
            batch_size=16,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(42),
        )
        ds_train.rng = np.random.default_rng(42)

        bat_dau = time.perf_counter()
        so_buoc = 120
        buoc = 0
        for epoch in range(2):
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
                    if che_do == "1_Baseline_SimCC_KL":
                        loss = loss_theo_head(out, targets, wt)
                    else:
                        gamma_t = 1.0 - (buoc / so_buoc) * 0.5
                        loss, _ = loss_simcc_skeleton_aware(out, targets, wt, beta=4.0, gamma_t=gamma_t)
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
        cs = do_chi_so_val(model, ds_val, range(len(ds_val)), device)
        print(
            f"  [{che_do:22s}] ({tg:.1f}s)\n"
            f"    • Giải mã Argmax     : PCK@0.2 = {cs['pck_arg']*100:.2f}% | Lỗi khớp = {cs['err_joint_arg']*100:.2f}% box | "
            f"Lỗi cạnh xương = {cs['err_bone_arg']*100:.2f}% box | MAE góc = {cs['mae_angle_arg']:.2f}°\n"
            f"    • Giải mã Soft-Argmax: PCK@0.2 = {cs['pck_soft']*100:.2f}% | Lỗi khớp = {cs['err_joint_soft']*100:.2f}% box | "
            f"Lỗi cạnh xương = {cs['err_bone_soft']*100:.2f}% box | MAE góc = {cs['mae_angle_soft']:.2f}°",
            flush=True,
        )
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Kịch bản B: Kiểm tra trên Chuỗi Push-up 1348 (Bài học 06 - Khung 17 bị nhảy khớp khuỷu)
    if duong_ckpt_e1.is_file():
        print("\n--- Kịch bản B: Kiểm tra Ràng buộc Cấu trúc Xương trên Chuỗi Push-up 1348 (Bài học 06) ---", flush=True)
        manifest = data_root() / "manifests/penn_action.csv"
        rows_all = e0.doc_manifest_test(manifest)
        row_1348 = [r for r in rows_all if r["seq_id"] == "1348"][0]
        gt_1348 = e0.gt_coco17_cho_chuoi(row_1348)

        model_e1, _ = ep.nap_model(duong_ckpt_e1)
        model_e1.to(device).eval()

        sai_argmax = []
        sai_struct = []
        goc_err_argmax = []
        goc_err_struct = []
        sai_khung17 = {}

        with torch.inference_mode():
            for i, duong in enumerate(gt_1348["frames"][: len(gt_1348["gt17"])]):
                hop = gt_1348["bbox"][i]
                if float(gt_1348["gt17"][i, 8, 2]) <= 0:
                    continue
                anh_bgr = doc_anh_unicode(duong)
                anh_cat, _ = cat_nguoi(anh_bgr, hop)
                dau_ra = model_e1(anh_cat.unsqueeze(0).to(device))

                tam, ty_le = bbox_to_center_scale(hop, aspect=192 / 256, padding=1.25)
                thuan = get_affine(tam, ty_le, 0.0, (192, 256))
                nhan_all = affine_points(gt_1348["gt17"][i, :, :2], thuan)
                nhan_khuyu = nhan_all[8]

                # 1. Dự đoán Argmax gốc của SimCC
                kps_all_arg = model_e1.decode(dau_ra)[0].copy()  # (17, 3)
                pred_arg = kps_all_arg[8, :2].copy()
                err_arg = float(np.linalg.norm(pred_arg - nhan_khuyu))
                sai_argmax.append(err_arg)

                # 2. Giải mã có dẫn đường bởi cấu trúc xương (Skeleton-Guided Decoding từ Vai phải=6 & Cổ tay phải=10):
                vai_phai = kps_all_arg[6, :2]
                cotay_phai = kps_all_arg[10, :2]
                tam_canh_tay = 0.5 * (vai_phai + cotay_phai)

                xl = dau_ra["x_logits"][0, 8]
                yl = dau_ra["y_logits"][0, 8]
                px = F.softmax(xl.float(), dim=-1).cpu().numpy()
                py = F.softmax(yl.float(), dim=-1).cpu().numpy()

                bins_x = np.arange(384) / 2.0
                bins_y = np.arange(512) / 2.0
                prior_x = np.exp(-((bins_x - tam_canh_tay[0]) ** 2) / (2 * 35.0 ** 2))
                prior_y = np.exp(-((bins_y - tam_canh_tay[1]) ** 2) / (2 * 35.0 ** 2))
                px_struct = px * prior_x
                py_struct = py * prior_y
                pred_struct = np.array([px_struct.argmax() / 2.0, py_struct.argmax() / 2.0])
                err_struct = float(np.linalg.norm(pred_struct - nhan_khuyu))
                sai_struct.append(err_struct)

                # Tính sai số góc khuỷu phải (r_elbow: 6 - 8 - 10)
                gt_crop = np.column_stack([nhan_all, gt_1348["gt17"][i, :, 2]])
                g_gt = joint_angles(gt_crop, min_conf=0.1)["r_elbow"]
                kps_arg_full = np.column_stack([kps_all_arg[:, :2], np.ones(17)])
                kps_str_full = kps_arg_full.copy()
                kps_str_full[8, :2] = pred_struct
                g_arg = joint_angles(kps_arg_full, min_conf=0.1)["r_elbow"]
                g_str = joint_angles(kps_str_full, min_conf=0.1)["r_elbow"]
                if np.isfinite(g_gt):
                    goc_err_argmax.append(abs(float(g_arg) - float(g_gt)))
                    goc_err_struct.append(abs(float(g_str) - float(g_gt)))

                if i == 17:
                    sai_khung17 = {
                        "nhan": nhan_khuyu.round(1).tolist(),
                        "vai_phai_pred": vai_phai.round(1).tolist(),
                        "cotay_phai_pred": cotay_phai.round(1).tolist(),
                        "pred_argmax_goc": pred_arg.round(1).tolist(),
                        "err_argmax_goc_px": round(err_arg, 1),
                        "pred_skeleton_guided": pred_struct.round(1).tolist(),
                        "err_skeleton_guided_px": round(err_struct, 1),
                        "goc_gt": round(float(g_gt), 1),
                        "goc_arg": round(float(g_arg), 1),
                        "goc_str": round(float(g_str), 1),
                    }

        print(f"  • Sai số toạ độ khuỷu phải trên toàn chuỗi 1348 (30 khung):", flush=True)
        print(f"    - SimCC Argmax độc lập (gốc)               : Trung vị = {np.median(sai_argmax):.1f} px | Trung bình = {np.mean(sai_argmax):.1f} px | MAE góc khuỷu phải = {np.mean(goc_err_argmax):.1f}°", flush=True)
        print(f"    - Có ràng buộc cấu trúc xương (Vai-Cổ tay) : Trung vị = {np.median(sai_struct):.1f} px | Trung bình = {np.mean(sai_struct):.1f} px | MAE góc khuỷu phải = {np.mean(goc_err_struct):.1f}°", flush=True)
        print(f"  • Riêng Khung 17 (khung tệ nhất được nêu trong Bài học 06):", flush=True)
        print(f"    - Nhãn thật khuỷu phải                : {sai_khung17['nhan']} (Góc khuỷu thật: {sai_khung17['goc_gt']}°)", flush=True)
        print(f"    - Vị trí Vai phải & Cổ tay phải       : Vai={sai_khung17['vai_phai_pred']}, Cổ tay={sai_khung17['cotay_phai_pred']}", flush=True)
        print(f"    - Dự đoán SimCC gốc (nhảy sang tay kia): {sai_khung17['pred_argmax_goc']} -> Sai số: {sai_khung17['err_argmax_goc_px']} px (Góc đoán: {sai_khung17['goc_arg']}°)", flush=True)
        print(f"    - Dự đoán có ràng buộc cấu trúc xương : {sai_khung17['pred_skeleton_guided']} -> Sai số: {sai_khung17['err_skeleton_guided_px']} px (Góc đoán: {sai_khung17['goc_str']}°)", flush=True)


if __name__ == "__main__":
    main()
