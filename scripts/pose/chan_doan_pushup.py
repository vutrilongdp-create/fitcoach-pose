r"""Đo các giả thuyết về sai số góc push-up của E1 trên Penn Action.

Cách chạy (PowerShell)
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\chan_doan_pushup.py

Với --e0, chạy từ thư mục không dấu theo báo cáo A02 (thay <repo> bằng đường dẫn repo):
    Set-Location E:\fitcoach_data
    & "<repo>\.venv\Scripts\python.exe" -X utf8 "<repo>\scripts\pose\chan_doan_pushup.py" --e0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np
import torch

from fitcoach.paths import REPO_ROOT, cache_dir, data_root
from fitcoach.pose.dataset import MEAN_IMAGENET, STD_IMAGENET, doc_anh_unicode
from fitcoach.pose.keypoints import ANGLE_DEFS, FLIP_PAIRS, joint_angles, trunk_inclination
from fitcoach.pose.metrics import angle_mae
from fitcoach.pose.tracker import OneEuroFilter
from fitcoach.pose.transforms import affine_points, bbox_to_center_scale, get_affine

if __package__:
    from . import eval_mediapipe_penn as e0
    from .eval_penn import nap_model
else:
    import eval_mediapipe_penn as e0
    from eval_penn import nap_model


G1 = "G1 hướng người"
G2 = "G2 độ phân giải"
G3 = "G3 nhầm trái/phải từng phần"
G4 = "G4 bị che"
G5 = "G5 làm mượt thời gian"
G6 = "G6 chi co ngắn"
G12_NGHIENG = "G1/G2 biến thể theo nghiêng GT"
BIAS_XOAY = "lệch có hướng sau xoay oracle"
BIAS = "lệch có hướng"
GOC_MAE = "mae_goc_hinh_hoc_mean"
GOC_RIENG = "mae_goc_hinh_hoc_per_angle"
PCK_LR = "pck_lr_bat_bien"
CAC_NHOM_NGHIENG = ("[0,30)", "[30,60)", "[60,90]")
CAC_LOP = ("pushup", "jumpingjack", "squat")
CAC_PAD = {"goc": 1.25, "pad_1.1": 1.1, "pad_1.6": 1.6}
CAC_XOAY = ("xoay_vua_+90", "xoay_vua_-90", "xoay_giu_+90", "xoay_giu_-90")
CAC_ORACLE = ("xoay_vua_dung", "xoay_giu_dung")
BIEN_THE = {
    "pushup": (*CAC_PAD, *CAC_XOAY, *CAC_ORACLE),
    "jumpingjack": (*CAC_PAD, *CAC_XOAY),
    "squat": tuple(CAC_PAD),
}
MO_TA = {
    G1: "G1a chia theo góc thân GT so với phương đứng. Cắt xoay giữ tỉ lệ khi hộp cho phép.",
    G2: "Đổi padding ở cùng hướng. Cặp xoay vừa và xoay giữ cùng góc quay giúp so tỉ lệ cắt.",
    G3: "Chọn riêng tay và chân theo khoảng cách trên tập khớp nhìn thấy ở cả hai cách ghép. "
        "Tỉ lệ đổi tính trên khung có phát hiện. Ghép dùng nhãn, chỉ để chẩn đoán.",
    G4: "Khung đủ có 12 khớp thân vis = 1. MAE ở cả hai nhóm chỉ tính bộ ba GT nhìn thấy được.",
    G5: "Lọc x,y trước khi chọn ghép trái/phải. One Euro nhân quả, reset ở đầu mỗi đoạn phát hiện. "
        "Trung vị 5 dùng cả khung tương lai, chỉ là trần tham chiếu. Cửa sổ thu ngắn tại biên và khung mất người.",
    G6: "Leader thêm: chia mọi cặp (khung, góc) theo đoạn chi ngắn hơn của góc đó trên nhãn đã ghép trái/phải, "
        "chia cạnh dài hộp nhãn. Đoạn ngắn = chi chĩa về camera, vài pixel lệch đổi góc 2D rất nhiều.",
    G12_NGHIENG: "Leader thêm: mỗi biến thể G1/G2 chia theo góc thân GT (trung điểm vai/hông nhìn thấy). "
                 "Phép thử xoay chỉ có nghĩa ở push-up [60,90] (thân nằm ngang trong ảnh) và JJ [0,30).",
    BIAS_XOAY: "Leader thêm: bias có dấu của push-up ở hai biến thể oracle, để tách bias do hướng người "
               "với bias do quy ước nhãn.",
    BIAS: "Sai số có dấu là góc dự đoán trừ góc GT trên đúng cặp hợp lệ của MAE hình học. "
          "Độ lệch chuẩn tính trên toàn bộ các cặp được đo (ddof=0).",
}
MO_TA_BIEN_THE = {
    "goc": "Hộp GT, padding 1,25, không xoay.",
    "pad_1.1": "Padding 1,1, người lớn hơn trong ảnh cắt.",
    "pad_1.6": "Padding 1,6, người nhỏ hơn trong ảnh cắt.",
    "xoay_vua_+90": "Xoay +90°, cắt vừa theo hộp đổi chiều rộng và cao, padding 1,25.",
    "xoay_vua_-90": "Xoay -90°, cắt vừa theo hộp đổi chiều rộng và cao, padding 1,25.",
    "xoay_giu_+90": "Xoay +90°, giữ số pixel/người khi vừa hộp xoay × 1,1.",
    "xoay_giu_-90": "Xoay -90°, giữ số pixel/người khi vừa hộp xoay × 1,1.",
    "xoay_vua_dung": "Oracle dùng GT chọn chiều để vai ở trên chân, với cách cắt vừa.",
    "xoay_giu_dung": "Oracle dùng GT chọn cùng chiều, với cách cắt giữ tỉ lệ.",
}
XUONG_THAN = (*ANGLE_DEFS.values(), (5, 6), (11, 12))


def cat_bien_the(anh, hop, input_size, padding, rot_deg, scale=None):
    """Cắt như cat_nguoi và giữ cả hai chiều affine để so trên hệ ảnh gốc."""
    cao, rong = input_size
    tam, scale_goc = bbox_to_center_scale(hop, aspect=rong / cao, padding=padding)
    scale = scale_goc if scale is None else scale
    kich_thuoc = (rong, cao)
    thuan = get_affine(tam, scale, rot_deg, kich_thuoc)
    nghich = get_affine(tam, scale, rot_deg, kich_thuoc, inv=True)
    anh_cat = cv2.warpAffine(anh, thuan.astype(np.float32), kich_thuoc, flags=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(anh_cat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN_IMAGENET) / STD_IMAGENET
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))), thuan, nghich


def scale_xoay(hop, input_size, giu):
    """Tính kích thước cửa sổ ảnh nguồn theo trục đã xoay 90°."""
    cao, rong = input_size
    tam, scale_goc = bbox_to_center_scale(hop, aspect=rong / cao, padding=1.25)
    canh_xoay = (np.asarray(hop[2:]) - hop[:2])[::-1]
    if giu:
        # Nới cửa sổ cùng một hệ số ở hai trục để không bóp méo góc khớp.
        he_so = max(1.0, float(np.max(1.1 * canh_xoay / scale_goc)))
        return scale_goc * he_so, he_so > 1.0
    nua_canh = canh_xoay / 2
    hop_xoay = np.r_[tam - nua_canh, tam + nua_canh]
    _, scale_vua = bbox_to_center_scale(hop_xoay, aspect=rong / cao, padding=1.25)
    return scale_vua, False


def chon_chieu_oracle(gt, affine_cong, affine_tru):
    """Chọn phía có vai cao hơn chân dựa trên nhãn, chỉ để chẩn đoán."""
    def diem_thay(chi_so):
        diem = gt[chi_so]
        return diem[(diem[:, 2] > 0) & np.isfinite(diem[:, :2]).all(axis=1), :2]

    vai = diem_thay([5, 6])
    chan = diem_thay([15, 16])
    if not len(chan):
        chan = diem_thay([11, 12])
    if len(vai) and len(chan):
        giua = np.stack([vai.mean(axis=0), chan.mean(axis=0)])
        for chieu, affine in ((90, affine_cong), (-90, affine_tru)):
            y_vai, y_chan = affine_points(giua, affine)[:, 1]
            if y_vai < y_chan:
                return chieu, False
    return 90, True


def cat_cac_bien_the(anh, hop, input_size, lop):
    cac_cat = {ten: cat_bien_the(anh, hop, input_size, pad, 0) for ten, pad in CAC_PAD.items()}
    phong_them = False
    if lop != "squat":
        scale_vua, _ = scale_xoay(hop, input_size, giu=False)
        scale_giu, phong_them = scale_xoay(hop, input_size, giu=True)
        for tien_to, scale in (("xoay_vua", scale_vua), ("xoay_giu", scale_giu)):
            for chieu in (90, -90):
                cac_cat[f"{tien_to}_{chieu:+d}"] = cat_bien_the(anh, hop, input_size, 1.25, chieu, scale)
    return cac_cat, phong_them


def _chon_lr_tung_phan(pred, gt, gt_lr):
    gt_chon = gt.copy()
    doi = []
    cac_cap = [cap for cap in FLIP_PAIRS if cap[0] >= 5]
    for cap_nhom in (cac_cap[:3], cac_cap[3:]):
        chi_so = [i for cap in cap_nhom for i in cap]
        p = pred[..., chi_so, :2]
        a = gt[..., chi_so, :]
        b = gt_lr[..., chi_so, :]
        sai_a = np.linalg.norm(p - a[..., :2], axis=-1)
        sai_b = np.linalg.norm(p - b[..., :2], axis=-1)
        # Mẫu số bằng nhau vì chỉ xét giao của hai tập khớp có nhãn.
        chung = (a[..., 2] > 0) & (b[..., 2] > 0) & np.isfinite(sai_a) & np.isfinite(sai_b)
        doi_nhom = np.where(chung, sai_b, 0).sum(axis=-1) < np.where(chung, sai_a, 0).sum(axis=-1)
        gt_chon[..., chi_so, :] = np.where(np.asarray(doi_nhom)[..., None, None], b, a)
        doi.append(doi_nhom)
    return gt_chon, *doi


def ghep_lr_tung_phan(pred, gt, gt_lr):
    """Ghép tay và chân độc lập, mang theo cả visibility của bên được chọn."""
    return _chon_lr_tung_phan(pred, gt, gt_lr)[0]


def nhom_nghieng(goc_degrees):
    goc = np.asarray(goc_degrees)
    return np.select(
        [(0 <= goc) & (goc < 30), (30 <= goc) & (goc < 60), (60 <= goc) & (goc <= 90)],
        [0, 1, 2], default=-1,
    )


def mat_na_du_than(gt):
    return (gt[..., 5:17, 2] == 1).all(axis=-1)


def trung_vi_truot(xy):
    """Trung vị theo từng tọa độ với tối đa hai khung mỗi phía."""
    return np.asarray([np.median(xy[max(0, i - 2):i + 3], axis=0) for i in range(len(xy))])


def pred_hinh_hoc(pred, detected):
    pred = np.asarray(pred, dtype=np.float64).copy()
    pred[..., 2] = detected[:, None] & np.isfinite(pred[..., :2]).all(axis=-1)
    return pred


def ghep_lr_ca_khung(pred, gt, gt_lr, bbox, detected):
    """Lặp đúng lựa chọn chưa trả ra từ tinh_metrics để tính bias và MAE từng khung."""
    scale = np.max(bbox[:, 2:] - bbox[:, :2], axis=1, keepdims=True)
    nguong = 0.2 * scale
    co_the_dung = (scale > 0) & detected[:, None]

    def so_khop_dung(nhan):
        khoang_cach = np.linalg.norm(pred[:, 5:17, :2] - nhan[:, 5:17, :2], axis=-1)
        return ((khoang_cach <= nguong) & (nhan[:, 5:17, 2] > 0) & co_the_dung).sum(axis=1)

    doi = so_khop_dung(gt_lr) > so_khop_dung(gt)
    return np.where(doi[:, None, None], gt_lr, gt)


def sai_so_co_dau(mau):
    pred, gt, gt_lr, hop, detected = (mau[k] for k in ("pred17", "gt17", "gt17_lr", "bbox", "detected"))
    gt_chon = ghep_lr_ca_khung(pred, gt, gt_lr, hop, detected)
    goc_pred = joint_angles(pred_hinh_hoc(pred, detected))
    goc_gt = joint_angles(gt_chon)
    return {ten: goc_pred[ten] - goc_gt[ten] for ten in ANGLE_DEFS}


def mae_tung_khung(mau):
    sai = np.abs(np.stack(list(sai_so_co_dau(mau).values()), axis=1))
    dem = np.isfinite(sai).sum(axis=1)
    return np.divide(np.nansum(sai, axis=1), dem, out=np.full(len(sai), np.nan), where=dem > 0)


def mau_cham(chuoi, pred, detected):
    gt, bbox = chuoi["gt17"], chuoi["bbox"]
    return {
        "lop": chuoi["label"], "fps": chuoi["fps"], "gt17": gt,
        "gt17_lr": chuoi["gt17_lr"], "bbox": bbox, "detected": detected,
        "pred17": e0.ep_tru_khong_phat_hien(pred, gt, bbox, detected),
        "thoi_gian_infer_s": 0.0, "thoi_gian_dau_cuoi_s": 0.0,
    }


def _so_hinh_hoc(mae):
    return {GOC_MAE: mae["mean"], GOC_RIENG: mae["per_angle"]}


def diem_bien_the(cac_mau):
    so = e0.tinh_metrics(cac_mau, can_chinh_lr_mae=True)
    theo_goc = so[GOC_RIENG]
    nhom = {}
    for ten, cap in e0.MAE_NHOM.items():
        hop_le = [theo_goc[goc] for goc in cap if np.isfinite(theo_goc[goc])]
        nhom[ten] = float(np.mean(hop_le)) if hop_le else np.nan
    return {
        **{k: so[k] for k in ("so_khung", GOC_MAE, GOC_RIENG, PCK_LR, "pck_mean")},
        "mae_goc_hinh_hoc_nhom": nhom,
        "so_khung_mat_nguoi": sum(int((~m["detected"]).sum()) for m in cac_mau),
    }


def loc_mau(mau, mask):
    khoa = ("pred17", "gt17", "gt17_lr", "bbox", "detected")
    return {**mau, **{k: mau[k][mask] for k in khoa}}


def do_theo_nhom(cac_mau, tao_nhom, ten_nhom):
    chi_so = [tao_nhom(mau["gt17"]) for mau in cac_mau]
    thong_ke = {}
    for i, ten in enumerate(ten_nhom):
        nhom = [loc_mau(m, s == i) for m, s in zip(cac_mau, chi_so) if (s == i).any()]
        thong_ke[ten] = diem_bien_the(nhom) if nhom else {"so_khung": 0, GOC_MAE: np.nan}
    return thong_ke


def _trung_diem_thay(gt, chi_so):
    """Trung điểm các khớp nhìn thấy trong nhóm (vd hai vai); không thấy khớp nào → NaN."""
    diem = gt[:, chi_so, :2]
    thay = (gt[:, chi_so, 2] > 0)[..., None]
    dem = thay.sum(axis=1)
    return np.divide((diem * thay).sum(axis=1), dem, out=np.full((len(gt), 2), np.nan), where=dem > 0)


def nghieng_than_gt(gt):
    """Độ nghiêng thân của nhãn (0° = dựng đứng trong ảnh, 90° = nằm ngang).

    Leader sửa: bản đầu đòi đủ cả hai vai và hai hông, nên mọi khung quay ngang (squat, push-up nhìn nghiêng — chỉ
    thấy một bên) bị loại. Dùng trung điểm các vai/hông NHÌN THẤY: góc thân không đổi nhiều khi chỉ thấy một bên.
    """
    gia = np.zeros((len(gt), 17, 3))
    gia[:, 5, :2] = gia[:, 6, :2] = _trung_diem_thay(gt, [5, 6])
    gia[:, 11, :2] = gia[:, 12, :2] = _trung_diem_thay(gt, [11, 12])
    return trunk_inclination(gia)


def nhom_nghieng_gt(gt):
    return nhom_nghieng(nghieng_than_gt(gt))


# G6: chiều dài đoạn chi NGẮN hơn trong hai đoạn tạo góc, chia cho cạnh dài hộp nhãn.
CAC_NHOM_DOAN = ("<0,05", "0,05–0,10", "0,10–0,20", "≥0,20")


def nhom_doan_ngan(ti_le):
    """Xếp tỉ lệ đoạn ngắn / cạnh hộp vào 4 nhóm; NaN → -1."""
    ti_le = np.asarray(ti_le, dtype=np.float64)
    return np.select([ti_le < 0.05, ti_le < 0.10, ti_le < 0.20, ti_le >= 0.20], [0, 1, 2, 3], default=-1)


def do_doan_ngan(cac_mau):
    """G6 — sai số góc theo độ dài đoạn chi (đo ảnh hưởng của chi bị co ngắn khi chĩa về camera).

    Đoạn càng ngắn trong ảnh thì lệch vài pixel càng làm góc 2D đổi nhiều. Nếu MAE dồn vào nhóm đoạn ngắn,
    phần lớn lỗi đến từ góc nhìn (giới hạn của góc 2D), không hẳn do model đặt điểm tệ.
    MAE ở đây là trung bình trên MỌI cặp (khung, góc) hợp lệ trong nhóm — không phải trung bình của MAE từng góc.
    """
    sai_nhom = {ten: [] for ten in CAC_NHOM_DOAN}
    for mau in cac_mau:
        sai = sai_so_co_dau(mau)
        gt_chon = ghep_lr_ca_khung(mau["pred17"], mau["gt17"], mau["gt17_lr"], mau["bbox"], mau["detected"])
        canh = np.max(mau["bbox"][:, 2:] - mau["bbox"][:, :2], axis=1)
        for ten_goc, (i, j, k) in ANGLE_DEFS.items():
            doan = np.minimum(np.linalg.norm(gt_chon[:, i, :2] - gt_chon[:, j, :2], axis=1),
                              np.linalg.norm(gt_chon[:, k, :2] - gt_chon[:, j, :2], axis=1))
            nhom = nhom_doan_ngan(np.divide(doan, canh, out=np.full(len(canh), np.nan), where=canh > 0))
            for so, ten in enumerate(CAC_NHOM_DOAN):
                gia_tri = np.abs(sai[ten_goc][nhom == so])
                sai_nhom[ten].append(gia_tri[np.isfinite(gia_tri)])
    ket_qua = {}
    for ten, cac in sai_nhom.items():
        gop = np.concatenate(cac) if cac else np.zeros(0)
        ket_qua[ten] = {"so_cap": int(gop.size), "mae": float(gop.mean()) if gop.size else np.nan}
    return ket_qua


def do_lr_tung_phan(cac_mau, mae_ca_khung):
    gt, gt_lr, pred, detected = (
        np.concatenate([m[k] for m in cac_mau]) for k in ("gt17", "gt17_lr", "pred17", "detected")
    )
    nhan, doi_tay, doi_chan = _chon_lr_tung_phan(pred, gt, gt_lr)
    n = int(detected.sum())
    return {
        "mae_ghep_ca_khung": mae_ca_khung,
        **_so_hinh_hoc(angle_mae(pred_hinh_hoc(pred, detected), nhan)),
        "so_khung_tinh_ti_le": n,
        "phan_tram_tay_doi": float(100 * doi_tay[detected].mean()) if n else np.nan,
        "phan_tram_chan_doi": float(100 * doi_chan[detected].mean()) if n else np.nan,
        "phan_tram_tay_chan_khac": float(100 * (doi_tay != doi_chan)[detected].mean()) if n else np.nan,
    }


def lam_muot_mau(mau, mot_euro):
    pred = mau["pred17"].copy()
    # Tách đoạn để toạ độ ép trượt hoặc khớp không hữu hạn không lan sang khung bên cạnh.
    hop_le = mau["detected"] & np.isfinite(pred[..., :2]).all(axis=(1, 2))
    bien = np.flatnonzero(np.diff(np.r_[False, hop_le, False]))
    for dau, cuoi in bien.reshape(-1, 2):
        xy = pred[dau:cuoi, :, :2]
        if mot_euro:
            loc = OneEuroFilter(min_cutoff=1.0, beta=0.01)
            xy[:] = [loc(diem, i / mau["fps"]) for i, diem in enumerate(xy, dau)]
        else:
            xy[:] = trung_vi_truot(xy)
    return {**mau, "pred17": pred}


def do_bias(cac_mau):
    sai = [sai_so_co_dau(mau) for mau in cac_mau]
    ket_qua = {}
    for goc in ANGLE_DEFS:
        gia_tri = np.concatenate([mau[goc] for mau in sai])
        gia_tri = gia_tri[np.isfinite(gia_tri)]
        ket_qua[goc] = {
            "so_cap": int(gia_tri.size),
            "trung_binh": float(gia_tri.mean()) if gia_tri.size else np.nan,
            "do_lech_chuan": float(gia_tri.std()) if gia_tri.size else np.nan,
        }
    return ket_qua


def do_bo_sung(theo_lop):
    ket_qua = {ten: {} for ten in (G1, G3, G4, G5, G6, BIAS)}
    for lop, mau in theo_lop.items():
        goc = diem_bien_the(mau)
        ket_qua[G6][lop] = do_doan_ngan(mau)
        ket_qua[G1][lop] = do_theo_nhom(mau, nhom_nghieng_gt, CAC_NHOM_NGHIENG)
        ket_qua[G3][lop] = do_lr_tung_phan(mau, goc[GOC_MAE])
        ket_qua[G4][lop] = do_theo_nhom(mau, mat_na_du_than, ("thiếu", "đủ"))
        ket_qua[G5][lop] = {
            "goc": goc,
            "one_euro": diem_bien_the([lam_muot_mau(m, True) for m in mau]),
            "trung_vi_5_khong_nhan_qua": diem_bien_the([lam_muot_mau(m, False) for m in mau]),
        }
        ket_qua[BIAS][lop] = do_bias(mau)
    if len(theo_lop) > 1:
        gop = [m for cac_mau in theo_lop.values() for m in cac_mau]
        ket_qua[G1]["gộp"] = do_theo_nhom(gop, nhom_nghieng_gt, CAC_NHOM_NGHIENG)
    return ket_qua


def doc_chuoi(row):
    gt = e0.gt_coco17_cho_chuoi(row)
    so_nhan = len(gt["gt17"])
    n = min(so_nhan, len(gt["frames"]))
    if not n:
        raise ValueError(f"Chuỗi {row['seq_id']} thiếu ảnh hoặc nhãn Penn.")
    if n < so_nhan:
        print(f"Cảnh báo {row['seq_id']}: có {so_nhan} nhãn và {n} khung ảnh.", flush=True)
    if not math.isfinite(row["fps"]) or row["fps"] <= 0:
        raise ValueError(f"FPS không hợp lệ ở chuỗi {row['seq_id']}: {row['fps']}.")
    bbox = gt["bbox"][:n]
    return {
        **row, "gt17": gt["gt17"][:n], "frames": gt["frames"][:n], "bbox": bbox,
        "gt17_lr": e0.doi_cho_trai_phai_than(gt["gt17"][:n]),
        "co_hop": np.isfinite(bbox).all(axis=1) & (bbox[:, 2:] > bbox[:, :2]).all(axis=1),
    }


def dau_chuoi(chuoi):
    # Phát hiện cache cũ khi đường dẫn khung, nhãn, hộp hoặc FPS thay đổi.
    sha = hashlib.sha256()
    for k in ("gt17", "bbox"):
        sha.update(chuoi[k].tobytes())
    sha.update(repr((chuoi["fps"], chuoi["label"], tuple(map(str, chuoi["frames"])))).encode("utf-8"))
    return sha.hexdigest()


def luu_cache(path, du_lieu):
    # Chỉ đổi tên sau khi ghi xong để lần chạy khác không thấy cache dở dang.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tam = Path(f.name)
        try:
            np.savez_compressed(f, **du_lieu)
            f.close()
            tam.replace(path)
        finally:
            f.close()
            tam.unlink(missing_ok=True)


def doc_cache(path, chuoi, bien_the, chi_tinh, khoa_them=()):
    n = len(chuoi["frames"])
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as zip_file:
                du_lieu = {k: zip_file[k] for k in (*bien_the, "detected", "dau_chuoi", *khoa_them)}
            detected = du_lieu["detected"]
            if (du_lieu["dau_chuoi"].item() == dau_chuoi(chuoi)
                    and detected.shape == (n,) and detected.dtype == np.bool_
                    and (not khoa_them or _meta_cache_e1_hop_le(du_lieu, chuoi))
                    and all(du_lieu[k].shape == (n, 17, 3) for k in bien_the)):
                return du_lieu
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    if chi_tinh:
        raise ValueError(f"--chi-tinh thiếu cache hợp lệ cho chuỗi {chuoi['seq_id']}: {path}. "
                         "Chạy một lượt suy luận cho chuỗi này để tạo cache.")
    return None


def _meta_cache_e1_hop_le(du_lieu, chuoi):
    kich_thuoc = du_lieu["input_size"]
    detected = du_lieu["detected"]
    chieu = du_lieu["chieu_oracle"]
    return (kich_thuoc.shape == (2,) and np.issubdtype(kich_thuoc.dtype, np.integer)
            and bool((kich_thuoc > 0).all())
            and np.array_equal(detected, chuoi["co_hop"])
            and all(du_lieu[k].shape == detected.shape and du_lieu[k].dtype == np.bool_
                    for k in ("phong_them", "oracle_mac_dinh"))
            and chieu.shape == detected.shape
            and (chuoi["label"] != "pushup" or bool(np.isin(chieu[detected], (-90, 90)).all())))


@torch.inference_mode()
def chay_e1(chuoi, model, device):
    lop = chuoi["label"]
    bien_the = BIEN_THE[lop]
    n = len(chuoi["frames"])
    du_lieu = {ten: np.zeros((n, 17, 3), dtype=np.float64) for ten in bien_the}
    detected = chuoi["co_hop"]
    du_lieu.update(detected=detected, dau_chuoi=dau_chuoi(chuoi), input_size=np.array(model.input_size))
    phong = np.zeros(n, dtype=bool)
    mac_dinh = np.zeros(n, dtype=bool)
    chieu_oracle = np.zeros(n, dtype=np.int16)
    te_nhat = None

    for i in np.flatnonzero(detected):
        anh = doc_anh_unicode(chuoi["frames"][i])
        cac_cat, phong[i] = cat_cac_bien_the(anh, chuoi["bbox"][i], model.input_size, lop)
        batch = torch.stack([cat[0] for cat in cac_cat.values()]).to(device)
        diem = model.decode(model(batch))
        if torch.is_tensor(diem):
            diem = diem.cpu().numpy()
        for (ten, (_, _, nghich)), pred in zip(cac_cat.items(), diem):
            du_lieu[ten][i, :, :2] = affine_points(pred[:, :2], nghich)
            du_lieu[ten][i, :, 2] = pred[:, 2]
        if lop == "pushup":
            chieu, mac_dinh[i] = chon_chieu_oracle(
                chuoi["gt17"][i], cac_cat["xoay_vua_+90"][1], cac_cat["xoay_vua_-90"][1],
            )
            chieu_oracle[i] = chieu
            for tien_to in ("xoay_vua", "xoay_giu"):
                du_lieu[f"{tien_to}_dung"][i] = du_lieu[f"{tien_to}_{chieu:+d}"][i]

            # Giữ tối đa một ảnh mỗi chuỗi để vẽ mà không đọc lại khung đã suy luận.
            mau = {
                "pred17": du_lieu["goc"][i:i + 1], "detected": detected[i:i + 1],
                **{k: chuoi[k][i:i + 1] for k in ("gt17", "gt17_lr", "bbox")},
            }
            mae = mae_tung_khung(mau)[0]
            if np.isfinite(mae) and (te_nhat is None or mae > te_nhat[0]):
                te_nhat = (mae, i, {k: cac_cat[k] for k in ("goc", f"xoay_vua_{chieu:+d}", f"xoay_giu_{chieu:+d}")})

    du_lieu.update(phong_them=phong, oracle_mac_dinh=mac_dinh, chieu_oracle=chieu_oracle)
    return du_lieu, te_nhat


def chay_e0(chuoi):
    from fitcoach.pose.mediapipe_backend import duong_model

    tai_san = duong_model()
    if not tai_san.is_file() or tai_san.stat().st_size == 0:
        raise ValueError(f"--e0 cần model MediaPipe cục bộ: {tai_san}.")
    ket_qua = e0.chay_clip_do_thoi_gian(chuoi["frames"], chuoi["fps"])
    return {"goc": ket_qua["kps17"], "detected": ket_qua["detected"], "dau_chuoi": dau_chuoi(chuoi)}


def _anh_bgr(cat):
    rgb = cat.numpy().transpose(1, 2, 0) * STD_IMAGENET + MEAN_IMAGENET
    rgb = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def ve_khop(anh, kps, affine, mau, xuong):
    xy = affine_points(kps[..., :2], affine)
    cao, rong = anh.shape[:2]
    thay = ((kps[:, 2] > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < rong)
            & (xy[:, 1] >= 0) & (xy[:, 1] < cao))
    for cap in XUONG_THAN if xuong else ():
        for a, b in zip(cap, cap[1:]):
            if thay[a] and thay[b]:
                cv2.line(anh, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), mau, 1, cv2.LINE_AA)
    for x, y in np.rint(xy[thay]).astype(int):
        cv2.circle(anh, (x, y), 2, mau, -1, cv2.LINE_AA)


def ghi_chu(anh, cac_dong):
    # Thêm dải chữ ngoài vùng cắt để giữ nguyên phần model nhìn thấy.
    anh = cv2.copyMakeBorder(anh, 0, 17 * len(cac_dong) + 2, 0, 0, cv2.BORDER_CONSTANT)
    for i, dong in enumerate(cac_dong):
        y = anh.shape[0] - 7 - 17 * (len(cac_dong) - 1 - i)
        cv2.putText(anh, dong, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)
    return anh


def so_in(so, so_le=2):
    return f"{so:.{so_le}f}" if so is not None and np.isfinite(so) else "—"


def tao_o_hinh(chuoi, du_lieu, i, mae, cac_cat):
    chieu = int(du_lieu["chieu_oracle"][i])
    ten_cat = ("goc", f"xoay_vua_{chieu:+d}", f"xoay_giu_{chieu:+d}")
    if cac_cat is None:
        # Khi đọc cache chỉ cần giải mã ảnh đã được chọn để minh họa.
        anh = doc_anh_unicode(chuoi["frames"][i])
        cac_cat, _ = cat_cac_bien_the(anh, chuoi["bbox"][i], tuple(du_lieu["input_size"]), "pushup")
    gt = chuoi["gt17"][i:i + 1]
    gt_lr = chuoi["gt17_lr"][i:i + 1]
    bbox = chuoi["bbox"][i:i + 1]
    detected = du_lieu["detected"][i:i + 1]
    pred_goc, pred_giu = (pred_hinh_hoc(du_lieu[k][i:i + 1], detected)[0] for k in ("goc", "xoay_giu_dung"))
    pred_goc[1:5, 2] = pred_giu[1:5, 2] = 0  # Penn không có mắt/tai riêng.
    affine_goc = cac_cat["goc"][1]
    anh_goc = _anh_bgr(cac_cat["goc"][0])
    ve_khop(anh_goc, gt[0], affine_goc, (0, 235, 0), xuong=True)
    ve_khop(anh_goc, pred_goc, affine_goc, (0, 0, 255), xuong=True)
    ve_khop(anh_goc, pred_giu, affine_goc, (255, 110, 30), xuong=True)
    mae_giu = mae_tung_khung({
        "pred17": du_lieu["xoay_giu_dung"][i:i + 1], "gt17": gt,
        "gt17_lr": gt_lr, "bbox": bbox, "detected": detected,
    })[0]
    nhan = f"{chuoi['seq_id']} / khung {i}"
    te_nhat = ghi_chu(anh_goc, [nhan, f"MAE {so_in(mae, 1)} / {so_in(mae_giu, 1)} deg"])

    cac_o = []
    for idx, (ten, key) in enumerate(zip(("goc", *CAC_ORACLE), ten_cat)):
        tensor, affine, _ = cac_cat[key]
        o = _anh_bgr(tensor)
        pred = pred_hinh_hoc(du_lieu[ten][i:i + 1], detected)[0]
        ve_khop(o, pred, affine, (0, 255, 255), xuong=False)
        cac_o.append(ghi_chu(o, [nhan if idx == 0 else "", ten]))
    return te_nhat, np.hstack(cac_o), float(mae_giu)


def ghi_hinh(path, anh):
    thanh_cong, buffer = cv2.imencode(".jpg", anh)
    if not thanh_cong:
        raise RuntimeError(f"Không mã hóa được hình {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer.tofile(path)


def luoi_hinh(cac_o, so_cot):
    so_cot = min(so_cot, len(cac_o))
    thieu = -len(cac_o) % so_cot
    cac_o = cac_o + [np.zeros_like(cac_o[0])] * thieu
    return np.vstack([np.hstack(cac_o[i:i + so_cot]) for i in range(0, len(cac_o), so_cot)])


def tao_hinh(cac_ung_vien, thu_muc):
    te_nhat = sorted(cac_ung_vien, key=lambda ung_vien: (-ung_vien[0], ung_vien[1]))[:12]
    if not te_nhat:
        return {"te_nhat_pushup": [], "xoay_vi_du": [], "tep": []}
    cac_o, cac_hang, thong_ke = [], [], []
    for mae, seq_id, i, chuoi, du_lieu, cat in te_nhat:
        o, hang, mae_giu = tao_o_hinh(chuoi, du_lieu, i, mae, cat)
        cac_o.append(o)
        cac_hang.append(hang)
        thong_ke.append({"seq_id": seq_id, "khung": i, "mae_goc": float(mae), "mae_xoay_giu_dung": mae_giu})
    tep = [thu_muc / "te_nhat_pushup.jpg", thu_muc / "xoay_vi_du.jpg"]
    ghi_hinh(tep[0], luoi_hinh(cac_o, 4))
    ghi_hinh(tep[1], np.vstack(cac_hang[:4]))
    return {"te_nhat_pushup": thong_ke, "xoay_vi_du": thong_ke[:4], "tep": list(map(str, tep))}


def kiem_tra_cheo(theo_lop, tep, ten_model):
    if not tep.is_file():
        print(f"{ten_model} chưa có JSON đối chiếu {tep.name}.")
        return {"tep": str(tep), "trang_thai": "thiếu tệp"}
    tham_chieu = json.loads(tep.read_text(encoding="utf-8"))["theo_lop"]
    ket_qua = {}
    for lop, metrics in theo_lop.items():
        cu = tham_chieu.get(lop)
        if cu is None:
            print(f"{ten_model} {lop} chưa có lớp đối chiếu trong {tep.name}.")
            ket_qua[lop] = {"trang_thai": "thiếu lớp"}
            continue
        cap_so = {k: (metrics[k], cu.get(k)) for k in (GOC_MAE, PCK_LR, "pck_mean")}
        for goc in ANGLE_DEFS:
            cap_so[goc] = (metrics[GOC_RIENG][goc], cu.get(GOC_RIENG, {}).get(goc))
        chenh = {}
        khop = True
        for ten, (moi, goc) in cap_so.items():
            co_moi = moi is not None and np.isfinite(moi)
            co_goc = goc is not None and np.isfinite(goc)
            d = float(moi - goc) if co_moi and co_goc else None
            chenh[ten] = d
            dung_sai = 0.001 if ten in (PCK_LR, "pck_mean") else 0.05
            khop &= co_moi == co_goc and (d is None or abs(d) <= dung_sai)
        trang_thai = "KHỚP" if khop else "LỆCH"
        ket_qua[lop] = {"trang_thai": trang_thai, "chenh_lech": chenh}
        max_goc = max((abs(chenh[k]) for k in ANGLE_DEFS if chenh[k] is not None), default=None)
        print(f"{ten_model} {lop} {trang_thai} · ΔMAE {so_in(chenh[GOC_MAE], 4)}° · "
              f"max |Δ góc| {so_in(max_goc, 4)}° · ΔPCK bất biến {so_in(chenh[PCK_LR], 5)} · "
              f"ΔPCK thẳng {so_in(chenh['pck_mean'], 5)}")
    return {"tep": str(tep), "theo_lop": ket_qua, "dung_sai_mae_do": 0.05, "dung_sai_pck": 0.001}


def in_bien_the(theo_lop):
    for lop, cac_so in theo_lop.items():
        print(f"\n{lop} · G1 hướng người / G2 độ phân giải")
        print(f"{'Biến thể':<20} {'PCK bất biến':>13} {'MAE°':>7} {'Khuỷu':>7} {'Vai':>7} {'Gối':>7} {'Hông':>7}")
        for ten, so in cac_so.items():
            nhom = so["mae_goc_hinh_hoc_nhom"]
            goc = " ".join(f"{so_in(nhom[k]):>7}" for k in ("elbow", "shoulder", "knee", "hip"))
            print(f"{ten:<20} {so_in(so[PCK_LR], 4):>13} {so_in(so[GOC_MAE]):>7} {goc}")


def in_theo_nghieng(theo_nghieng):
    for lop, cac_bt in theo_nghieng.items():
        print(f"\n{lop} · {G12_NGHIENG} · MAE° (số khung)")
        print(f"{'Biến thể':<20} " + " ".join(f"{n:>16}" for n in CAC_NHOM_NGHIENG))
        for bt, nhom in cac_bt.items():
            o = " ".join(f"{so_in(nhom[n][GOC_MAE]) + ' (' + str(nhom[n]['so_khung']) + ')':>16}" for n in CAC_NHOM_NGHIENG)
            print(f"{bt:<20} {o}")


def hang_bo_sung(ten, so):
    """Tạo hàng có cùng khóa để in E1 và E0 cạnh nhau."""
    for lop, gia_tri in so.items():
        if ten in (G1, G4):
            for nhom, m in gia_tri.items():
                yield f"{lop} {nhom}", f"{so_in(m[GOC_MAE])} ({m['so_khung']})"
        elif ten == G3:
            yield f"{lop} MAE cả khung → từng phần", f"{so_in(gia_tri['mae_ghep_ca_khung'])} → {so_in(gia_tri[GOC_MAE])}"
            for k, nhan in (("tay_doi", "tay đổi"), ("chan_doi", "chân đổi"), ("tay_chan_khac", "tay/chân khác")):
                yield f"{lop} {nhan} (%)", so_in(gia_tri[f"phan_tram_{k}"])
        elif ten == G6:
            for nhom, m in gia_tri.items():
                yield f"{lop} đoạn {nhom}", f"{so_in(m['mae'])} ({m['so_cap']})"
        elif ten == G5:
            for key, nhan in (("goc", "gốc"), ("one_euro", "One Euro"), ("trung_vi_5_khong_nhan_qua", "trung vị 5")):
                yield f"{lop} {nhan}", so_in(gia_tri[key][GOC_MAE])
        else:
            for goc, m in gia_tri.items():
                yield f"{lop} {goc}", f"{so_in(m['trung_binh'])} ± {so_in(m['do_lech_chuan'])} ({m['so_cap']})"


def in_bo_sung(e1, mediapipe):
    for ten in (G1, G3, G4, G5, G6, BIAS):
        nhan = {G1: "G1a · MAE° (số khung)", G4: "MAE° (số khung)", G6: "MAE° mọi cặp (số cặp khung×góc)",
                BIAS: "độ · trung bình ± SD (số cặp)"}
        print(f"\n{ten}" + (f" · {nhan[ten]}" if ten in nhan else ""))
        cot_e0 = dict(hang_bo_sung(ten, mediapipe[ten])) if mediapipe else {}
        duoi = f" {'E0':>24}" if mediapipe else ""
        print(f"{'Lớp / phép đo':<37} {'E1':>24}{duoi}")
        for nhom, so in hang_bo_sung(ten, e1[ten]):
            duoi = f" {cot_e0.get(nhom, '—'):>24}" if mediapipe else ""
            print(f"{nhom:<37} {so:>24}{duoi}")


def chon_rows(manifest, cac_lop, max_seq):
    rows = [r for r in e0.doc_manifest_test(manifest) if r["label"] in cac_lop]
    if max_seq is None:
        return e0.chon_chuoi_test(rows)
    # Helper nhận giới hạn tổng, nên áp dụng riêng theo lớp như yêu cầu lượt thử.
    return [r for lop in e0.THU_TU_LOP if lop in cac_lop
            for r in e0.chon_chuoi_test([m for m in rows if m["label"] == lop], max_seq)]


def thu_thap(rows, sha256, args, device):
    thu_muc = cache_dir("chan_doan_pushup") / sha256[:12]
    model = None
    theo_lop, mau_e0, ung_vien = {}, [], []
    dem_oracle = 0
    dem_phong = {}
    du_lieu_chay = {"E1_chuoi_cache": 0, "E1_chuoi_suy_luan": 0, "E0_chuoi_cache": 0, "E0_chuoi_suy_luan": 0}
    for i, row in enumerate(rows, 1):
        lop, seq_id = row["label"], row["seq_id"]
        if seq_id in ("", ".", "..") or Path(seq_id).name != seq_id or "\\" in seq_id or ":" in seq_id:
            raise ValueError(f"seq_id không hợp lệ cho tên cache: {seq_id!r}.")
        chuoi = doc_chuoi(row)
        path = thu_muc / f"{seq_id}.npz"
        bien_the = BIEN_THE[lop]
        du_lieu = doc_cache(path, chuoi, bien_the, args.chi_tinh,
                            ("input_size", "phong_them", "oracle_mac_dinh", "chieu_oracle"))
        te_nhat = None
        if du_lieu is None:
            if model is None:
                model, sha_nap = nap_model(args.ckpt)
                if sha_nap != sha256:
                    raise ValueError("Checkpoint đã thay đổi trong lúc mở. Chạy lại để tạo đúng cache.")
                model = model.to(device).eval()
            du_lieu, te_nhat = chay_e1(chuoi, model, device)
            luu_cache(path, du_lieu)
            du_lieu_chay["E1_chuoi_suy_luan"] += 1
            nguon = str(device)
        else:
            du_lieu_chay["E1_chuoi_cache"] += 1
            nguon = "cache"
        detected = du_lieu["detected"]
        mau_lop = theo_lop.setdefault(lop, {ten: [] for ten in bien_the})
        for ten in bien_the:
            mau_lop[ten].append(mau_cham(chuoi, du_lieu[ten], detected))
        if lop != "squat":
            dem_phong[lop] = {ten: dem_phong.get(lop, {}).get(ten, 0) + int(du_lieu["phong_them"].sum())
                             for ten in bien_the if ten.startswith("xoay_giu_")}
        if lop == "pushup":
            dem_oracle += int(du_lieu["oracle_mac_dinh"].sum())
            if nguon == "cache" and not args.chi_tinh:
                mae = mae_tung_khung(mau_lop["goc"][-1])
                if np.isfinite(mae).any():
                    khung = int(np.nanargmax(mae))
                    te_nhat = (mae[khung], khung, None)
            if te_nhat is not None:
                mae, khung, cat = te_nhat
                ung_vien.append((mae, seq_id, khung, chuoi, du_lieu, cat))
                ung_vien.sort(key=lambda u: (-u[0], u[1]))
                del ung_vien[12:]
            if args.e0:
                path_e0 = thu_muc / "e0" / path.name
                du_lieu_e0 = doc_cache(path_e0, chuoi, ("goc",), args.chi_tinh)
                if du_lieu_e0 is None:
                    du_lieu_e0 = chay_e0(chuoi)
                    luu_cache(path_e0, du_lieu_e0)
                    du_lieu_chay["E0_chuoi_suy_luan"] += 1
                else:
                    du_lieu_chay["E0_chuoi_cache"] += 1
                mau_e0.append(mau_cham(chuoi, du_lieu_e0["goc"], du_lieu_e0["detected"]))
        print(f"[{i}/{len(rows)}] {lop} {seq_id} · {len(detected)} khung · "
              f"mất hộp {int((~detected).sum())} · {nguon}", flush=True)
    return theo_lop, mau_e0, ung_vien, dem_oracle, dem_phong, du_lieu_chay


def main(argv=None):
    bat_dau = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=data_root() / "models/pose/e1_h2/best.pth")
    ap.add_argument("--manifest", type=Path, default=data_root() / "manifests/penn_action.csv")
    ap.add_argument("--lop", default=",".join(CAC_LOP), help="Các lớp Penn, cách nhau bằng dấu phẩy")
    ap.add_argument("--max-seq", type=int, help="Số chuỗi tối đa mỗi lớp khi chạy thử")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--e0", action="store_true", help="So thêm với MediaPipe VIDEO trên push-up")
    ap.add_argument("--chi-tinh", action="store_true", help="Tính lại số đo từ cache dự đoán")
    ap.add_argument("--out", type=Path, help="Đường dẫn JSON kết quả")
    args = ap.parse_args(argv)
    lop = tuple(dict.fromkeys(ten.strip() for ten in args.lop.split(",")))
    if not lop or set(lop) - set(CAC_LOP):
        ap.error(f"--lop cần một hoặc nhiều lớp trong {', '.join(CAC_LOP)}.")
    if args.max_seq is not None and args.max_seq <= 0:
        ap.error("--max-seq phải dương.")
    if args.device == "cuda" and not args.chi_tinh and not torch.cuda.is_available():
        ap.error("Đã chọn CUDA nhưng PyTorch không nhận GPU CUDA.")
    device = torch.device("cpu" if args.chi_tinh else (
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device))
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    try:
        rows = chon_rows(args.manifest, lop, args.max_seq)
        if not rows:
            raise ValueError("Không có chuỗi Penn test thuộc các lớp đã chọn.")
        with args.ckpt.open("rb") as f:
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        print(f"{args.manifest} · {len(rows)} chuỗi test · {'chỉ tính từ cache' if args.chi_tinh else device}", flush=True)
        mau, mau_e0, ung_vien, dem_oracle, dem_phong, lan_chay = thu_thap(rows, sha256, args, device)
    except (OSError, ValueError) as exc:
        ap.exit(2, f"Lỗi chẩn đoán: {exc}\n")

    theo_lop = {ten: {bt: diem_bien_the(m) for bt, m in lop_mau.items()} for ten, lop_mau in mau.items()}
    bo_sung = do_bo_sung({ten: lop_mau["goc"] for ten, lop_mau in mau.items()})
    bo_sung[G2] = {ten: {bt: so[bt] for bt in (*CAC_PAD, *CAC_XOAY, *CAC_ORACLE) if bt in so}
                   for ten, so in theo_lop.items()}
    bo_sung[G12_NGHIENG] = {ten: {bt: do_theo_nhom(m, nhom_nghieng_gt, CAC_NHOM_NGHIENG) for bt, m in lop_mau.items()}
                            for ten, lop_mau in mau.items()}
    bo_sung[BIAS_XOAY] = {ten: {bt: do_bias(lop_mau[bt]) for bt in CAC_ORACLE if bt in lop_mau}
                          for ten, lop_mau in mau.items() if any(bt in lop_mau for bt in CAC_ORACLE)}
    mediapipe = do_bo_sung({"pushup": mau_e0}) if mau_e0 else None
    if mediapipe:
        mediapipe["theo_lop"] = {"pushup": diem_bien_the(mau_e0)}

    in_bien_the(theo_lop)
    in_theo_nghieng(bo_sung[G12_NGHIENG])
    in_bo_sung(bo_sung, mediapipe)
    print(f"\nSố khung oracle mặc định +90°: {dem_oracle}")
    for ten, dem in dem_phong.items():
        print(f"{ten} · số khung nới cửa sổ xoay giữ: {dem}")

    thu_muc_kq = REPO_ROOT / "reports/results"
    doi_chieu = {"trang_thai": "bỏ qua khi --max-seq"}
    if args.max_seq is None:
        print("\nĐối chiếu với lượt P08 (gốc)")
        doi_chieu = {"E1": kiem_tra_cheo({ten: so["goc"] for ten, so in theo_lop.items()},
                                       thu_muc_kq / "E1_h2_local_penn_gt.json", "E1")}
        if mediapipe:
            doi_chieu["E0"] = kiem_tra_cheo(mediapipe["theo_lop"], thu_muc_kq / "E0_mediapipe_penn_mae_day_du.json", "E0")
    hinh = ({"trang_thai": "bỏ qua hình khi --chi-tinh"} if args.chi_tinh else
            tao_hinh(ung_vien, REPO_ROOT / "reports/hinh/e1_chan_doan"))
    thoi_gian = time.perf_counter() - bat_dau
    ket_qua = {
        "ckpt": str(args.ckpt.resolve()), "ckpt_sha256": sha256,
        "manifest": str(args.manifest.resolve()), "max_seq_moi_lop": args.max_seq,
        "seq_ids_theo_lop": {ten: [r["seq_id"] for r in rows if r["label"] == ten] for ten in theo_lop},
        "thiet_bi": str(device),
        "thiet_bi_suy_luan_e1": str(device) if lan_chay["E1_chuoi_suy_luan"] else None,
        "ten_gpu": torch.cuda.get_device_name(device) if lan_chay["E1_chuoi_suy_luan"] and device.type == "cuda" else None,
        "so_luong_cpu_torch": torch.get_num_threads(),
        "so_luong_cpu_opencv": cv2.getNumThreads(), "thoi_gian_chay_s": thoi_gian, "cache": lan_chay,
        "mo_ta_bien_the": MO_TA_BIEN_THE, "mo_ta_phep_do": MO_TA,
        "oracle_chi_chan_doan": True, "so_khung_oracle_mac_dinh": dem_oracle,
        "so_khung_phai_phong_to_xoay_giu": dem_phong,
        "E1": {"theo_lop": theo_lop, **bo_sung}, "E0": mediapipe,
        "kiem_tra_cheo": doi_chieu, "hinh": hinh,
    }
    ten_json = "E1_chan_doan_pushup.json" if args.max_seq is None else "_E1_chan_doan_pushup_smoke.json"
    out = args.out or thu_muc_kq / ten_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(e0._so_json(ket_qua), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Đã ghi {out} · {thoi_gian:.2f} s", flush=True)


if __name__ == "__main__":
    main()
