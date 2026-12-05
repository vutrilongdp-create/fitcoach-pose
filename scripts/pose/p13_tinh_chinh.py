"""Tinh chỉnh E1 theo bốn nhánh dữ liệu và xoay của thí nghiệm P13."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from functools import partial
from itertools import count, repeat
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader

from fitcoach.paths import data_root
from fitcoach.pose.dataset import PoseDataset, items_from_coco_crops
from fitcoach.pose.train import (
    _bat_dau_epoch,
    _dat_seed,
    _ghi_json_nguyen_tu,
    _khoi_tao_worker,
    _trung_binh_co_weight,
    _vram_max_mb,
    loss_theo_head,
    loss_theo_head_tung_mau,
)
from fitcoach.pose.transforms import TopDownAugment
from scripts.pose.eval_penn import nap_model


BATCH = 32
LR_DINH = 3e-4
WEIGHT_DECAY = 0.01
TI_LE_WARMUP = 0.05
CLIP_GRAD = 1.0
BUOC_KHUNG_PENN = 3
BU_SEED_PENN = 1_000_003
AUGMENT_E1 = {
    "rot": 30,
    "scale": (0.75, 1.25),
    "flip_p": 0.5,
    "color_p": 0.5,
    "blur_p": 0.2,
    "occlusion_p": 0.2,
}


def _so_buoc_warmup(so_buoc: int) -> int:
    return min(so_buoc - 1, max(1, int(so_buoc * TI_LE_WARMUP)))


def he_so_lr(buoc: int, so_buoc: int) -> float:
    """Hệ số tại bước cập nhật (đếm từ 1) của lịch đầy đủ, kể cả khi chạy thử."""
    warmup = _so_buoc_warmup(so_buoc)
    if buoc <= warmup:
        return buoc / warmup
    tien_do = (buoc - warmup) / (so_buoc - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, tien_do)))


def loss_p13(out: dict, lot: dict) -> torch.Tensor:
    """Loss từng mẫu, cho phép mỗi khung Penn chọn cách ghi nhãn ít sai hơn."""
    goc = loss_theo_head_tung_mau(out, lot, lot["weight"])
    dich_lr = {"x_target": lot["x_target_lr"], "y_target": lot["y_target_lr"]}
    doi = loss_theo_head_tung_mau(out, dich_lr, lot["weight_lr"])
    return torch.where(lot["bat_bien_lr"], torch.minimum(goc, doi), goc)


def _cac_batch(ds, batch: int, workers: int, seed: int):
    # Bỏ lô dư cuối lượt để tỷ lệ COCO/Penn luôn là 16/16 khi trộn.
    if len(ds) < batch:
        raise ValueError(f"Chỉ có {len(ds)} mẫu, cần ít nhất {batch} mẫu cho một batch.")
    loader = DataLoader(
        ds,
        batch_size=batch,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        worker_init_fn=partial(_khoi_tao_worker, rank=0),
        generator=torch.Generator().manual_seed(seed),
    )
    # Mỗi nguồn tự quay vòng và nhận seed mới, giống vòng epoch của E1.
    for luot in count():
        yield from _bat_dau_epoch(loader, luot, seed, rank=0)


def _tao_du_lieu(model, args, aug_cfg: dict):
    co_penn = args.nhanh in ("N1", "N3")
    json_coco = data_root() / "cache" / "coco_crops" / "annotations_train.json"
    items_coco = items_from_coco_crops(json_coco)
    kich_thuoc = model.input_size
    ds_coco = PoseDataset(items_coco, model.codec, kich_thuoc, augment=TopDownAugment(**aug_cfg))
    batch_coco = BATCH // 2 if co_penn else BATCH
    seed_penn = args.seed + BU_SEED_PENN
    # Hai loader chia chung ngân sách worker, vì Windows tạo tiến trình riêng
    # cho mỗi worker và mỗi tiến trình phải tự nạp PyTorch.
    workers_penn = args.workers // 2 if co_penn else 0
    workers_coco = args.workers - workers_penn
    coco = _cac_batch(ds_coco, batch_coco, workers_coco, args.seed)
    dl_cfg = {
        "coco_annotations_train": str(json_coco),
        "so_mau_coco_san_co": len(ds_coco),
        "batch_coco": batch_coco,
        "seed_coco": args.seed,
        "batch_penn": 0,
        "workers_coco": workers_coco,
        "workers_penn": workers_penn,
    }
    if not co_penn:
        return coco, repeat(None), dl_cfg

    from fitcoach.pose.penn_train import (
        P13_PENN_VAL_SPLIT,
        doc_manifest_penn,
        ghi_hoac_doc_chia,
        items_penn,
    )

    chia = ghi_hoac_doc_chia(P13_PENN_VAL_SPLIT, doc_manifest_penn())
    items = items_penn(chia["train"], buoc_khung=BUOC_KHUNG_PENN)
    ds_penn = PoseDataset(items, model.codec, kich_thuoc, augment=TopDownAugment(**aug_cfg))
    penn = _cac_batch(ds_penn, BATCH // 2, workers_penn, seed_penn)
    dl_cfg.update(
        penn_val_split=str(P13_PENN_VAL_SPLIT),
        buoc_khung_penn=BUOC_KHUNG_PENN,
        so_chuoi_penn_train=len(chia["train"]),
        so_mau_penn_san_co=len(ds_penn),
        batch_penn=BATCH // 2,
        seed_penn=seed_penn,
    )
    return coco, penn, dl_cfg


def _chuyen_batch(coco: dict, penn: dict | None, device: torch.device) -> dict:
    cac_khoa = ("image", "weight", "x_target", "y_target")
    if penn is None:
        return {k: coco[k].to(device) for k in cac_khoa}
    cac_khoa += ("weight_lr", "x_target_lr", "y_target_lr", "bat_bien_lr")
    return {k: torch.cat((coco[k], penn[k])).to(device) for k in cac_khoa}


def _chay_cac_buoc(model, coco, penn, args, device: torch.device) -> dict:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_DINH, weight_decay=WEIGHT_DECAY)
    dung_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=dung_amp)
    moc = min(args.so_buoc, args.max_steps_thu or args.so_buoc)
    lich_su, losses = [], []
    so_coco = so_penn = so_bo_qua = 0
    bat_dau = time.perf_counter()
    for buoc, lot_coco, lot_penn in zip(range(1, moc + 1), coco, penn):
        lr = LR_DINH * he_so_lr(buoc, args.so_buoc)
        for group in optimizer.param_groups:
            group["lr"] = lr
        lot = _chuyen_batch(lot_coco, lot_penn, device)
        weight = lot["weight"]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=dung_amp):
            out = model(lot["image"])
            if lot_penn is None:
                loss = loss_theo_head(out, lot, weight)
            else:
                # Giữ cách cân theo số khớp có nhãn của E1 khi gộp các mẫu.
                loss = _trung_binh_co_weight(loss_p13(out, lot), weight.sum(dim=-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        scale_truoc = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        so_bo_qua += int(scaler.get_scale() < scale_truoc)
        loss_so = float(loss.detach())
        if not math.isfinite(loss_so):
            raise RuntimeError(f"Loss không hữu hạn ở bước {buoc}: {loss_so}")
        losses.append(loss_so)
        so_coco += lot_coco["image"].shape[0]
        so_penn += 0 if lot_penn is None else lot_penn["image"].shape[0]
        if buoc % 50 == 0 or buoc == moc:
            lich_su.append({
                "buoc_dau": buoc - len(losses) + 1,
                "buoc_cuoi": buoc,
                "loss_trung_binh": sum(losses) / len(losses),
                "lr": lr,
            })
            losses.clear()
        if buoc % 100 == 0 or buoc == moc:
            giay_buoc = (time.perf_counter() - bat_dau) / buoc
            print(
                f"[{args.nhanh}] bước {buoc}/{moc} · loss={lich_su[-1]['loss_trung_binh']:.4f} "
                f"· {giay_buoc:.3f} giây/bước · còn {(moc - buoc) * giay_buoc / 60:.1f} phút",
                flush=True,
            )
    thoi_gian = time.perf_counter() - bat_dau
    return {
        "lich_su": lich_su,
        "so_buoc_da_chay": moc,
        "so_buoc_amp_bo_qua": so_bo_qua,
        "lr_cuoi": lr,
        "so_mau_coco_da_dung": so_coco,
        "so_mau_penn_da_dung": so_penn,
        "thoi_gian_train_s": thoi_gian,
        "giay_moi_buoc": thoi_gian / moc,
        "vram_max_mb": _vram_max_mb(device),
    }


def tinh_chinh(args) -> dict:
    bat_dau = time.perf_counter()
    # CuBLAS cần vùng nhớ cố định để phép nhân ma trận trên CUDA có tính tất định.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _dat_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Đã yêu cầu CUDA nhưng PyTorch không tìm thấy GPU CUDA.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, sha256 = nap_model(args.ckpt_goc)
    if model.loai_head != "simcc":
        raise ValueError("Checkpoint E1 dùng cho P13 phải có head SimCC.")
    # nap_model dựng đúng kiến trúc; đọc cfg gốc để giữ nguyên mọi khoá model.
    with args.ckpt_goc.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError("Checkpoint E1 thay đổi giữa lúc nạp trọng số và đọc cấu hình.")
        f.seek(0)
        cfg = torch.load(f, map_location="cpu", weights_only=True)["cfg"]
    p = args.p_xoay_90 if args.nhanh in ("N2", "N3") else 0.0
    aug_cfg = dict(AUGMENT_E1, p_xoay_90=p, lech_90=20.0)
    out_dir = args.out_dir or (
        data_root() / "models" / "pose" / "p13" / f"{args.nhanh}_b{args.so_buoc}_p{p:g}_s{args.seed}"
    )
    coco, penn, dl_cfg = _tao_du_lieu(model, args, aug_cfg)
    cfg["p13"] = {
        "nhanh": args.nhanh,
        "seed": args.seed,
        "so_buoc": args.so_buoc,
        "p_xoay_90": p,
        "p_xoay_90_yeu_cau": args.p_xoay_90,
        "ckpt_goc": str(args.ckpt_goc),
        "ckpt_goc_sha256": sha256,
        "out_dir": str(out_dir),
        "max_steps_thu": args.max_steps_thu,
        "device": str(device),
        "device_yeu_cau": args.device,
        "workers": args.workers,
        "threads": torch.get_num_threads(),
        "batch": BATCH,
        "lr_dinh": LR_DINH,
        "weight_decay": WEIGHT_DECAY,
        "ti_le_warmup": TI_LE_WARMUP,
        "so_buoc_warmup": _so_buoc_warmup(args.so_buoc),
        "clip_grad": CLIP_GRAD,
        "amp": device.type == "cuda",
        "padding": 1.25,
        "augment": aug_cfg,
        **dl_cfg,
    }
    print(
        f"[{args.nhanh}] device={device} · p_xoay_90={p:g} · batch "
        f"{dl_cfg['batch_coco']} COCO + {dl_cfg['batch_penn']} Penn · "
        f"threads={torch.get_num_threads()} · workers="
        f"{dl_cfg['workers_coco']} COCO + {dl_cfg['workers_penn']} Penn",
        flush=True,
    )
    try:
        log = _chay_cac_buoc(model.to(device), coco, penn, args, device)
    finally:
        coco.close()
        if dl_cfg["batch_penn"]:
            penn.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "last.pth"
    torch.save({"model": model.state_dict(), "cfg": cfg, "buoc": log["so_buoc_da_chay"]}, ckpt)
    log.update(
        thoi_gian_s=time.perf_counter() - bat_dau,
        ckpt_goc_sha256=sha256,
        ckpt=str(ckpt),
        p13=cfg["p13"],
    )
    _ghi_json_nguyen_tu(out_dir / "train_log.json", log)
    vram = log["vram_max_mb"]
    vram_in = f"{vram:.1f} MiB" if vram is not None else "— (CPU)"
    print(
        f"[{args.nhanh}] {log['giay_moi_buoc']:.3f} giây/bước · VRAM tối đa {vram_in} "
        f"· {log['so_mau_coco_da_dung']} COCO + {log['so_mau_penn_da_dung']} Penn\n{ckpt}",
        flush=True,
    )
    return log


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nhanh", choices=("N0", "N1", "N2", "N3"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--so-buoc", type=int, required=True)
    parser.add_argument("--p-xoay-90", type=float, default=0.5, help="Xác suất xoay quanh ±90° ở N2/N3")
    parser.add_argument("--ckpt-goc", type=Path, default=data_root() / "models/pose/e1_h2/best.pth")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-steps-thu", type=int, help="Giới hạn chạy thử, lịch LR vẫn theo --so-buoc")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=2, help="Tổng số worker của các loader")
    args = parser.parse_args(argv)
    if args.so_buoc < 1 or (args.max_steps_thu is not None and args.max_steps_thu < 1):
        parser.error("Số bước phải là số nguyên dương.")
    if not 0 <= args.p_xoay_90 <= 1:
        parser.error("--p-xoay-90 phải nằm trong [0, 1].")
    if args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("--workers phải không âm, --seed phải nằm trong [0, 2^32).")
    try:
        tinh_chinh(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"Lỗi P13: {exc}\n")


if __name__ == "__main__":
    main()
