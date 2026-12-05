r"""Train detector người và lưu checkpoint sau mỗi epoch.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\train_detector.py --epochs 5

    Sau khi đặt FITCOACH_DATA trỏ đến thư mục dữ liệu, chạy lần lượt:
    run2a (xoay 90° với xác suất 0,25: đủ để thấy người nằm, vẫn giữ 75% ảnh đứng thẳng như app hay gặp)
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\train_detector.py --p-xoay 0.25 --out "$env:FITCOACH_DATA/models/detector/run2a"
    run2b (thêm neck v2)
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\train_detector.py --p-xoay 0.25 --neck v2 --out "$env:FITCOACH_DATA/models/detector/run2b"
    run2c (thêm ảnh Penn đã chuẩn bị bằng tao_penn_det.py)
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\train_detector.py --p-xoay 0.25 --neck v2 --extra-root "$env:FITCOACH_DATA/cache/penn_det" --out "$env:FITCOACH_DATA/models/detector/run2c"
"""

import argparse
import csv
import math
import os
import random
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import cache_dir, data_root
from fitcoach.pose.detector import (
    EVAL_SCORE_THRESHOLD, PersonDetector, PersonDetectorNet, ap50, detector_loss, load_checkpoint, save_checkpoint,
)
from fitcoach.pose.detector_data import DetectorDataset, items_for_split, predict_items

LOSS_KEYS = ("loss", "heatmap", "size", "offset")


def _lr_at_step(step, n_batches, epochs, base_lr):
    # LR tăng dần ở đầu để ba nhánh mới không làm đổi backbone quá mạnh.
    warmup = min(3, max(1, epochs // 10)) * n_batches
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, epochs * n_batches - warmup - 1)
    return base_lr * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)


def _train_epoch(model, loader, optimizer, scaler, device, epoch, args, deadline):
    model.train()
    totals = torch.zeros(len(LOSS_KEYS), device=device)
    n_images = 0
    n_batches = len(loader)
    bat_dau = perf_counter()
    for batch_index, (images, targets) in enumerate(loader):
        if deadline is not None and perf_counter() >= deadline:
            return None
        step = (epoch - 1) * n_batches + batch_index
        optimizer.param_groups[0]["lr"] = _lr_at_step(step, n_batches, args.epochs, args.lr)
        images = images.to(device, non_blocking=True)
        targets = {key: value.to(device, non_blocking=True) for key, value in targets.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss, parts = detector_loss(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        values = [loss.detach(), *(parts[key].detach() for key in LOSS_KEYS[1:])]
        totals += torch.stack(values) * len(images)
        n_images += len(images)
        # In tiến độ mỗi 100 batch để biết tốc độ và thời gian còn lại, khỏi chờ hết epoch mới thấy chữ.
        if (batch_index + 1) % 100 == 0:
            da_chay = perf_counter() - bat_dau
            con_lai = (n_batches - batch_index - 1) * da_chay / (batch_index + 1) / 60
            print(f"  batch {batch_index + 1}/{n_batches} | loss {loss.item():.3f} | "
                  f"{n_images / da_chay:.0f} ảnh/giây | còn ~{con_lai:.1f} phút", flush=True)
    return dict(zip(LOSS_KEYS, (totals / n_images).tolist(), strict=True))


def _ghi_log(path, row):
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def _image_id(item):
    stem = Path(item["file"]).stem
    # COCO gốc có số 0 ở đầu tên file, còn tập con đặt tên bằng id.
    return int(stem) if stem.isdecimal() else stem


def _setup_worker(_worker_id):
    # Windows tạo lại tiến trình worker; giới hạn luồng OpenCV ngay trong worker.
    cv2.setNumThreads(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train detector người kiểu CenterNet.")
    parser.add_argument("--data-root", type=Path, default=cache_dir("coco_det"))
    parser.add_argument("--ann-train", type=Path, help="JSON train, tuyệt đối hoặc tương đối với data-root.")
    parser.add_argument("--ann-val", type=Path, help="JSON val, tuyệt đối hoặc tương đối với data-root.")
    parser.add_argument("--out", type=Path, default=data_root() / "models" / "detector" / "run1")
    parser.add_argument("--epochs", type=int, default=30, help="Epoch cuối, kể cả khi resume.")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--p-xoay", type=float, default=0.0, help="Xác suất xoay ảnh train 90°.")
    parser.add_argument("--neck", choices=("v1", "v2"), default="v1")
    parser.add_argument("--extra-root", type=Path, help="Thư mục ảnh train bổ sung theo định dạng COCO.")
    parser.add_argument("--extra-lap", type=int, default=2, help="Số lượt ảnh bổ sung trong mỗi epoch.")
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ last.pth trong --out.")
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch, args.cpu_threads) < 1 or args.workers < 0:
        parser.error("Epoch, batch và số luồng CPU phải dương. Số worker có thể bằng 0.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr phải là số hữu hạn dương.")
    if not 0 <= args.p_xoay <= 1:
        parser.error("--p-xoay phải nằm trong [0, 1].")
    if args.extra_lap < 1:
        parser.error("--extra-lap phải ít nhất là 1.")
    if args.max_minutes is not None and (not math.isfinite(args.max_minutes) or args.max_minutes <= 0):
        parser.error("--max-minutes phải là số hữu hạn dương.")

    last, best, log = (args.out / name for name in ("last.pth", "best.pth", "log.csv"))
    if args.resume and not last.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint để resume: {last}")
    if not args.resume and any(path.exists() for path in (last, best, log)):
        raise FileExistsError(f"{args.out} đã có kết quả. Dùng --resume hoặc chọn --out khác.")
    deadline = None if args.max_minutes is None else perf_counter() + 60 * args.max_minutes
    coco_items = items_for_split(args.data_root, "train", args.ann_train)
    val_items = items_for_split(args.data_root, "val", args.ann_val)
    if not coco_items or not val_items:
        raise ValueError("Cần ít nhất một ảnh cho mỗi tập train và val.")
    assert {_image_id(i) for i in coco_items}.isdisjoint(map(_image_id, val_items)), "Trùng ảnh train/val."
    extra_items = items_for_split(args.extra_root, "train") if args.extra_root is not None else []
    # Penn khoảng 5,6 nghìn khung, COCO khoảng 118 nghìn ảnh. Lặp 2 lần thì Penn chiếm khoảng 9% mỗi epoch.
    train_items = coco_items + extra_items * args.extra_lap
    gts = [item["boxes"] for item in val_items]

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    amp = device.type == "cuda"
    generator = torch.Generator()
    loader = DataLoader(DetectorDataset(train_items, p_xoay=args.p_xoay), batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, pin_memory=amp, generator=generator,
                        worker_init_fn=_setup_worker)
    model = PersonDetectorNet(pretrained=not (args.no_pretrained or args.resume), neck=args.neck).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    train_cfg = {"seed": args.seed, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                 "workers": args.workers, "cpu_threads": args.cpu_threads, "device": str(device),
                 "amp": amp, "n_train": len(train_items), "n_val": len(val_items),
                 "p_xoay": args.p_xoay, "neck": args.neck, "extra_lap": args.extra_lap,
                 "extra_root": str(args.extra_root) if args.extra_root is not None else None,
                 "n_extra": len(extra_items)}
    first_epoch, best_ap = 1, -1.0
    if args.resume:
        checkpoint = load_checkpoint(last, model, optimizer)
        first_epoch = checkpoint["epoch"] + 1
        best_ap = checkpoint["best_metric"]
        if amp and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        print(f"Resume từ epoch {first_epoch - 1}, bắt đầu epoch {first_epoch}.", flush=True)
    elif deadline is not None:
        # Nếu hết giờ trước khi xong epoch 1, vẫn có mốc an toàn để chạy lại epoch 1.
        save_checkpoint(last, model, optimizer, 0, best_ap, scaler=scaler, train_cfg=train_cfg)
    runtime = PersonDetector(model, device)
    runtime.score_thr = EVAL_SCORE_THRESHOLD  # đo AP với ngưỡng thấp
    print(f"Train {len(train_items)} ảnh, val {len(val_items)} ảnh, {device}, "
          f"{args.cpu_threads} luồng CPU, seed {args.seed}.", flush=True)

    for epoch in range(first_epoch, args.epochs + 1):
        start = perf_counter()
        if deadline is not None and start >= deadline:
            print("Đã đến giới hạn thời gian. Tiếp tục với --resume.", flush=True)
            break
        # Seed theo epoch giữ thứ tự ảnh và tăng cường lặp được khi resume.
        generator.manual_seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        losses = _train_epoch(model, loader, optimizer, scaler, device, epoch, args, deadline)
        validation = predict_items(runtime, val_items, deadline=deadline) if losses is not None else None
        if validation is None:
            print(f"Dừng ở epoch {epoch} chưa hoàn tất. Dùng --resume để chạy lại epoch này.", flush=True)
            break
        predictions, _ = validation
        ap = ap50(predictions, gts)
        improved = ap > best_ap
        best_ap = max(ap, best_ap)
        if improved:
            save_checkpoint(best, model, optimizer, epoch, best_ap, scaler=scaler, train_cfg=train_cfg)
        save_checkpoint(last, model, optimizer, epoch, best_ap, scaler=scaler, train_cfg=train_cfg)
        elapsed = perf_counter() - start
        _ghi_log(log, {"epoch": epoch, **losses, "ap50": ap, "seconds": elapsed})
        print(f"Epoch {epoch}/{args.epochs} | loss {losses['loss']:.4f} | AP50 {ap:.4f} "
              f"| {elapsed:.1f} giây", flush=True)
    if first_epoch > args.epochs:
        print(f"Checkpoint đã đạt epoch {first_epoch - 1}. Tăng --epochs để train tiếp.", flush=True)


if __name__ == "__main__":
    main()
