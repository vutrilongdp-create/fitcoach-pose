"""Vòng train model pose: AMP, AdamW + warmup tuyến tính + cosine, checkpoint,
sẵn sàng DDP.

``train(cfg: dict)`` — cấu hình (tất cả khoá đều có mặc định hợp lý, chỉ
``ten`` và nguồn dữ liệu là bắt buộc):
- ``ten``: tên run → mọi output nằm dưới ``fitcoach.paths.runs_dir(ten)``.
- ``model``: ``{"name": "H1".."H6", "num_joints": 17, "input_size": [H, W],
  "pretrained": bool, "split_ratio": 2.0}`` — dựng qua ``fitcoach.pose.models``.
- ``du_lieu``: ``{"annotation_json": đường dẫn (tương đối → giải theo
  ``data_root()``), "items": list tuỳ chọn (dùng trực tiếp, ưu tiên hơn json),
  "val_json": đường dẫn tập val riêng (tuỳ chọn), "val_ratio": 0.1, "seed": 0}``.
- ``train``: ``batch, lr, weight_decay, epochs, warmup_epochs, clip_grad, amp,
  workers, seed, threads, max_steps, max_val_batches, gio_toi_da, out_dir, resume``.

Chia train/val theo NHÓM (AGENTS.md luật 1): dùng ``group`` nếu có, D07 nhóm
theo ảnh COCO gốc, các item cũ dùng tên file ảnh. Kiểm tra train ∩ val = ∅.

Loss theo loại head (weight (B, 17) từ dataset):
- SimCC: soft cross-entropy có weight (tương đương KL vì target chuẩn hoá);
- heatmap: MSE có weight;
- hồi quy: L1 có weight + 0.5 × MSE heatmap phụ trợ (đích phụ trợ dựng từ
  toạ độ chuẩn hoá + weight qua ``HeatmapCodec`` — item không trả kèm heatmap).

DDP: khi chạy bằng ``torchrun`` (env ``LOCAL_RANK``/``WORLD_SIZE``) tự khởi tạo
process group; CHỈ rank 0 ghi file/checkpoint/log.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, get_worker_info

from fitcoach.paths import data_root, runs_dir
from fitcoach.pose.codecs import HeatmapCodec
from fitcoach.pose.dataset import PoseDataset, items_from_coco_crops
from fitcoach.pose.models import PoseModel
from fitcoach.pose.transforms import affine_points

__all__ = ["train", "loss_theo_head", "loss_theo_head_tung_mau", "danh_gia_pck"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _dat_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _doc_hang() -> tuple[int, int, int]:
    """(rank, local_rank, world_size) từ env torchrun; chạy đơn → (0, 0, 1)."""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    so_hang = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, so_hang


def _trung_binh_co_weight(per_khop: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Trung bình có weight: per_khop (B, J), weight (B, J); tổng weight = 0 → 0."""
    tong = weight.sum()
    if float(tong.detach()) <= 0:
        return per_khop.sum() * 0.0
    return (per_khop * weight).sum() / tong


def _doc_annotation_json(du_lieu: dict, khoa: str) -> list[dict]:
    duong = Path(du_lieu.get(khoa) or "")
    if not duong.is_absolute():
        duong = data_root() / duong
    if not duong.is_file():
        raise FileNotFoundError(f"Không tìm thấy du_lieu.{khoa}: {duong}")
    return items_from_coco_crops(duong)


def _khoa_nhom(item: dict):
    return item.get("group") or Path(item["image_path"]).stem


def _chia_train_val(items: list[dict], val_ratio: float, seed: int):
    """Chia theo NHÓM (item['group'] hoặc tên file ảnh); train ∩ val = ∅."""
    nhom = {}
    for i, item in enumerate(items):
        nhom.setdefault(_khoa_nhom(item), []).append(i)
    danh_sach_nhom = sorted(nhom.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(danh_sach_nhom)
    so_val = max(1, int(round(len(danh_sach_nhom) * val_ratio))) if len(danh_sach_nhom) > 1 else 0
    val_nhom = set(danh_sach_nhom[:so_val])
    chi_train = [i for k, v in nhom.items() if k not in val_nhom for i in v]
    chi_val = [i for k, v in nhom.items() if k in val_nhom for i in v]
    assert set(chi_train).isdisjoint(set(chi_val))  # AGENTS.md luật 1
    return chi_train, chi_val


def _tach_items(du_lieu: dict) -> tuple[list[dict], list[dict]]:
    items = list(du_lieu.get("items") or _doc_annotation_json(du_lieu, "annotation_json"))
    if du_lieu.get("val_json"):
        items_val = _doc_annotation_json(du_lieu, "val_json")
        nhom_chung = {_khoa_nhom(item) for item in items} & {_khoa_nhom(item) for item in items_val}
        assert not nhom_chung, f"Train và val trùng nhóm ảnh gốc: {len(nhom_chung)} nhóm"
        return items, items_val
    chi_train, chi_val = _chia_train_val(
        items, float(du_lieu.get("val_ratio", 0.1)), int(du_lieu.get("seed", 0))
    )
    return [items[i] for i in chi_train], [items[i] for i in chi_val]


def _khoi_tao_worker(_worker_id: int, *, rank: int) -> None:
    info = get_worker_info()
    # Mỗi worker nhận một bản sao Dataset. Seed do torch đổi theo worker và
    # epoch, còn phần bù rank tách các luồng ngẫu nhiên giữa tiến trình DDP.
    info.dataset.rng = np.random.default_rng(info.seed + 1000003 * rank)


def _tao_loader_train(ds_train, batch: int, workers: int, phan_pho: bool, rank: int, seed: int):
    sampler = DistributedSampler(ds_train) if phan_pho else None
    return DataLoader(
        ds_train,
        batch_size=batch,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=workers,
        worker_init_fn=partial(_khoi_tao_worker, rank=rank),
        generator=torch.Generator().manual_seed(seed),
    )


def _bat_dau_epoch(loader: DataLoader, epoch: int, seed: int, rank: int):
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)
    # DataLoader lấy seed worker và thứ tự xáo từ generator này. Gắn với số
    # epoch để resume không lặp lại epoch đầu sau khi tạo lại DataLoader.
    seed_epoch = seed + 7919 * epoch
    loader.generator.manual_seed(seed_epoch)
    if loader.num_workers == 0:
        # Không có worker_init_fn khi đọc ở tiến trình chính.
        loader.dataset.rng = np.random.default_rng(seed_epoch + rank)
    return iter(loader)


def _ghi_json_nguyen_tu(duong: Path, noi_dung) -> None:
    duong_tam = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=duong.parent, suffix=".tmp", delete=False,
        ) as f:
            duong_tam = Path(f.name)
            json.dump(noi_dung, f, ensure_ascii=False, indent=2)
            f.write("\n")
        # Đóng file trước khi thay thế để Windows cho phép đổi tên.
        duong_tam.replace(duong)
    finally:
        if duong_tam is not None:
            duong_tam.unlink(missing_ok=True)


def _vram_max_mb(device: torch.device) -> float | None:
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None


def _loss_khop_theo_head(out: dict, targets: dict):
    """Tính sai số (B, J) trước khi gộp theo độ hiện, kèm đích phụ nếu có."""
    if "x_logits" in out:  # SimCC — soft-CE có weight (tương đương KL)
        logp_x = F.log_softmax(out["x_logits"], dim=-1)
        logp_y = F.log_softmax(out["y_logits"], dim=-1)
        per = -0.5 * (
            (targets["x_target"] * logp_x).sum(-1)
            + (targets["y_target"] * logp_y).sum(-1)
        )
        return per, None
    if "heatmap" in out:  # heatmap — MSE có weight
        per = ((out["heatmap"] - targets["heatmap"]) ** 2).mean(dim=(-2, -1))
        return per, None
    if "reg" in out:  # hồi quy — L1 có weight + 0.5 × MSE heatmap phụ trợ
        per_l1 = (out["reg"] - targets["target"]).abs().mean(dim=-1)
        if "aux_heatmap" in out and "aux_target" in targets:
            per_aux = ((out["aux_heatmap"] - targets["aux_target"]) ** 2).mean(
                dim=(-2, -1)
            )
            return per_l1, per_aux
        return per_l1, None
    raise ValueError(f"Không nhận diện được loại head từ khoá: {sorted(out)}")


def loss_theo_head(out: dict, targets: dict, weight: torch.Tensor) -> torch.Tensor:
    """Loss tổng theo loại head (xác định qua khoá của ``out``)."""
    per, aux = _loss_khop_theo_head(out, targets)
    loss = _trung_binh_co_weight(per, weight)
    if aux is not None:
        loss = loss + 0.5 * _trung_binh_co_weight(aux, weight)
    return loss


def loss_theo_head_tung_mau(out: dict, targets: dict, weight: torch.Tensor) -> torch.Tensor:
    """Gộp các khớp trong từng mẫu để có thể so hai cách gán nhãn trái/phải."""
    per, aux = _loss_khop_theo_head(out, targets)
    tong = weight.sum(dim=-1)
    # Mẫu không có khớp hợp lệ cho loss 0, vẫn giữ đồ thị đạo hàm.
    mau_so = torch.where(tong > 0, tong, 1.0)
    loss = (per * weight).sum(dim=-1) / mau_so
    if aux is not None:
        loss = loss + 0.5 * (aux * weight).sum(dim=-1) / mau_so
    return loss


def _dich_aux_heatmap(targets: dict, weight: torch.Tensor, codec_aux: HeatmapCodec):
    """Đích heatmap phụ trợ từ toạ độ chuẩn hoá + weight (encode qua numpy)."""
    norm = targets["target"].detach().cpu().numpy()  # (B, J, 2)
    wt = weight.detach().cpu().numpy()  # (B, J)
    B = norm.shape[0]
    H, W = codec_aux.input_size
    danh_sach = []
    for b in range(B):
        kps = np.concatenate(
            [norm[b, :, :2] * np.array([W - 1.0, H - 1.0]), wt[b][:, None]], axis=1
        )
        hm, _ = codec_aux.encode(kps)
        danh_sach.append(hm)
    return torch.from_numpy(np.stack(danh_sach)).to(targets["target"].device)


def danh_gia_pck(ref_model, val_ds: PoseDataset, chi_val, device) -> float:
    """PCK@0.2 đơn giản: chuẩn hoá max cạnh bbox của item (ảnh gốc).

    Toạ độ dự đoán (hệ ảnh input) đưa về ảnh gốc qua ``meta["affine_inv"]``
    rồi so với GT; chỉ tính khớp có nhãn (GT vis > 0 — KINH_NGHIEM.md §D).
    """
    ref_model.eval()
    dung = 0
    tong = 0
    with torch.inference_mode():
        for i in chi_val:
            sample = val_ds[i]
            out = ref_model(sample["image"].unsqueeze(0).to(device))
            kps_pred = ref_model.decode(out)  # (1, J, 3) — hệ ảnh input
            diem_goc = affine_points(
                np.asarray(kps_pred)[0, :, :2], sample["meta"]["affine_inv"]
            )
            item = val_ds.items[i]
            gt = np.asarray(item["keypoints"], dtype=np.float64)
            bbox = np.asarray(item["bbox"], dtype=np.float64)
            nguong = 0.2 * max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            co_nhan = gt[:, 2] > 0
            sai = np.linalg.norm(diem_goc - gt[:, :2], axis=1)
            dung += int((sai[co_nhan] <= nguong).sum())
            tong += int(co_nhan.sum())
    ref_model.train()
    return dung / max(1, tong)


# ---------------------------------------------------------------------------
# train chính
# ---------------------------------------------------------------------------


def train(cfg: dict) -> dict:
    """Huấn luyện model pose theo ``cfg``; trả về dict tổng kết."""
    bat_dau = time.perf_counter()
    cfg_train = dict(cfg.get("train", {}))
    cfg_model = dict(cfg.get("model", {}))
    cfg_dl = dict(cfg.get("du_lieu", {}))
    ten = str(cfg.get("ten") or "pose_run")
    seed = int(cfg_train.get("seed", 42))
    _dat_seed(seed)
    so_luong_cpu = int(cfg_train.get("threads") or os.cpu_count() or 1)
    torch.set_num_threads(so_luong_cpu)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # torch cũ không có warn_only
        pass

    rank, local_rank, so_hang = _doc_hang()
    phan_pho = so_hang > 1
    # Mặc định CPU để test nhỏ không cần GPU; E1 chọn CUDA trong cấu hình.
    device = torch.device(str(cfg_model.get("device", "cpu")))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    if phan_pho and device.type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if phan_pho:
        if not torch.distributed.is_initialized():
            backend = "nccl" if device.type == "cuda" else "gloo"
            torch.distributed.init_process_group(backend=backend)
    la_rank0 = rank == 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ---- dữ liệu ----
    items_train, items_val = _tach_items(cfg_dl)
    input_size = tuple(int(v) for v in cfg_model.get("input_size", (256, 192)))

    # ---- model / optimizer ----
    model = PoseModel(
        cfg_model.get("name", "H2"),
        num_joints=int(cfg_model.get("num_joints", 17)),
        input_size=input_size,
        pretrained=bool(cfg_model.get("pretrained", True)),
        split_ratio=float(cfg_model.get("split_ratio", 2.0)),
    )
    loai_head = model.loai_head
    ds_train = PoseDataset(items_train, model.codec, input_size=input_size, train=True)
    ds_val = PoseDataset(items_val, model.codec, input_size=input_size, train=False)
    model.to(device)
    if phan_pho:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )
    ref_model = model.module if phan_pho else model

    lr = float(cfg_train.get("lr", 1e-3))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(cfg_train.get("weight_decay", 0.01)),
    )

    batch = int(cfg_train.get("batch", 32))
    workers = int(cfg_train.get("workers", 0))
    loader = _tao_loader_train(ds_train, batch, workers, phan_pho, rank, seed)
    so_buoc_epoch = len(loader)
    epochs = int(cfg_train.get("epochs", 210))
    max_steps = int(cfg_train.get("max_steps") or 0)
    tong_buoc = epochs * so_buoc_epoch
    moc_buoc = min(max_steps, tong_buoc) if max_steps else tong_buoc
    warmup_buoc = int(float(cfg_train.get("warmup_epochs", 5)) * so_buoc_epoch)
    gio_toi_da = cfg_train.get("gio_toi_da")
    if gio_toi_da is not None:
        gio_toi_da = float(gio_toi_da)
        if not math.isfinite(gio_toi_da) or gio_toi_da <= 0:
            raise ValueError("train.gio_toi_da phải là số giờ dương, hữu hạn")
    so_mau_val_do = len(ds_val)
    max_val_batches = cfg_train.get("max_val_batches")
    if max_val_batches is not None:
        max_val_batches = int(max_val_batches)
        if max_val_batches < 1:
            raise ValueError("train.max_val_batches phải là số nguyên dương")
        so_mau_val_do = min(so_mau_val_do, max_val_batches * batch)

    def _lr_lambda(buoc: int) -> float:
        if warmup_buoc > 0 and buoc < warmup_buoc:
            return buoc / max(1, warmup_buoc)
        tien_do = (buoc - warmup_buoc) / max(1, tong_buoc - warmup_buoc)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, tien_do)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg_train.get("amp", True)) and device.type == "cuda")

    clip_grad = float(cfg_train.get("clip_grad", 1.0))
    codec_aux = HeatmapCodec(input_size, (input_size[0] // 8, input_size[1] // 8), 2.0)

    thu_muc = Path(cfg_train["out_dir"]) if cfg_train.get("out_dir") else runs_dir(ten)
    thu_muc.mkdir(parents=True, exist_ok=True)  # torch.save cần thư mục tồn tại
    duong_last = thu_muc / "last.pth"
    duong_best = thu_muc / "best.pth"
    duong_metrics = thu_muc / "metrics.jsonl"
    duong_lich_su = thu_muc / "history.json"

    buoc = 0
    epoch_bat_dau = 0
    epoch_tot_nhat = None
    pck_tot_nhat = -1.0
    loss_cuoi = float("nan")
    lich_su = []
    if cfg_train.get("resume") and duong_last.exists():
        if la_rank0:
            print(f"[resume] tải {duong_last}", flush=True)
        ck = torch.load(duong_last, map_location="cpu", weights_only=False)
        ref_model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        epoch_bat_dau = int(ck["epoch"]) + 1
        buoc = int(ck["buoc"])
        pck_tot_nhat = float(ck.get("pck_tot_nhat", -1.0))
        epoch_tot_nhat = ck.get("epoch_tot_nhat")
        if "epoch_tot_nhat" not in ck and duong_best.is_file():
            # Checkpoint P05 lưu last trước khi cập nhật best, nên đọc best để khôi phục đúng mốc.
            ck_best = torch.load(duong_best, map_location="cpu", weights_only=False)
            pck_tot_nhat = float(ck_best.get("pck_tot_nhat", pck_tot_nhat))
            if pck_tot_nhat >= 0:
                epoch_tot_nhat = int(ck_best["epoch"])
        lich_su = ck.get("history", [])
        loss_cuoi = float(ck.get("loss_cuoi", loss_cuoi))

    if la_rank0:
        print(
            f"[{ten}] device={device} · head={loai_head} · train={len(ds_train)} "
            f"val={len(ds_val)} (đo {so_mau_val_do}) · batch={batch} · epochs={epochs} · "
            f"moc_buoc={moc_buoc} · threads={so_luong_cpu} · workers={workers} · "
            f"phan_pho={phan_pho} (rank {rank}/{so_hang})",
            flush=True,
        )

    buoc_bat_dau = buoc
    thoi_gian_train = 0.0
    thoi_gian_val = 0.0
    thoi_gian_buoc_dau = 0.0
    thoi_gian_cac_buoc_sau = 0.0
    ly_do_dung = "epochs"
    ghi_chu_lr = None
    epoch = epoch_bat_dau - 1  # nếu vòng lặp không chạy (resume đã xong) vẫn có giá trị
    cac_epoch = range(epoch_bat_dau, epochs)
    if max_steps and buoc >= max_steps:
        ly_do_dung = "max_steps"
        cac_epoch = range(0)
    for epoch in cac_epoch:
        bat_dau_epoch = time.perf_counter()
        loss_tong = 0.0
        buoc_dau_epoch = buoc
        xong_buoc_dau = bat_dau_epoch
        ref_model.train()
        for lot in _bat_dau_epoch(loader, epoch, seed, rank):
            anh = lot["image"].to(device, non_blocking=True)
            targets = {
                k: v.to(device, non_blocking=True)
                for k, v in lot.items()
                if k not in ("image", "weight", "meta")
            }
            weight = lot["weight"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            dung_amp = bool(cfg_train.get("amp", True)) and device.type == "cuda"
            with torch.amp.autocast("cuda", enabled=dung_amp):
                out = model(anh)
                if loai_head == "regression" and "aux_heatmap" in out:
                    targets = dict(targets)
                    targets["aux_target"] = _dich_aux_heatmap(
                        targets, weight, codec_aux
                    )
                loss = loss_theo_head(out, targets, weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            buoc += 1
            loss_cuoi = float(loss.detach())
            loss_tong += loss_cuoi
            # Loss ra số Python sau khi công việc CUDA đã đồng bộ. Mốc này
            # tách chi phí khởi động worker ở bước đầu và đóng worker cuối epoch.
            xong_buoc = time.perf_counter()
            if buoc == buoc_dau_epoch + 1:
                xong_buoc_dau = xong_buoc
            if la_rank0 and (buoc % 20 == 0 or buoc == 1):
                print(
                    f"[{ten}] epoch {epoch} · bước {buoc}/{moc_buoc} · "
                    f"loss={loss_cuoi:.4f} · lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
            if max_steps and buoc >= max_steps:
                break
        thoi_gian_train += time.perf_counter() - bat_dau_epoch
        thoi_gian_buoc_dau += xong_buoc_dau - bat_dau_epoch
        thoi_gian_cac_buoc_sau += xong_buoc - xong_buoc_dau
        loss_train = loss_tong / (buoc - buoc_dau_epoch)

        # Rank 0 đánh giá val và lưu checkpoint. Smoke có thể chỉ đo một phần val.
        if la_rank0:
            bat_dau_val = time.perf_counter()
            pck = danh_gia_pck(ref_model, ds_val, range(so_mau_val_do), device) if so_mau_val_do else -1.0
            thoi_gian_val += time.perf_counter() - bat_dau_val
            la_best = pck > pck_tot_nhat
            if la_best:
                pck_tot_nhat = pck
                epoch_tot_nhat = epoch
            lich_su.append({
                "epoch": epoch,
                "buoc": buoc,
                "loss_train": loss_train,
                "pck_val": pck,
                "lr": scheduler.get_last_lr()[0],
                "thoi_gian_s": time.perf_counter() - bat_dau_epoch,
                "vram_max_mb": _vram_max_mb(device),
            })
            trang_thai = {
                "model": ref_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "buoc": buoc,
                "pck_tot_nhat": pck_tot_nhat,
                "epoch_tot_nhat": epoch_tot_nhat,
                "loss_cuoi": loss_cuoi,
                "history": lich_su,
                "cfg": cfg,
            }
            if la_best:
                torch.save(trang_thai, duong_best)
            torch.save(trang_thai, duong_last)
            _ghi_json_nguyen_tu(duong_lich_su, lich_su)
            with open(duong_metrics, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "buoc": buoc,
                            "loss": loss_cuoi,
                            "pck_val": pck,
                            "pck_tot_nhat": pck_tot_nhat,
                            "lr": scheduler.get_last_lr()[0],
                            "threads": so_luong_cpu,
                            "seed": seed,
                            "thoi_gian_s": round(time.perf_counter() - bat_dau, 2),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(
                f"[{ten}] epoch {epoch} xong · loss trung bình={loss_train:.4f} · "
                f"PCK@0.2 val={pck:.4f} · best={pck_tot_nhat:.4f}",
                flush=True,
            )
        if max_steps and buoc >= max_steps:
            ly_do_dung = "max_steps"
            break
        # Lưới an toàn: epochs nên đặt vừa ngân sách giờ (để cosine hạ LR về 0); giới hạn giờ chỉ
        # chặn máy chậm bất thường. Chỉ dừng sau khi đã đo val và lưu xong epoch đang chạy.
        if gio_toi_da is not None and epoch + 1 < epochs:
            het_gio = time.perf_counter() - bat_dau >= gio_toi_da * 3600
            if phan_pho:
                # Rank khác phải nhận cùng quyết định để khỏi treo ở bước DDP sau.
                co_dung = torch.tensor(het_gio, device=device, dtype=torch.int32)
                torch.distributed.broadcast(co_dung, src=0)
                het_gio = bool(co_dung.item())
            if het_gio:
                ly_do_dung = "gio_toi_da"
                ghi_chu_lr = "Lịch cosine tính theo epochs. Dừng theo giờ nên LR chưa về 0."
                break

    if la_rank0 and not duong_best.exists():
        # chưa hoàn thành epoch nào có val → lưu best = last để luôn có best.pth
        trang_thai = {
            "model": ref_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "buoc": buoc,
            "pck_tot_nhat": pck_tot_nhat,
            "epoch_tot_nhat": epoch_tot_nhat,
            "loss_cuoi": loss_cuoi,
            "history": lich_su,
            "cfg": cfg,
        }
        torch.save(trang_thai, duong_best)
    ket_qua = {
        "ten": ten,
        "loss_cuoi": loss_cuoi,
        "pck_tot_nhat": pck_tot_nhat,
        "epoch_tot_nhat": epoch_tot_nhat,
        "buoc": buoc,
        "buoc_moi": buoc - buoc_bat_dau,
        "epoch": epoch,
        "so_epoch": epoch + 1,
        "ly_do_dung": ly_do_dung,
        "lr_cuoi": scheduler.get_last_lr()[0],
        "ghi_chu_lr": ghi_chu_lr,
        "thoi_gian_s": time.perf_counter() - bat_dau,
        "thoi_gian_train_s": thoi_gian_train,
        "thoi_gian_val_s": thoi_gian_val,
        "thoi_gian_buoc_dau_s": thoi_gian_buoc_dau,
        "thoi_gian_cac_buoc_sau_s": thoi_gian_cac_buoc_sau,
        "vram_max_mb": _vram_max_mb(device),
        "device": str(device),
        "seed": seed,
        "threads": so_luong_cpu,
        "so_mau_train": len(ds_train),
        "so_mau_val": len(ds_val),
        "so_mau_val_da_do": so_mau_val_do,
        "thu_muc_run": str(thu_muc),
    }
    if la_rank0:
        _ghi_json_nguyen_tu(thu_muc / "result.json", ket_qua)
    return ket_qua
