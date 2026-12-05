"""Kiểm tra vòng train pose (P05): dataset giả 8 ảnh, vài bước trên CPU.

Nghiệm thu: loss hữu hạn, best.pth/last.pth được ghi dưới runs_dir, load lại
được, resume chạy tiếp được. FITCOACH_DATA trỏ sang thư mục tạm để không đụng
dữ liệu thật (mọi output dưới runs_dir — không hard-code đường dẫn).
"""

import json

import cv2
import numpy as np
import pytest
import torch

from fitcoach.paths import runs_dir
from fitcoach.pose.train import _chia_train_val, loss_theo_head, train


def _tao_dataset_gia(tmp_path, so_item: int = 8) -> str:
    thu_muc = tmp_path / "crops"
    thu_muc.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    items = []
    for i in range(so_item):
        anh = np.full((96, 128, 3), 40 + i * 8, dtype=np.uint8)
        tap_tin = thu_muc / f"c_{i}.png"
        cv2.imencode(".png", anh)[1].tofile(str(tap_tin))
        kps = np.zeros((17, 3))
        kps[:, 0] = rng.uniform(15, 113, 17)
        kps[:, 1] = rng.uniform(15, 81, 17)
        kps[:, 2] = 1.0
        items.append(
            {
                "file": f"c_{i}.png",
                "keypoints": kps.reshape(-1).tolist(),
                "bbox": [10, 10, 118, 86],
            }
        )
    duong = thu_muc / "annotations.json"
    duong.write_text(json.dumps(items), encoding="utf-8")
    return str(duong)


def _cfg(duong_json: str) -> dict:
    return {
        "ten": "p05_test",
        "model": {"name": "H2", "input_size": [96, 128], "pretrained": False},
        "du_lieu": {"annotation_json": duong_json, "val_ratio": 0.25, "seed": 0},
        "train": {
            "batch": 4,
            "lr": 1e-3,
            "weight_decay": 0.01,
            "epochs": 3,
            "warmup_epochs": 0,
            "clip_grad": 1.0,
            "amp": False,
            "workers": 0,
            "seed": 42,
            "resume": False,
            "max_steps": 2,
        },
    }


def test_train_3_buoc_cpu_checkpoint_va_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path / "data"))
    duong_json = _tao_dataset_gia(tmp_path)
    cfg = _cfg(duong_json)

    # --- lần chạy 1: 2 bước (1 epoch đầy đủ, batch 4 × 6 item train) ---
    ket_qua = train(cfg)
    assert np.isfinite(ket_qua["loss_cuoi"])
    thu_muc_run = runs_dir("p05_test")
    duong_last = thu_muc_run / "last.pth"
    duong_best = thu_muc_run / "best.pth"
    duong_metrics = thu_muc_run / "metrics.jsonl"
    assert duong_last.exists() and duong_best.exists() and duong_metrics.exists()
    assert ket_qua["buoc"] == 2
    ck = torch.load(duong_last, map_location="cpu", weights_only=False)
    assert "model" in ck and "optimizer" in ck and "cfg" in ck
    assert ck["buoc"] == 2
    # model state load lại được vào một model mới cùng cấu hình
    from fitcoach.pose.models import PoseModel

    model_moi = PoseModel("H2", input_size=(96, 128), pretrained=False)
    model_moi.load_state_dict(ck["model"])

    # --- lần chạy 2: resume từ last.pth, chạy thêm tới 4 bước ---
    cfg2 = _cfg(duong_json)
    cfg2["train"]["resume"] = True
    cfg2["train"]["max_steps"] = 4
    ket_qua2 = train(cfg2)
    assert np.isfinite(ket_qua2["loss_cuoi"])
    ck2 = torch.load(duong_last, map_location="cpu", weights_only=False)
    assert ck2["buoc"] == 4 and ck2["buoc"] > ck["buoc"]
    assert ck2["epoch"] > ck["epoch"]
    # metrics.jsonl có log mỗi epoch hoàn thành
    cac_dong = [json.loads(d) for d in duong_metrics.read_text(encoding="utf-8").strip().splitlines()]
    assert len(cac_dong) >= 2
    assert all(np.isfinite(d["loss"]) for d in cac_dong)
    lich_su = json.loads((thu_muc_run / "history.json").read_text(encoding="utf-8"))
    assert [dong["epoch"] for dong in lich_su] == [0, 1]
    assert [dong["buoc"] for dong in lich_su] == [2, 4]


@pytest.mark.parametrize("workers", [0, 2])
def test_rng_tang_cuong_khac_giua_mau_va_epoch(tmp_path, workers):
    from fitcoach.pose.codecs import SimCCCodec
    from fitcoach.pose.dataset import PoseDataset, items_from_coco_crops
    from fitcoach.pose.train import _bat_dau_epoch, _tao_loader_train

    item = items_from_coco_crops(_tao_dataset_gia(tmp_path, so_item=1))[0]
    kich_thuoc = (96, 128)
    dataset = PoseDataset([item] * 8, SimCCCodec(kich_thuoc), input_size=kich_thuoc)
    loader = _tao_loader_train(dataset, batch=2, workers=workers, phan_pho=False, rank=0, seed=42)

    def doc_affine(epoch):
        return torch.cat([lot["meta"]["affine_inv"] for lot in _bat_dau_epoch(loader, epoch, 42, 0)])

    epoch_dau = doc_affine(0)
    seed_loader_dau = loader.generator.initial_seed()
    epoch_sau = doc_affine(1)
    # Khi resume, generator được tạo lại với seed ban đầu. Mỗi epoch phải
    # gắn seed riêng ngay cả khi generator mới chưa từng đọc epoch trước.
    assert loader.generator.initial_seed() != seed_loader_dau
    assert torch.unique(epoch_dau.flatten(1), dim=0).shape[0] == 8
    assert torch.unique(epoch_sau.flatten(1), dim=0).shape[0] == 8
    assert not torch.isclose(epoch_dau, epoch_sau).all(dim=(1, 2)).any()


def test_val_json_va_dung_theo_gio_sau_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    goc_train = tmp_path / "train"
    goc_val = tmp_path / "val"
    goc_train.mkdir()
    goc_val.mkdir()
    duong_train = _tao_dataset_gia(goc_train, so_item=8)
    _tao_dataset_gia(goc_val, so_item=3)

    # Hai danh sách dùng tên ảnh khác nhau, như hai split COCO chính thức.
    duong_val = goc_val / "crops" / "annotations.json"
    items_val = json.loads(duong_val.read_text(encoding="utf-8"))
    for item in items_val:
        cu = duong_val.parent / item["file"]
        item["file"] = "val_" + cu.name
        cu.rename(duong_val.parent / item["file"])
    duong_val.write_text(json.dumps(items_val), encoding="utf-8")

    cfg = _cfg(duong_train)
    cfg["du_lieu"].update(val_json=str(duong_val.relative_to(tmp_path)), val_ratio=0.9)
    cfg["train"].update(max_steps=None, gio_toi_da=1e-9, threads=2)
    ket_qua = train(cfg)
    thu_muc = runs_dir(cfg["ten"])
    assert ket_qua["so_mau_train"] == 8
    assert ket_qua["so_mau_val"] == ket_qua["so_mau_val_da_do"] == 3
    assert ket_qua["ly_do_dung"] == "gio_toi_da"
    assert ket_qua["so_epoch"] == 1 and ket_qua["epoch_tot_nhat"] == 0
    assert ket_qua["buoc"] == 2
    assert ket_qua["ghi_chu_lr"] and ket_qua["lr_cuoi"] > 0
    assert (thu_muc / "last.pth").is_file() and (thu_muc / "best.pth").is_file()
    assert json.loads((thu_muc / "result.json").read_text(encoding="utf-8")) == ket_qua
    lich_su = json.loads((thu_muc / "history.json").read_text(encoding="utf-8"))
    assert len(lich_su) == 1
    assert set(lich_su[0]) == {
        "epoch", "buoc", "loss_train", "pck_val", "lr", "thoi_gian_s", "vram_max_mb",
    }
    assert np.isfinite(lich_su[0]["loss_train"])
    assert lich_su[0]["pck_val"] == ket_qua["pck_tot_nhat"]
    assert lich_su[0]["vram_max_mb"] is None


def test_val_json_chan_hai_crop_cung_anh_coco_goc(tmp_path, monkeypatch):
    from fitcoach.pose.train import _tach_items

    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    nhan = {"keypoints": [5, 5, 2] * 17, "file_name_goc": "000000012345.jpg"}
    for split, file in [("train", "train/1.jpg"), ("val", "val/2.jpg")]:
        (tmp_path / f"{split}.json").write_text(
            json.dumps([dict(nhan, file=file)]), encoding="utf-8"
        )
    with pytest.raises(AssertionError, match="trùng nhóm ảnh gốc"):
        _tach_items({"annotation_json": "train.json", "val_json": "val.json"})


def test_chia_train_val_theo_nhom_khong_chong():
    items = [{"image_path": f"a{i}.png", "keypoints": [], "bbox": [0, 0, 1, 1]} for i in range(10)]
    chi_train, chi_val = _chia_train_val(items, 0.2, 0)
    assert set(chi_train).isdisjoint(set(chi_val))
    assert len(chi_train) + len(chi_val) == 10
    # có khoá group → chia theo nhóm (2 item cùng nhóm không rơi hai tập)
    items2 = [
        {"image_path": f"a{i}.png", "group": f"n{i // 2}", "keypoints": [], "bbox": [0, 0, 1, 1]}
        for i in range(8)
    ]
    chi_train2, chi_val2 = _chia_train_val(items2, 0.25, 0)
    nhom_train = {items2[i]["group"] for i in chi_train2}
    nhom_val = {items2[i]["group"] for i in chi_val2}
    assert nhom_train.isdisjoint(nhom_val)
    assert len(nhom_train) + len(nhom_val) == 4


def test_loss_theo_head_huu_han_va_weight_0():
    # SimCC: soft-CE có weight
    out_s = {
        "x_logits": torch.randn(2, 17, 384, requires_grad=True),
        "y_logits": torch.randn(2, 17, 512, requires_grad=True),
    }
    targets_s = {
        "x_target": torch.softmax(torch.randn(2, 17, 384), dim=-1),
        "y_target": torch.softmax(torch.randn(2, 17, 512), dim=-1),
    }
    weight = torch.ones(2, 17)
    loss_s = loss_theo_head(out_s, targets_s, weight)
    assert torch.isfinite(loss_s)
    loss_s.backward()  # gradient chảy được
    # heatmap: MSE có weight
    out_h = {"heatmap": torch.randn(2, 17, 8, 6)}
    targets_h = {"heatmap": torch.rand(2, 17, 8, 6)}
    loss_h = loss_theo_head(out_h, targets_h, weight)
    assert torch.isfinite(loss_h)
    # hồi quy: L1 + 0.5 × MSE aux
    out_r = {"reg": torch.rand(2, 17, 2), "aux_heatmap": torch.randn(2, 17, 8, 6)}
    targets_r = {"target": torch.rand(2, 17, 2), "aux_target": torch.rand(2, 17, 8, 6)}
    loss_r = loss_theo_head(out_r, targets_r, weight)
    assert torch.isfinite(loss_r)
    # weight toàn 0 → loss 0 (không NaN)
    loss_0 = loss_theo_head(out_s, targets_s, torch.zeros(2, 17))
    assert float(loss_0.detach()) == 0.0
    # sai loại head → lỗi rõ ràng
    with pytest.raises(ValueError):
        loss_theo_head({"khong_biet": torch.zeros(1)}, targets_s, weight)
