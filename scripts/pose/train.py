r"""Chạy train model pose từ file yaml.

Cách chạy (PowerShell):
    .\.venv\Scripts\python.exe -X utf8 scripts/pose/train.py --config configs/pose/h2_mnv3_simcc.yaml --offline

DDP (Kaggle): torchrun --nproc_per_node=2 scripts/pose/train.py --config ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import yaml

from fitcoach.pose.models import CAU_HINH
from fitcoach.pose.train import train


def _kiem_tra_cache_imagenet(cfg: dict) -> None:
    import torch
    from torchvision.models import get_model_weights

    model = cfg.get("model", {})
    if not model.get("pretrained", True):
        return
    ten = str(model.get("name", "H2")).strip().upper()
    if ten not in CAU_HINH:
        return  # PoseModel sẽ báo tên không hợp lệ trước khi tải trọng số.
    weights = get_model_weights(CAU_HINH[ten]["backbone"]).DEFAULT
    duong_dan = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    # Torchvision sẽ tải từ mạng nếu file chưa nằm trong cache của Torch Hub.
    if not duong_dan.is_file():
        raise FileNotFoundError(f"Chế độ offline cần trọng số ImageNet đã có: {duong_dan}")


def main() -> None:
    bo_doc = argparse.ArgumentParser(description=__doc__)
    bo_doc.add_argument("--config", required=True, help="đường dẫn file yaml")
    bo_doc.add_argument("--max-steps", type=int, default=None, help="chạy thử N bước")
    bo_doc.add_argument("--max-val-batches", type=int, help="chỉ đo N × batch mẫu đầu của val khi chạy thử")
    bo_doc.add_argument("--out-dir", type=Path, help="thư mục output riêng cho lần chạy này")
    bo_doc.add_argument("--offline", action="store_true", help="yêu cầu trọng số ImageNet đã có trong cache")
    bo_doc.add_argument("--resume", action="store_true", help="tiếp tục từ last.pth")
    args = bo_doc.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("train", {})
    if args.max_steps is not None:
        if args.max_steps < 1:
            bo_doc.error("--max-steps phải là số nguyên dương")
        cfg["train"]["max_steps"] = args.max_steps
    if args.max_val_batches is not None:
        if args.max_val_batches < 1:
            bo_doc.error("--max-val-batches phải là số nguyên dương")
        cfg["train"]["max_val_batches"] = args.max_val_batches
    if args.out_dir is not None:
        cfg["train"]["out_dir"] = str(args.out_dir.resolve())
    if args.resume:
        cfg["train"]["resume"] = True
    # CuBLAS đọc biến này trước lần tính CUDA đầu tiên khi bật chế độ tất định.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.offline:
        try:
            _kiem_tra_cache_imagenet(cfg)
        except FileNotFoundError as exc:
            bo_doc.error(str(exc))
    ket_qua = train(cfg)
    print(json.dumps(ket_qua, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
