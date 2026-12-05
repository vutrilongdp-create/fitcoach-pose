r"""Đánh giá detector theo hộp trên COCO val.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\eval_detector.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import REPO_ROOT, cache_dir, data_root
from fitcoach.pose.detector import (
    EVAL_SCORE_THRESHOLD, SCORE_THRESHOLD, TOP_K, PersonDetector, ap50, recall_largest,
)
from fitcoach.pose.detector_data import items_for_split, predict_items

REPORT_DIR = REPO_ROOT / "reports" / "results"
WARMUP = 10


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đo AP50, recall người lớn nhất và FPS trên COCO val.")
    parser.add_argument("--data-root", type=Path, default=cache_dir("coco_det"))
    parser.add_argument("--ann-val", type=Path, help="JSON val, tuyệt đối hoặc tương đối với data-root.")
    parser.add_argument("--ckpt", type=Path, default=data_root() / "models" / "detector" / "run1" / "best.pth")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto",
                        help="auto đo thêm CUDA nếu có, cpu chỉ đo CPU.")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("--cpu-threads phải dương.")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    items = items_for_split(args.data_root, "val", args.ann_val)
    if not items:
        raise ValueError("Tập val không có ảnh.")
    cpu = PersonDetector.load(args.ckpt, "cpu")
    cpu.score_thr = EVAL_SCORE_THRESHOLD  # giữ hộp điểm thấp để AP quét đủ ngưỡng
    preds, fps_cpu = predict_items(cpu, items, warmup=WARMUP)
    fps_gpu = None
    metric_device = "cpu"
    if args.device == "auto" and torch.cuda.is_available():
        gpu = PersonDetector.load(args.ckpt, "cuda")
        gpu.score_thr = EVAL_SCORE_THRESHOLD
        preds, fps_gpu = predict_items(gpu, items, warmup=WARMUP)
        metric_device = "cuda"
    gts = [item["boxes"] for item in items]
    result = {
        "ap50": ap50(preds, gts),
        "recall_largest": recall_largest(preds, gts),
        "n_images": len(items),
        "fps_cpu": fps_cpu,
        "fps_gpu": fps_gpu,
        "n_parameters": sum(p.numel() for p in cpu.model.parameters()),
        "cfg": cpu.model.cfg,
        "train_cfg": cpu.train_cfg,
        "seed": cpu.train_cfg.get("seed"),
        "cpu_threads": args.cpu_threads,
        "metric_device": metric_device,
        "warmup": WARMUP,
        "score_threshold_app": SCORE_THRESHOLD,
        "score_threshold_ap": EVAL_SCORE_THRESHOLD,
        "top_k": TOP_K,
    }
    name = args.ckpt.resolve().parent.name
    path = REPORT_DIR / f"DET_{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"AP50 {result['ap50']:.4f} | recall_largest {result['recall_largest']:.4f} | {len(items)} ảnh")
    print(f"CPU {fps_cpu:.1f} FPS" + (f" | GPU {fps_gpu:.1f} FPS" if fps_gpu is not None else ""))
    print(f"Kết quả: {path}")


if __name__ == "__main__":
    main()
