"""Đo thống kê model zoo H1–H6: số tham số, GFLOPs, độ trễ CPU → model_zoo.json.

Chạy (worktree lane2):
    python -X utf8 scripts/pose/model_zoo_stats.py
Mặc định: pretrained=True (tải weights torchvision lần đầu), 20 lần đo latency
CPU batch 1 ở 256×192, trung vị; in tiến độ từng model; ghi JSON vào
reports/pose/model_zoo.json. GPU KHÔNG dùng trong task này (ghi null); script
vẫn có cờ --gpu để đo thêm khi leader cho phép.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
from torch.utils.flop_counter import FlopCounterMode

from fitcoach.pose.models import CAU_HINH, build_pose_model


def do_latency(model: torch.nn.Module, inp: torch.Tensor, warmup: int, runs: int) -> float:
    """Độ trễ trung vị (ms) của forward batch 1 trên thiết bị hiện tại."""
    with torch.inference_mode():
        for _ in range(warmup):
            model(inp)
        thoi_gian = []
        for i in range(runs):
            bat_dau = time.perf_counter()
            model(inp)
            thoi_gian.append((time.perf_counter() - bat_dau) * 1000.0)
            if (i + 1) % 5 == 0:
                print(f"    đo {i + 1}/{runs}: {thoi_gian[-1]:.1f} ms", flush=True)
    return statistics.median(thoi_gian)


def main() -> None:
    bo_doc_lenh = argparse.ArgumentParser(description=__doc__)
    bo_doc_lenh.add_argument("--runs", type=int, default=20, help="số lần đo latency")
    bo_doc_lenh.add_argument("--warmup", type=int, default=3, help="số lần chạy làm nóng")
    bo_doc_lenh.add_argument(
        "--threads", type=int, default=os.cpu_count(), help="số luồng CPU (ghi vào json)"
    )
    bo_doc_lenh.add_argument(
        "--no-pretrained", action="store_true", help="không tải weights ImageNet"
    )
    bo_doc_lenh.add_argument(
        "--gpu", action="store_true",
        help="đo thêm độ trễ GPU nếu có CUDA (mặc định tắt — phiếu P03 cấm GPU)",
    )
    bo_doc_lenh.add_argument(
        "--dau-ra", default=None, help="đường dẫn json đầu ra (mặc định reports/pose/model_zoo.json)"
    )
    args = bo_doc_lenh.parse_args()

    torch.set_num_threads(args.threads)
    print(f"torch {torch.__version__} · CPU threads = {args.threads}", flush=True)
    H, W = 256, 192
    inp = torch.zeros(1, 3, H, W)
    ket_qua: dict = {
        "input_size": [H, W],
        "batch": 1,
        "cpu_threads": int(args.threads),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "pretrained": not args.no_pretrained,
        "runs": int(args.runs),
        "warmup": int(args.warmup),
        "gpu_dung": False,
        "models": [],
    }
    for ten in sorted(CAU_HINH):
        print(f"[{ten}] dựng model (pretrained={not args.no_pretrained})...", flush=True)
        model = build_pose_model(
            ten, input_size=(H, W), pretrained=not args.no_pretrained
        )
        model.eval()
        so_tham_so = sum(p.numel() for p in model.parameters())
        # GFLOPs: đếm flop của một forward batch 1 bằng FlopCounterMode của torch
        bo_dem = FlopCounterMode(display=False)
        with bo_dem:
            model(inp)
        gflops = bo_dem.get_total_flops() / 1e9
        print(f"[{ten}] params = {so_tham_so:,} · GFLOPs = {gflops:.3f}", flush=True)
        print(f"[{ten}] đo latency CPU ({args.warmup} warmup + {args.runs} lần)...", flush=True)
        cpu_ms = do_latency(model, inp, args.warmup, args.runs)
        gpu_ms = None
        if args.gpu and torch.cuda.is_available():
            model_gpu = model.cuda()
            inp_gpu = inp.cuda()
            print(f"[{ten}] đo latency GPU...", flush=True)
            with torch.inference_mode():
                for _ in range(args.warmup):
                    model_gpu(inp_gpu)
                torch.cuda.synchronize()
            gpu_ms = do_latency(model_gpu, inp_gpu, args.warmup, args.runs)
            model = model.cpu()
        dong = {
            "name": ten,
            "backbone": CAU_HINH[ten]["backbone"],
            "head": CAU_HINH[ten]["head"],
            "params": int(so_tham_so),
            "gflops": round(float(gflops), 4),
            "cpu_latency_ms_median": round(float(cpu_ms), 3),
            "gpu_latency_ms_median": None if gpu_ms is None else round(float(gpu_ms), 3),
        }
        ket_qua["models"].append(dong)
        print(
            f"[{ten}] xong: params={so_tham_so:,} · GFLOPs={gflops:.3f} · CPU median={cpu_ms:.2f} ms",
            flush=True,
        )
    duong_dan = Path(
        args.dau_ra
        or Path(__file__).resolve().parents[2] / "reports" / "pose" / "model_zoo.json"
    )
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    duong_dan.write_text(
        json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã ghi {duong_dan}", flush=True)


if __name__ == "__main__":
    main()
