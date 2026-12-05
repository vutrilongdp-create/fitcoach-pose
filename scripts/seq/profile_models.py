"""Profiling model chuỗi DL (A06 mục 4) — tìm vì sao ST-GCN chậm bất thường ở A04.

Cách chạy (vài phút):

    .venv\\Scripts\\python.exe -X utf8 scripts\\seq\\profile_models.py

Đo cho từng model (gru, lstm, tcn, transformer, stgcn), đầu vào đúng cỡ thí nghiệm:
W = 50 (2 s × 25 fps), F lấy từ ``build_features(kind="coords+angles")``; ST-GCN
nhận (B, 50, 17, 3); batch 128; 4 lớp.

- số tham số;
- ms/bước train (forward + backward + Adam step): trung vị của ``--so-buoc`` bước đo
  sau ``--khoi-dong`` bước khởi động;
- CPU (``--so-luong`` luồng) với ``torch.use_deterministic_algorithms`` BẬT và TẮT;
  CUDA nếu có (deterministic bật, ``CUBLAS_WORKSPACE_CONFIG=:4096:8``);
- riêng ST-GCN: ``torch.profiler`` trên CPU (deterministic bật), top 10 op theo
  thời gian CPU tự thân.

Ghi ``reports/results/S1b_profile.json`` và ``.md``.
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

# CUBLAS phải đặt TRƯỚC lần dùng CUDA đầu tiên (deterministic trên GPU)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fitcoach.seq import models as mq  # noqa: E402
from fitcoach.seq.features import build_features  # noqa: E402

REPO_GOC = Path(__file__).resolve().parents[2]
CAC_MODEL = ("gru", "lstm", "tcn", "transformer", "stgcn")


def so_dac_trung(kind: str = "coords+angles") -> int:
    """F của ``build_features`` (dựng trên khung xương giả hợp lệ — chỉ lấy số cột)."""
    rng = np.random.default_rng(0)
    kps = np.zeros((10, 17, 3), dtype=np.float32)
    kps[:, :, :2] = rng.uniform(50, 200, (10, 17, 2))
    kps[:, :, 2] = 0.9
    feat, _ = build_features(kps, 25.0, kind)
    return int(feat.shape[1])


def _dau_vao(ten: str, batch: int, W: int, F: int, thiet_bi: torch.device):
    g = torch.Generator().manual_seed(0)
    if ten == "stgcn":
        x = torch.randn(batch, W, 17, 3, generator=g)
    else:
        x = torch.randn(batch, W, F, generator=g)
    y = torch.randint(0, 4, (batch,), generator=g)
    return x.to(thiet_bi), y.to(thiet_bi)


def do_ms_moi_buoc(
    ten: str,
    thiet_bi: str = "cpu",
    deterministic: bool = True,
    so_buoc: int = 30,
    khoi_dong: int = 5,
    batch: int = 128,
    W: int = 50,
    F: int = 43,
    n_lop: int = 4,
) -> dict:
    """ms/bước train (trung vị) của một model trên một cấu hình thiết bị."""
    dev = torch.device(thiet_bi)
    torch.use_deterministic_algorithms(deterministic)
    torch.manual_seed(0)
    model = mq.build_seq_model(ten, in_dim=F, n_classes=n_lop).to(dev)
    model.train()
    bo_toi_uu = torch.optim.Adam(model.parameters(), lr=1e-3)
    ham_loi = torch.nn.CrossEntropyLoss()
    x, y = _dau_vao(ten, batch, W, F, dev)
    cac_ms: list[float] = []
    loi_det = None
    for i in range(khoi_dong + so_buoc):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            loi = ham_loi(model(x), y)
            bo_toi_uu.zero_grad()
            loi.backward()
            bo_toi_uu.step()
        except RuntimeError as e:
            if "deterministic" not in str(e).lower() or loi_det is not None:
                raise
            # op không có bản deterministic → ghi lại, chạy tiếp ở warn_only
            loi_det = str(e).splitlines()[0][:200]
            torch.use_deterministic_algorithms(True, warn_only=True)
            continue
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i >= khoi_dong:
            cac_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "ms_moi_buoc_trung_vi": round(statistics.median(cac_ms), 3) if cac_ms else None,
        "ms_min": round(min(cac_ms), 3) if cac_ms else None,
        "ms_max": round(max(cac_ms), 3) if cac_ms else None,
        "so_buoc_do": len(cac_ms),
        "op_khong_deterministic": loi_det,
    }


def profile_stgcn(batch: int = 128, W: int = 50, so_buoc: int = 3, top: int = 10) -> list[dict]:
    """torch.profiler trên CPU (deterministic bật) → top op theo thời gian CPU tự thân."""
    from torch.profiler import ProfilerActivity, profile

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    model = mq.build_seq_model("stgcn", in_dim=0, n_classes=4)
    model.train()
    bo_toi_uu = torch.optim.Adam(model.parameters(), lr=1e-3)
    ham_loi = torch.nn.CrossEntropyLoss()
    x, y = _dau_vao("stgcn", batch, W, 0, torch.device("cpu"))
    loi = ham_loi(model(x), y)  # khởi động
    loi.backward()
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(so_buoc):
            loi = ham_loi(model(x), y)
            bo_toi_uu.zero_grad()
            loi.backward()
            bo_toi_uu.step()
    cac_su_kien = sorted(
        prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True
    )
    tong = sum(e.self_cpu_time_total for e in cac_su_kien) or 1.0
    return [
        {
            "op": e.key,
            "self_cpu_ms_moi_buoc": round(e.self_cpu_time_total / 1000.0 / so_buoc, 3),
            "ty_le": round(e.self_cpu_time_total / tong, 4),
            "so_lan_goi_moi_buoc": round(e.count / so_buoc, 1),
        }
        for e in cac_su_kien[:top]
    ]


def chay(
    cac_model=CAC_MODEL,
    so_buoc: int = 30,
    khoi_dong: int = 5,
    batch: int = 128,
    so_luong: int = 4,
    dung_cuda: bool = True,
    co_profiler: bool = True,
) -> dict:
    """Đo mọi model → dict kết quả (khoá cố định, test kiểm)."""
    torch.set_num_threads(so_luong)
    W = 50
    F = so_dac_trung()
    co_cuda = dung_cuda and torch.cuda.is_available()
    ket_qua: dict = {
        "W": W,
        "F": F,
        "batch": batch,
        "so_luong_cpu": so_luong,
        "so_buoc_do": so_buoc,
        "so_buoc_khoi_dong": khoi_dong,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if co_cuda else None,
        "models": {},
    }
    for ten in cac_model:
        m = mq.build_seq_model(ten, in_dim=F, n_classes=4)
        ban = {"so_tham_so": int(sum(p.numel() for p in m.parameters() if p.requires_grad))}
        chung = dict(so_buoc=so_buoc, khoi_dong=khoi_dong, batch=batch, W=W, F=F)
        ban["cpu_det_bat"] = do_ms_moi_buoc(ten, "cpu", True, **chung)
        ban["cpu_det_tat"] = do_ms_moi_buoc(ten, "cpu", False, **chung)
        if co_cuda:
            ban["cuda_det_bat"] = do_ms_moi_buoc(ten, "cuda", True, **chung)
        ket_qua["models"][ten] = ban
        print(f"  {ten}: {json.dumps(ban, ensure_ascii=False)}", flush=True)
    torch.use_deterministic_algorithms(False)
    if co_profiler and "stgcn" in cac_model:
        ket_qua["stgcn_top_op_cpu_det_bat"] = profile_stgcn(batch=batch, W=W)
        torch.use_deterministic_algorithms(False)
    return ket_qua


def viet_md(kq: dict, duong: Path) -> None:
    co_cuda = kq.get("gpu") is not None
    dong = [
        "# S1b — Profiling model DL (A06 mục 4)",
        "",
        f"- Đầu vào: batch {kq['batch']}, W={kq['W']}, F={kq['F']} (ST-GCN: 17×3); 4 lớp.",
        f"- CPU {kq['so_luong_cpu']} luồng; GPU: {kq.get('gpu') or 'không dùng'}; "
        f"torch {kq['torch']}.",
        f"- ms/bước = trung vị {kq['so_buoc_do']} bước (forward + backward + Adam) sau "
        f"{kq['so_buoc_khoi_dong']} bước khởi động.",
        "",
        "| Model | Số tham số | CPU det bật (ms) | CPU det tắt (ms) |"
        + (" CUDA det bật (ms) |" if co_cuda else ""),
        "|---|---|---|---|" + ("---|" if co_cuda else ""),
    ]
    for ten, v in kq["models"].items():
        o = [
            ten,
            f"{v['so_tham_so']:,}",
            str(v["cpu_det_bat"]["ms_moi_buoc_trung_vi"]),
            str(v["cpu_det_tat"]["ms_moi_buoc_trung_vi"]),
        ]
        if co_cuda:
            o.append(str(v.get("cuda_det_bat", {}).get("ms_moi_buoc_trung_vi")))
        dong.append("| " + " | ".join(o) + " |")
    ghi_chu = [
        f"- {ten} ({cau_hinh}): op không deterministic: {v[cau_hinh]['op_khong_deterministic']}"
        for ten, v in kq["models"].items()
        for cau_hinh in ("cpu_det_bat", "cuda_det_bat")
        if v.get(cau_hinh, {}).get("op_khong_deterministic")
    ]
    if ghi_chu:
        dong += ["", *ghi_chu]
    if kq.get("stgcn_top_op_cpu_det_bat"):
        dong += [
            "",
            "## ST-GCN — top op theo thời gian CPU tự thân (deterministic bật)",
            "",
            "| Op | ms/bước | Tỉ lệ | Số lần gọi/bước |",
            "|---|---|---|---|",
        ]
        for e in kq["stgcn_top_op_cpu_det_bat"]:
            dong.append(
                f"| `{e['op']}` | {e['self_cpu_ms_moi_buoc']} | {e['ty_le'] * 100:.1f}% | "
                f"{e['so_lan_goi_moi_buoc']} |"
            )
    dong.append("")
    duong.parent.mkdir(parents=True, exist_ok=True)
    duong.write_text("\n".join(dong), encoding="utf-8")


def main(argv=None) -> int:
    bo_doc = argparse.ArgumentParser(description="Profiling model chuỗi DL (A06).")
    bo_doc.add_argument("--models", default=",".join(CAC_MODEL))
    bo_doc.add_argument("--so-buoc", type=int, default=30)
    bo_doc.add_argument("--khoi-dong", type=int, default=5)
    bo_doc.add_argument("--batch", type=int, default=128)
    bo_doc.add_argument("--so-luong", type=int, default=4)
    bo_doc.add_argument("--chi-cpu", action="store_true", help="không đo CUDA")
    bo_doc.add_argument("--khong-profiler", action="store_true")
    bo_doc.add_argument(
        "--out-json", type=Path, default=REPO_GOC / "reports" / "results" / "S1b_profile.json"
    )
    bo_doc.add_argument(
        "--out-md", type=Path, default=REPO_GOC / "reports" / "results" / "S1b_profile.md"
    )
    args = bo_doc.parse_args(argv)
    cac_model = [t.strip() for t in args.models.split(",") if t.strip()]
    la = [t for t in cac_model if t not in CAC_MODEL]
    if la:
        raise ValueError(f"model lạ: {la}")
    kq = chay(
        cac_model,
        so_buoc=args.so_buoc,
        khoi_dong=args.khoi_dong,
        batch=args.batch,
        so_luong=args.so_luong,
        dung_cuda=not args.chi_cpu,
        co_profiler=not args.khong_profiler,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(kq, ensure_ascii=False, indent=2), encoding="utf-8")
    viet_md(kq, args.out_md)
    print(f"→ {args.out_json} + {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
