"""Train bộ nhận dạng RF cuối cùng cho app — bước 1 của phiếu APP1_T01.

Cách dùng (python -X utf8):

    python scripts/app/train_bo_nhan_dang.py [--config configs/seq/s1e_tang3_n1_lam_sach.yaml]

Quy trình:

- Nạp cửa sổ ĐÚNG như config S1e bằng ``nap_windows`` (manifest tương đối với
  FITCOACH_DATA, cache ``kps_fitcoach_n1``): CHỈ ĐỌC cache, tuyệt đối không
  trích keypoint (phiên L1 có thể đang ghi cache này); clip bị bỏ (thiếu cache,
  ít người...) được ghi đầy đủ vào json.
- Bỏ cửa sổ đứng yên bằng ``mask_cua_so_dung_yen`` (bản có lọc, S1b+).
- Fit ``RFBaseline(random_state=0)`` trên TOÀN BỘ cửa sổ còn lại — KHÔNG chia
  fold: đánh giá model đã xong ở S1e/S1d (reports/results/S1e_*.json), đây là
  bản chạy thật cho app, train trên nhiều dữ liệu nhất có thể.
- Lưu bằng joblib vào ``FITCOACH_DATA/models/app/rf_tang3_v1.joblib`` một dict:
  ``mo_hinh``, ``lop`` (thứ tự cột ``predict_proba``), ``kind``, ``win_s``,
  ``hop_s``, ``fps_muc_tieu``, ``ten_dac_trung`` (định nghĩa ở
  ``fitcoach.app.bo_nhan_dang``).
- Ghi ``reports/results/APP_rf_tang3_v1.json``: số cửa sổ theo lớp, số clip,
  số nhóm, SHA-256 file joblib, phiên bản scikit-learn, lệnh đã chạy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import data_root  # noqa: E402
from fitcoach.seq.baselines import RFBaseline  # noqa: E402
from fitcoach.seq.experiment import (  # noqa: E402
    mask_cua_so_dung_yen,
    nap_windows,
    sha256_danh_sach_clip,
)

REPO_GOC = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Train RF tầng 3 cho app (APP1_T01 bước 1).")
    bo_doc.add_argument(
        "--config", default="configs/seq/s1e_tang3_n1_lam_sach.yaml",
        help="config nạp cửa sổ (mặc định: S1e có lunge, model + lọc đã chốt)",
    )
    bo_doc.add_argument(
        "--out-joblib", default=None,
        help="mặc định FITCOACH_DATA/models/app/rf_tang3_v1.joblib",
    )
    bo_doc.add_argument(
        "--out-json", default=None,
        help="mặc định reports/results/APP_rf_tang3_v1.json",
    )
    args = bo_doc.parse_args(argv)

    duong_cfg = Path(args.config)
    if not duong_cfg.is_absolute():
        duong_cfg = REPO_GOC / duong_cfg
    if not duong_cfg.is_file():
        raise FileNotFoundError(f"Không có file config: {duong_cfg}")
    cfg = yaml.safe_load(duong_cfg.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config yaml không đúng dạng dict: {duong_cfg}")
    lenh = "python -X utf8 scripts/app/train_bo_nhan_dang.py " + " ".join(
        argv if argv is not None else sys.argv[1:]
    ).strip()

    bat_dau = time.perf_counter()
    print(
        f"nạp cửa sổ theo config: {duong_cfg.name} "
        f"(CHỈ ĐỌC cache {cfg['cache_out_name']} — không trích keypoint)...",
        flush=True,
    )
    du_lieu, records_du = nap_windows(
        cfg["manifests"],
        cfg["cache_out_name"],
        cfg["kind"],
        float(cfg["win_s"]),
        float(cfg["hop_s"]),
        fps_muc_tieu=float(cfg["fps_muc_tieu"]),
        in_tien_do=True,
        ty_le_nguoi_toi_thieu=float(cfg["ty_le_nguoi_toi_thieu"]),
    )
    mask_bo = mask_cua_so_dung_yen(du_lieu, cfg.get("bo_cua_so_dung_yen") or None)
    giu = ~mask_bo
    print(
        f"cửa sổ: {len(du_lieu.y)} (đứng yên bị bỏ {int(mask_bo.sum())}, giữ {int(giu.sum())})",
        flush=True,
    )

    model = RFBaseline(random_state=0)
    model.fit(du_lieu.X[giu], du_lieu.y[giu])

    import joblib
    import sklearn

    from fitcoach.app.bo_nhan_dang import ten_dac_trung

    cac_lop = list(du_lieu.cac_lop)
    ban_goi = {
        "mo_hinh": model,
        # nap_windows mã hoá nhãn bằng chỉ số trong cac_lop → đổi về TÊN lớp
        # theo đúng thứ tự cột predict_proba (= classes_ của RF)
        "lop": [cac_lop[int(c)] for c in model.classes_],
        "kind": str(cfg["kind"]),
        "win_s": float(cfg["win_s"]),
        "hop_s": float(cfg["hop_s"]),
        "fps_muc_tieu": float(cfg["fps_muc_tieu"]),
        "ten_dac_trung": ten_dac_trung(),
    }
    duong_joblib = (
        Path(args.out_joblib) if args.out_joblib
        else data_root() / "models" / "app" / "rf_tang3_v1.joblib"
    )
    duong_joblib.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ban_goi, duong_joblib)

    dem_giu = Counter(cac_lop[i] for i in du_lieu.y[giu])
    dem_bo = Counter(cac_lop[i] for i in du_lieu.y[mask_bo])
    dem_clip = Counter(r.label for r in records_du)
    try:
        import torch

        so_luong_cpu = int(torch.get_num_threads())
    except Exception:
        so_luong_cpu = None
    try:
        ma_git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_GOC,
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        ma_git = None

    ket_qua = {
        "phieu": "APP1_T01",
        "lenh": lenh,
        "file_config": str(duong_cfg),
        "git_commit": ma_git,
        "python": platform.python_version(),
        "so_luong_cpu": so_luong_cpu,
        "thoi_gian_chay_giay": round(time.perf_counter() - bat_dau, 3),
        "thu_vien": {
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "config": {
            "manifests": [str(m) for m in cfg["manifests"]],
            "cache_out_name": str(cfg["cache_out_name"]),
            "kind": str(cfg["kind"]),
            "win_s": float(cfg["win_s"]),
            "hop_s": float(cfg["hop_s"]),
            "fps_muc_tieu": float(cfg["fps_muc_tieu"]),
            "ty_le_nguoi_toi_thieu": float(cfg["ty_le_nguoi_toi_thieu"]),
            "bo_cua_so_dung_yen": cfg.get("bo_cua_so_dung_yen"),
        },
        "du_lieu": {
            "so_clip_manifest": len(records_du) + du_lieu.so_clip_bo_qua,
            "so_clip_du": len(records_du),
            "so_clip_bo_qua": int(du_lieu.so_clip_bo_qua),
            "bo_qua_chi_tiet": dict(du_lieu.bo_qua_chi_tiet),
            "so_clip_theo_lop": {lop: int(dem_clip.get(lop, 0)) for lop in cac_lop},
            "so_nhom": len({r.group for r in records_du}),
            "sha256_clip_id": sha256_danh_sach_clip(records_du),
            "so_window_truoc_loc": int(len(du_lieu.y)),
            "so_window_bo_dung_yen": int(mask_bo.sum()),
            "so_window": int(giu.sum()),
            "so_window_theo_lop": {lop: int(dem_giu.get(lop, 0)) for lop in cac_lop},
            "so_window_bo_dung_yen_theo_lop": {lop: int(dem_bo.get(lop, 0)) for lop in cac_lop},
            "so_nan_thay_the": int(du_lieu.so_nan_thay_the),
            "W": int(du_lieu.W),
            "F": int(du_lieu.F),
        },
        "mo_hinh": {
            "loai": "RFBaseline (RandomForestClassifier trên window_stats)",
            "n_estimators": 100,
            "random_state": 0,
            "lop_thu_tu_proba": ban_goi["lop"],
            "so_dac_trung_goc": len(ban_goi["ten_dac_trung"]),
            "so_dac_trung_thong_ke": 4 * len(ban_goi["ten_dac_trung"]),
        },
        "joblib": {
            "duong": str(duong_joblib),
            "sha256": hashlib.sha256(duong_joblib.read_bytes()).hexdigest(),
            "kich_thuoc_byte": int(duong_joblib.stat().st_size),
        },
    }
    duong_json = (
        Path(args.out_json) if args.out_json
        else REPO_GOC / "reports" / "results" / "APP_rf_tang3_v1.json"
    )
    duong_json.parent.mkdir(parents=True, exist_ok=True)
    duong_json.write_text(
        json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"xong {ket_qua['thoi_gian_chay_giay']:.1f}s: {int(giu.sum())} cửa sổ / "
        f"{len(records_du)} clip / {len({r.group for r in records_du})} nhóm — "
        f"5 lớp theo thứ tự proba: {', '.join(ban_goi['lop'])}",
        flush=True,
    )
    print(f"joblib → {duong_joblib} (sha256 {ket_qua['joblib']['sha256'][:16]}…)", flush=True)
    print(f"json   → {duong_json}", flush=True)
    if dem_clip.get("lunge", 0) == 0:
        print(
            "CẢNH BÁO: không có clip lunge nào đủ dữ liệu sau khi lọc — "
            "nêu trong mục 'Cần leader' của báo cáo APP1_T01.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
