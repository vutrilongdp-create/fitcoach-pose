"""Chạy thí nghiệm S1/S1b theo config yaml (task A04, A06).

Cách dùng (python -X utf8):

    python scripts/seq/run_experiment.py --config configs/seq/s1b_tang3_n1.yaml
    python scripts/seq/run_experiment.py --config ... --chi-model gru,stgcn   # một phần model
    python scripts/seq/run_experiment.py --config ... --so-seed 1             # chạy khói nhanh

Đọc config → ``fitcoach.seq.experiment.run_experiment`` → ghi kết quả json +
bảng markdown. In tiến độ từng fold/model (lệnh chạy lâu phải in tiến độ).

Khi dùng ``--chi-model`` / ``--so-seed``, file kết quả có hậu tố
(``<out>.chi_gru-stgcn.seed1.json``) để không ghi đè kết quả chạy đủ.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.seq.experiment import run_experiment, viet_md  # noqa: E402

REPO_GOC = Path(__file__).resolve().parents[2]


def git_commit(goc: Path = REPO_GOC) -> str | None:
    """``git rev-parse HEAD`` (kèm ``+sua`` nếu code chạy thí nghiệm có thay đổi).

    Không có git (gói Kaggle) → đọc ``GIT_COMMIT.txt``, gắn ``+goi``; không có cả hai → None.

    Chỉ xét ``src/ scripts/ configs/`` (KINH_NGHIEM mục F): file người dùng stage ở chỗ
    khác (notebook, ghi chú) không làm kết quả khác đi nên không gắn ``+sua``.
    """
    try:
        ma = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=goc, capture_output=True, text=True,
            timeout=10, check=True,
        ).stdout.strip()
        ban = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             "src", "scripts", "configs"], cwd=goc,
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return ma + ("+sua" if ban else "")
    except Exception:
        # Kaggle: gói zip không có .git, chỉ có GIT_COMMIT.txt do leader ghi lúc đóng gói
        try:
            ma = (goc / "GIT_COMMIT.txt").read_text(encoding="utf-8").strip()
            return (ma + "+goi") if ma else None
        except OSError:
            return None


def phien_ban_thu_vien() -> dict[str, str | None]:
    """Phiên bản các thư viện quyết định cách chia fold và metric (KINH_NGHIEM mục F:
    local và Kaggle chia fold khác nhau mà metadata không có phiên bản để truy)."""
    from importlib import metadata as md

    ket_qua: dict[str, str | None] = {}
    for ten in ("numpy", "scikit-learn", "scipy", "torch", "pyyaml"):
        try:
            ket_qua[ten] = md.version(ten)
        except md.PackageNotFoundError:
            ket_qua[ten] = None
    return ket_qua


def _hau_to(cfg_goc: dict, chi_model: list[str] | None, so_seed: int | None) -> str:
    phan = []
    if chi_model:
        phan.append("chi_" + "-".join(chi_model))
    if so_seed is not None:
        phan.append(f"seed{so_seed}")
    return ("." + ".".join(phan)) if phan else ""


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Chạy thí nghiệm S1/S1b theo config yaml.")
    bo_doc.add_argument("--config", required=True, help="đường dẫn file yaml")
    bo_doc.add_argument(
        "--chi-model", default=None,
        help="chỉ chạy các model này (cách nhau dấu phẩy), vd gru,stgcn",
    )
    bo_doc.add_argument("--so-seed", type=int, default=None, help="chỉ dùng N seed đầu")
    args = bo_doc.parse_args(argv)

    duong_cfg = Path(args.config)
    if not duong_cfg.is_absolute():
        duong_cfg = (REPO_GOC / duong_cfg).resolve()
    if not duong_cfg.is_file():
        raise FileNotFoundError(f"Không có file config: {duong_cfg}")
    cfg = yaml.safe_load(duong_cfg.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config yaml không đúng dạng dict: {duong_cfg}")

    chi_model = None
    if args.chi_model:
        chi_model = [t.strip().lower() for t in args.chi_model.split(",") if t.strip()]
        co_san = list(cfg.get("models", chi_model))
        la = [t for t in chi_model if t not in co_san]
        if la:
            raise ValueError(f"--chi-model có model không nằm trong config: {la}")
        cfg["models"] = chi_model
    if args.so_seed is not None:
        if args.so_seed < 1:
            raise ValueError("--so-seed phải ≥ 1")
        cfg["seeds"] = list(cfg.get("seeds", [0, 1, 2]))[: args.so_seed]

    # out_json/out_md tương đối với gốc repo; manifest tương đối với
    # FITCOACH_DATA (resolve bên trong experiment — cùng gốc với cache)
    hau_to = _hau_to(cfg, chi_model, args.so_seed)
    for khoa in ("out_json", "out_md"):
        if khoa in cfg:
            p = Path(cfg[khoa])
            if not p.is_absolute():
                p = (REPO_GOC / p).resolve()
            if hau_to:
                p = p.with_name(p.stem + hau_to + p.suffix)
            cfg[khoa] = str(p)

    print(f"config: {duong_cfg}", flush=True)
    # lấy commit TRƯỚC khi chạy: chạy dài vài chục phút, commit trong lúc đó không được
    # ghi nhầm thành code đã chạy (KINH_NGHIEM mục F, lượt S1c)
    ma_git = git_commit()
    bat_dau = time.perf_counter()
    ket_qua = run_experiment(cfg, in_tien_do=True)
    thoi_gian = time.perf_counter() - bat_dau

    ket_qua["thoi_gian_tong_giay"] = round(thoi_gian, 3)
    ket_qua["metadata"] = {
        "file_config": str(duong_cfg),
        "git_commit": ma_git,
        "lenh": " ".join([Path(sys.argv[0]).name] + (argv if argv is not None else sys.argv[1:])),
        "chi_model": chi_model,
        "so_seed": args.so_seed,
        "python": platform.python_version(),
        "may": platform.node(),
        "thoi_gian_tung_model_giay": {
            ten: q["thoi_gian_giay"] for ten, q in ket_qua["ket_qua"].items()
        },
        "thiet_bi": ket_qua.get("thiet_bi"),
    }
    ket_qua["metadata"]["thu_vien"] = phien_ban_thu_vien()
    try:
        import torch

        ket_qua["metadata"]["torch"] = torch.__version__
        if torch.cuda.is_available():
            ket_qua["metadata"]["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    file_json = Path(cfg["out_json"])
    file_json.parent.mkdir(parents=True, exist_ok=True)
    file_json.write_text(
        json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    viet_md(ket_qua, cfg["out_md"])
    print(f"xong trong {thoi_gian:.1f}s → {file_json} + {cfg['out_md']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
