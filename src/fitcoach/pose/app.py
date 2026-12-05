"""Cấu hình và cách nạp pipeline pose mặc định của app FitCoach."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from fitcoach.paths import data_root
from fitcoach.pose.detector import PersonDetector
from fitcoach.pose.models import PoseModel
from fitcoach.pose.tracker import PosePipeline


POSE_APP = {
    "ckpt": "models/pose/p13/N1_b4000_p0_s0/last.pth",
    "sha256": "56b9b4d46e7857486d671afc322f6ae4bf8718784f1b631701c85705d62e30bb",
    "tau": 0.25,
    # conf gốc của SimCC tối đa ≈ 0,066 (đỉnh nhãn Gauss sigma 6), nên app chia cho đỉnh đó để
    # ngưỡng 0,3 của các bước sau có nghĩa (P14).
    "chuan_hoa_conf": True,
    "ten": "N1",
    "nguon": "reports/tasks/P13.md",
}
DETECTOR_APP = {
    "ckpt": "models/detector/run2c/best.pth",
    "sha256": "b27d1bae103a793688d35f4c1b5ef96a6385be2bddf64324495520a0a3207abb",
    "ten": "run2c",
    "nguon": "reports/tasks/P10.md",
}


def sha256_file(path: str | Path) -> str:
    """Tính SHA-256 của file theo từng khối dữ liệu."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def nap_pose_model(ckpt: str | Path) -> tuple[PoseModel, str]:
    """Dựng model theo config train, lấy SHA-256 của chính file được nạp."""
    with Path(ckpt).open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        trang_thai = torch.load(f, map_location="cpu", weights_only=True)
    cfg = trang_thai["cfg"]["model"]
    model = PoseModel(
        cfg.get("name", "H2"),
        num_joints=int(cfg.get("num_joints", 17)),
        input_size=tuple(int(v) for v in cfg.get("input_size", (256, 192))),
        split_ratio=float(cfg.get("split_ratio", 2.0)),
        pretrained=False,  # Đã có toàn bộ trọng số trong checkpoint.
    )
    model.load_state_dict(trang_thai["model"], strict=True)
    return model, sha256


def _doi_chieu_sha(duong: Path, sha: str, sha_mong_doi: str) -> None:
    if sha != sha_mong_doi:
        raise ValueError(f"SHA-256 không khớp cho {duong}. Mong đợi {sha_mong_doi}, thực tế {sha}.")


def kiem_tra_checkpoint(ckpt, cau_hinh: dict, *, kiem_tra_sha=True) -> tuple[Path, str]:
    """Tìm checkpoint, tính SHA-256 và đối chiếu khi dùng file mặc định."""
    duong = data_root() / cau_hinh["ckpt"] if ckpt is None else Path(ckpt)
    if not duong.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint {duong}. "
            f"Đặt checkpoint {cau_hinh['ten']} tại {cau_hinh['ckpt']} trong FITCOACH_DATA. "
            f"Xem nguồn checkpoint trong {cau_hinh['nguon']}."
        )
    sha = sha256_file(duong)
    if ckpt is None and kiem_tra_sha:
        _doi_chieu_sha(duong, sha, cau_hinh["sha256"])
    return duong, sha


def tao_pipeline_app(
    device="auto", *, pose_ckpt=None, det_ckpt=None, tau=None, loc_khop=None, kiem_tra_sha=True,
) -> tuple[PosePipeline, dict]:
    """Nạp pipeline app và trả thông tin checkpoint, thiết bị, nhiệt độ giải mã."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    thiet_bi = torch.device(device)
    duong_pose, _ = kiem_tra_checkpoint(pose_ckpt, POSE_APP, kiem_tra_sha=kiem_tra_sha)
    duong_det, det_sha = kiem_tra_checkpoint(det_ckpt, DETECTOR_APP, kiem_tra_sha=kiem_tra_sha)
    model, pose_sha = nap_pose_model(duong_pose)
    if pose_ckpt is None and kiem_tra_sha:
        _doi_chieu_sha(duong_pose, pose_sha, POSE_APP["sha256"])
    detector = PersonDetector.load(duong_det, thiet_bi)
    tau = POSE_APP["tau"] if tau is None else tau
    pipeline = PosePipeline(
        detector, model, loc_khop=loc_khop, device=thiet_bi, tau=tau,
        chuan_hoa_conf=POSE_APP["chuan_hoa_conf"],
    )
    ten_pose = POSE_APP["ten"] if pose_ckpt is None or pose_sha == POSE_APP["sha256"] else duong_pose.stem
    ten_detector = DETECTOR_APP["ten"] if det_ckpt is None or det_sha == DETECTOR_APP["sha256"] else duong_det.stem
    return pipeline, {
        "pose_ckpt": str(duong_pose.resolve()),
        "pose_sha256": pose_sha,
        "det_ckpt": str(duong_det.resolve()),
        "det_sha256": det_sha,
        "tau": tau,
        "chuan_hoa_conf": POSE_APP["chuan_hoa_conf"],
        "thiet_bi": str(thiet_bi),
        "ten_pose": ten_pose,
        "ten_detector": ten_detector,
    }
