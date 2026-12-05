"""Đường dẫn dùng chung. Dữ liệu nặng nằm NGOÀI repo, ở FITCOACH_DATA."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Thư mục dữ liệu (video, ảnh, cache, checkpoint). Mặc định E:/fitcoach_data."""
    return Path(os.environ.get("FITCOACH_DATA", "E:/fitcoach_data"))


def raw_dir(ten_bo: str) -> Path:
    """Dữ liệu gốc tải về của một bộ dữ liệu, ví dụ raw_dir('penn_action')."""
    return data_root() / "raw" / ten_bo


def cache_dir(ten: str) -> Path:
    """Kết quả trung gian tính lại được (keypoint trích, khung ảnh...)."""
    return data_root() / "cache" / ten


def runs_dir(ten: str) -> Path:
    """Checkpoint và log của một lần train."""
    return data_root() / "runs" / ten
