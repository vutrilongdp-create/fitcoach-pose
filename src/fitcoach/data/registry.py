"""Sổ đăng ký bộ dữ liệu — đọc configs/datasets.yaml (task D01).

Mỗi mục trong yaml mô tả một bộ dữ liệu nguồn (xem header của configs/datasets.yaml).
Con số không chắc chắn phải là null trong yaml — registry không tự đoán.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from fitcoach import LOP_CHINH
from fitcoach.paths import REPO_ROOT

# Đường dẫn mặc định của sổ đăng ký (dưới REPO_ROOT, không hard-code ổ đĩa khác).
DUONG_DAN_MAC_DINH = REPO_ROOT / "configs" / "datasets.yaml"

# Giá trị hợp lệ của trường trang_thai_link (đã ghi trong header yaml).
TRANG_THAI_HOP_LE = ("ok", "chet", "khong_ro")

# Trường bắt buộc phải có trong mỗi mục; thiếu → lỗi cấu hình.
TRUONG_BAT_BUOC = ("trang_chu", "lop", "nhan", "trang_thai_link", "ngay_kiem", "trich_dan")

# Loại nhãn hợp lệ của trường nhan (theo phiếu D01).
LOAI_NHAN = ("class", "keypoints2d", "keypoints3d", "reps", "form")


@dataclass
class DatasetInfo:
    """Thông tin một bộ dữ liệu nguồn (một mục trong datasets.yaml)."""

    ten: str
    trang_chu: str
    url_tai: str | None
    giay_phep: str | None
    can_dang_ky: bool
    dung_luong_gb: float | None
    lop: dict[str, str | None]
    bien_the: list[str]
    nhan: list[str]
    so_clip: dict[str, int | None]
    trang_thai_link: str
    ngay_kiem: str
    trich_dan: str
    ghi_chu: str = ""


def _kiem_tra_muc(ten: str, muc: Mapping[str, Any]) -> None:
    """Kiểm tra một mục registry; vi phạm → ValueError với thông báo tiếng Việt."""
    thieu = [t for t in TRUONG_BAT_BUOC if t not in muc]
    if thieu:
        raise ValueError(f"Bộ '{ten}' thiếu trường bắt buộc: {', '.join(thieu)}")
    lop = muc["lop"]
    if not isinstance(lop, Mapping):
        raise ValueError(f"Bộ '{ten}': trường 'lop' phải là map 4 lớp chính → tên gốc")
    lop_la = [k for k in lop if k not in LOP_CHINH]
    if lop_la:
        raise ValueError(
            f"Bộ '{ten}': lop có khoá không thuộc LOP_CHINH {LOP_CHINH}: {lop_la}"
        )
    nhan = muc["nhan"]
    if not isinstance(nhan, list) or not nhan:
        raise ValueError(f"Bộ '{ten}': trường 'nhan' phải là list không rỗng")
    nhan_la = [n for n in nhan if n not in LOAI_NHAN]
    if nhan_la:
        raise ValueError(f"Bộ '{ten}': nhan có loại lạ {nhan_la} — hợp lệ: {LOAI_NHAN}")
    if muc["trang_thai_link"] not in TRANG_THAI_HOP_LE:
        raise ValueError(
            f"Bộ '{ten}': trang_thai_link='{muc['trang_thai_link']}' "
            f"không thuộc {TRANG_THAI_HOP_LE}"
        )


def load_registry(path: str | Path | None = None) -> dict[str, DatasetInfo]:
    """Đọc yaml sổ đăng ký → dict ten → DatasetInfo (mặc định configs/datasets.yaml).

    Vi phạm cấu trúc (thiếu trường, khoá lớp lạ, loại nhãn lạ) → ValueError.
    """
    duong_dan = Path(path) if path is not None else DUONG_DAN_MAC_DINH
    with duong_dan.open("r", encoding="utf-8") as f:
        du_lieu = yaml.safe_load(f)
    if not isinstance(du_lieu, Mapping):
        raise ValueError(f"Sổ đăng ký {duong_dan} phải là map ten → mục thông tin")
    ket_qua: dict[str, DatasetInfo] = {}
    for ten, muc in du_lieu.items():
        _kiem_tra_muc(ten, muc)
        ket_qua[ten] = DatasetInfo(
            ten=ten,
            trang_chu=str(muc["trang_chu"]),
            url_tai=muc.get("url_tai"),
            giay_phep=muc.get("giay_phep"),
            can_dang_ky=bool(muc.get("can_dang_ky", False)),
            dung_luong_gb=muc.get("dung_luong_gb"),
            lop=dict(muc["lop"]),
            bien_the=list(muc.get("bien_the") or []),
            nhan=list(muc["nhan"]),
            so_clip=dict(muc.get("so_clip") or {}),
            trang_thai_link=str(muc["trang_thai_link"]),
            ngay_kiem=str(muc["ngay_kiem"]),
            trich_dan=str(muc["trich_dan"]),
            ghi_chu=str(muc.get("ghi_chu") or ""),
        )
    return ket_qua


def sources_for(
    label: str, chi_tai_duoc: bool = False, path: str | Path | None = None
) -> list[DatasetInfo]:
    """Các bộ có lớp `label` (lop[label] khác null); truyền path để dùng sổ khác.

    chi_tai_duoc=True → chỉ giữ bộ tải ngay được: url_tai không null, không cần đăng ký,
    link sống (trang_thai_link == 'ok'). Kết quả sắp theo tên bộ.
    """
    if label not in LOP_CHINH:
        raise ValueError(f"label '{label}' không thuộc LOP_CHINH {LOP_CHINH}")
    so = load_registry(path)
    ket_qua = [info for info in so.values() if info.lop.get(label)]
    if chi_tai_duoc:
        ket_qua = [
            info
            for info in ket_qua
            if info.url_tai is not None and not info.can_dang_ky
            and info.trang_thai_link == "ok"
        ]
    return sorted(ket_qua, key=lambda info: info.ten)
