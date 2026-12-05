"""Test sổ đăng ký bộ dữ liệu (task D01): đọc file thật trong repo + bắt lỗi cấu hình."""

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from fitcoach import LOP_CHINH
from fitcoach.data.registry import DatasetInfo, load_registry, sources_for


@contextmanager
def thu_muc_tam():
    """Thư mục tạm ghi được, tự dọn dẹp (mẫu từ test_manifest.py — môi trường không có
    thư mục tạm hệ thống thì skip)."""
    thu_muc = None
    try:
        thu_muc = Path(tempfile.mkdtemp(prefix="fitcoach_test_"))
    except OSError:
        pass
    if thu_muc is None:
        ung_cu = Path(__file__).resolve().parent / "_tam_test"
        try:
            ung_cu.mkdir(parents=True, exist_ok=True)
            thu_nghiem = ung_cu / ".thu_ghi"
            thu_nghiem.write_text("x", encoding="utf-8")
            thu_nghiem.unlink()
            thu_muc = ung_cu
        except OSError:
            pass
    if thu_muc is None:
        pytest.skip("Không có thư mục tạm ghi được — bỏ qua test viết file")
    try:
        yield thu_muc
    finally:
        shutil.rmtree(thu_muc, ignore_errors=True)


def viet_yaml_soi(kich_ban: dict, thu_muc: Path) -> Path:
    """Ghi một sổ đăng ký nhỏ (dict python) ra file yaml để test lỗi."""
    p = thu_muc / "datasets_soi.yaml"
    p.write_text(yaml.safe_dump(kich_ban, allow_unicode=True), encoding="utf-8")
    return p


def muc_dung():
    """Một mục registry hợp lệ tối giản."""
    return {
        "trang_chu": "https://example.org/bo",
        "url_tai": "https://example.org/bo.zip",
        "giay_phep": "CC BY 4.0",
        "can_dang_ky": False,
        "dung_luong_gb": 1.0,
        "lop": {lop: lop for lop in LOP_CHINH},
        "bien_the": [],
        "nhan": ["class"],
        "so_clip": {lop: None for lop in LOP_CHINH},
        "trang_thai_link": "ok",
        "ngay_kiem": "2026-11-18",
        "trich_dan": "DOI 10.5/x",
        "ghi_chu": "",
    }


# --- Đọc file thật trong repo --------------------------------------------------


def test_doc_file_that_trong_repo():
    so = load_registry()  # mặc định configs/datasets.yaml dưới REPO_ROOT
    assert len(so) >= 9  # tiêu chí phiếu: ≥ 9 bộ
    for ten, info in so.items():
        assert info.ten == ten
        assert info.trang_thai_link in ("ok", "chet", "khong_ro"), ten
        assert info.ngay_kiem == "2026-11-18", ten
        assert info.trich_dan, ten  # mỗi bộ phải có trích dẫn
        assert set(info.lop) <= set(LOP_CHINH), ten


def test_file_that_co_du_nguon_plank():
    # ≥ 1 bộ Kaggle có plank + ≥ 2 bộ plank công khai (không Kaggle) — tiêu chí phiếu.
    so = load_registry()
    plank_kaggle = [
        info for info in so.values()
        if info.lop.get("plank") and info.trang_chu.startswith("https://www.kaggle.com")
    ]
    plank_cong_khai = [
        info for info in so.values()
        if info.lop.get("plank") and not info.trang_chu.startswith("https://www.kaggle.com")
    ]
    assert len(plank_kaggle) >= 1, "Cần ≥ 1 bộ Kaggle có plank"
    assert len(plank_cong_khai) >= 2, "Cần ≥ 2 bộ plank công khai (Zenodo/HF/Mendeley/GitHub)"


def test_datasetinfo_dung_truong():
    so = load_registry()
    info = next(iter(so.values()))
    cac_truong = {f for f in DatasetInfo.__dataclass_fields__}
    for truong in ("ten", "trang_chu", "url_tai", "giay_phep", "can_dang_ky",
                   "dung_luong_gb", "lop", "bien_the", "nhan", "so_clip",
                   "trang_thai_link", "ngay_kiem", "trich_dan"):
        assert truong in cac_truong


# --- sources_for ---------------------------------------------------------------


def test_sources_for_squat_va_plank():
    squat = sources_for("squat")
    assert any(info.ten == "penn_action" for info in squat)
    plank = sources_for("plank")
    assert any(info.ten == "sana_pose_landmarks" for info in plank)
    assert any(info.ten == "kaggle_workout_fitness_video" for info in plank)


def test_sources_for_chi_tai_duoc():
    chi_tai = sources_for("squat", chi_tai_duoc=True)
    for info in chi_tai:
        assert info.url_tai is not None
        assert info.can_dang_ky is False
        assert info.trang_thai_link == "ok"
    # mọi kết quả đầy đủ là tập cha của kết quả không lọc
    assert {info.ten for info in chi_tai} <= {info.ten for info in sources_for("squat")}


def test_sources_for_label_la():
    with pytest.raises(ValueError, match="LOP_CHINH"):
        sources_for("burpee")


# --- Bắt lỗi cấu hình (yaml giả) -----------------------------------------------


def test_lop_khoa_la_bao_loi():
    muc = muc_dung()
    muc["lop"] = {lop: lop for lop in LOP_CHINH}
    muc["lop"]["abs"] = "crunch"  # khoá lớp lạ
    with thu_muc_tam() as tam:
        p = viet_yaml_soi({"bo_soi": muc}, tam)
        with pytest.raises(ValueError, match="LOP_CHINH"):
            load_registry(p)


def test_thieu_truong_bat_buoc():
    muc = muc_dung()
    del muc["trang_chu"]
    with thu_muc_tam() as tam:
        p = viet_yaml_soi({"bo_soi": muc}, tam)
        with pytest.raises(ValueError, match="thiếu trường"):
            load_registry(p)


def test_trang_thai_link_la():
    muc = muc_dung()
    muc["trang_thai_link"] = "song"  # không thuộc ok/chet/khong_ro
    with thu_muc_tam() as tam:
        p = viet_yaml_soi({"bo_soi": muc}, tam)
        with pytest.raises(ValueError, match="trang_thai_link"):
            load_registry(p)


def test_nhan_loai_la():
    muc = muc_dung()
    muc["nhan"] = ["class", "bounding_boxes"]
    with thu_muc_tam() as tam:
        p = viet_yaml_soi({"bo_soi": muc}, tam)
        with pytest.raises(ValueError, match="nhan"):
            load_registry(p)
