"""Test UCF101 → manifest (task D03): parse_name, MAP_LOP, build_records với video giả."""

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest

from fitcoach import LOP_CHINH
from fitcoach.data.manifest import validate
from fitcoach.data.ucf101 import MAP_LOP, build_records, parse_name


@contextmanager
def thu_muc_tam():
    """Thư mục tạm ghi được, tự dọn dẹp (mẫu test_manifest.py)."""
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
        pytest.skip("Không có thư mục tạm ghi được — bỏ qua test viết video")
    try:
        yield thu_muc
    finally:
        shutil.rmtree(thu_muc, ignore_errors=True)


def viet_video_gia(duong_dan: Path, n_frames: int = 12, fps: float = 10.0) -> None:
    """Tạo video .avi giả bằng cv2.VideoWriter (MJPG); assert đã mở được."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    ghi = cv2.VideoWriter(
        str(duong_dan), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48)
    )
    assert ghi.isOpened(), f"VideoWriter không mở được: {duong_dan}"
    for i in range(n_frames):
        khung = np.full((48, 64, 3), i * 20 % 255, dtype=np.uint8)
        ghi.write(khung)
    ghi.release()


# --- parse_name ----------------------------------------------------------------


def test_parse_name_dung():
    assert parse_name("v_PushUps_g05_c02.avi") == ("PushUps", "ucf101:g05", "c02")
    assert parse_name("v_BodyWeightSquats_g01_c01.avi") == (
        "BodyWeightSquats",
        "ucf101:g01",
        "c01",
    )
    assert parse_name("v_JumpingJack_g12_c24.avi") == (
        "JumpingJack",
        "ucf101:g12",
        "c24",
    )


def test_parse_name_sai_mau():
    for ten in ("v_Xyz.avi", "video_g01_c01.avi", "v_PushUps_g05_c02.mkv",
                "v_PushUps_g05_c02", "random.txt"):
        with pytest.raises(ValueError, match="mẫu"):
            parse_name(ten)


def test_parse_name_chap_nhan_mp4():
    # Tập con trong repo cũ là .mp4 (kiểm ngày 2026-11-18) — đuôi .mp4 phải hợp lệ.
    assert parse_name("v_PushUps_g05_c02.mp4") == ("PushUps", "ucf101:g05", "c02")


# --- MAP_LOP -------------------------------------------------------------------


def test_map_lop_dung_bang():
    # So với tập mong đợi viết tay (KINH_NGHIEM E — test bảng hằng).
    assert MAP_LOP == {
        "BodyWeightSquats": "squat",
        "PushUps": "pushup",
        "JumpingJack": "jumpingjack",
        "Lunges": "lunge",
    }
    assert set(MAP_LOP.values()) <= set(LOP_CHINH)


# --- build_records -------------------------------------------------------------


def test_build_records_video_gia():
    with thu_muc_tam() as tam:
        viet_video_gia(tam / "BodyWeightSquats" / "v_BodyWeightSquats_g01_c01.avi")
        viet_video_gia(tam / "PushUps" / "v_PushUps_g05_c02.avi", n_frames=20, fps=25.0)
        records = build_records(tam)
    assert len(records) == 2
    validate(records)  # không raise
    theo_id = {r.clip_id: r for r in records}
    assert set(theo_id) == {
        "ucf101:v_BodyWeightSquats_g01_c01",
        "ucf101:v_PushUps_g05_c02",
    }
    r1 = theo_id["ucf101:v_BodyWeightSquats_g01_c01"]
    assert r1.label == "squat" and r1.group == "ucf101:g01"
    assert r1.fps == 10.0 and r1.n_frames == 12
    assert r1.width == 64 and r1.height == 48
    assert r1.has_keypoints is False and r1.official_split == ""
    assert r1.path.endswith("BodyWeightSquats/v_BodyWeightSquats_g01_c01.avi")
    assert Path(r1.path).is_absolute()  # ngoài FITCOACH_DATA → path tuyệt đối
    r2 = theo_id["ucf101:v_PushUps_g05_c02"]
    assert r2.label == "pushup" and r2.group == "ucf101:g05"
    assert r2.fps == 25.0 and r2.n_frames == 20


def test_build_records_bo_quot_lop_khac():
    with thu_muc_tam() as tam:
        viet_video_gia(tam / "BodyWeightSquats" / "v_BodyWeightSquats_g01_c01.avi")
        viet_video_gia(tam / "PullUps" / "v_PullUps_g01_c01.avi")  # không thuộc MAP_LOP
        records = build_records(tam)
    assert len(records) == 1
    assert records[0].label == "squat"


def test_build_records_khong_co_lop_nao():
    with thu_muc_tam() as tam:
        (tam / "khong_co_gi").mkdir()
        with pytest.raises(FileNotFoundError, match="thư mục lớp"):
            build_records(tam / "khong_co_gi")


def test_build_records_root_sai():
    with thu_muc_tam() as tam:
        with pytest.raises(FileNotFoundError, match="video_root"):
            build_records(tam / "khong_ton_tai")


def test_build_records_file_hong_bao_loi():
    with thu_muc_tam() as tam:
        hong = tam / "PushUps" / "v_PushUps_g01_c01.avi"
        hong.parent.mkdir(parents=True)
        hong.write_bytes(b"khong phai video")
        with pytest.raises(OSError, match="v_PushUps_g01_c01"):
            build_records(tam)
