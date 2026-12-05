"""Test trích keypoint (A02) — KHÔNG cần MediaPipe thật / model thật.

- Backend: ``run_clip`` với landmarker GIẢ (khung có/không người), timestamp
  đúng công thức ``i * 1000 / fps``, kps17 ở toạ độ pixel, mỗi clip một
  landmarker mới (đếm qua factory), landmarker được đóng.
- Script: ``ten_an_toan`` an toàn + đơn ánh; ``luu_npz``/``doc_npz`` vòng tròn
  (``with np.load``); ``main`` bỏ qua clip đã có (không gọi run_clip lần 2) và
  ghi thống kê json — dùng manifest + video giả trong tmp_path với
  ``FITCOACH_DATA`` trỏ vào tmp_path (cô lập hoàn toàn).

Các test monkeypatch ``run_clip``/``tai_model`` ở mức module script — không
đụng mạng, không tải model.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import fitcoach.pose.mediapipe_backend as mpb

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import extract_keypoints as ek  # noqa: E402


# ----------------------------------------------------- giả lập MediaPipe ----


class _DiemGia:
    """Landmark giả: x, y chuẩn hoá + visibility."""

    def __init__(self, x: float, y: float, z: float = 0.01, visibility: float = 0.9):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


class _KetQuaGia:
    def __init__(self, co_nguoi: bool):
        # đúng cấu trúc API thật: pose_landmarks = danh sách NGƯỜI, mỗi người
        # là danh sách 33 landmark (run_clip lấy người đầu tiên)
        self.pose_landmarks = (
            [[_DiemGia(0.5, 0.5) for _ in range(33)]] if co_nguoi else []
        )


class _LandmarkerGia:
    """Landmarker giả: trả kết quả theo danh sách cho trước, ghi lại timestamp."""

    def __init__(self, co_nguoi_theo_khung: list[bool]):
        self.co_nguoi_theo_khung = list(co_nguoi_theo_khung)
        self.ts_nhan: list[int] = []
        self.da_dong = False

    def detect_for_video(self, anh_mp, ts: int) -> _KetQuaGia:
        self.ts_nhan.append(ts)
        i = len(self.ts_nhan) - 1
        co = self.co_nguoi_theo_khung[i] if i < len(self.co_nguoi_theo_khung) else False
        return _KetQuaGia(co)

    def close(self) -> None:
        self.da_dong = True


def _tao_video_gia(duong: Path, T: int = 5, rong: int = 320, cao: int = 240) -> None:
    duong.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(duong), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (rong, cao))
    assert writer.isOpened()
    for i in range(T):
        writer.write(np.full((cao, rong, 3), i * 20, dtype=np.uint8))
    writer.release()


def _khung_gia(T: int = 4, rong: int = 320, cao: int = 240) -> list[np.ndarray]:
    return [np.full((cao, rong, 3), i * 10, dtype=np.uint8) for i in range(T)]


# ------------------------------------------------------------ backend ----


def test_run_clip_timestamp_dung_cong_thuc():
    """timestamps_ms[i] = i * 1000 / fps (KINH_NGHIEM A2) — fps=25 → i*40 đúng tuyệt đối."""
    kq = mpb.run_clip(_khung_gia(5), fps=25.0, tao_landmarker=lambda: _LandmarkerGia([True] * 5))
    assert kq["timestamps_ms"] == pytest.approx([0.0, 40.0, 80.0, 120.0, 160.0])
    # timestamp int truyền vào MediaPipe tăng ngặt
    ts_int = kq["timestamps_ms"].astype(int)
    assert np.all(np.diff(ts_int) > 0)


def test_run_clip_kps17_pixel_va_detected():
    """kps17 toạ độ pixel (x=0.5, y=0.5 trên khung 320x240 → 160, 120); detected đúng."""
    khung = _khung_gia(4)
    kq = mpb.run_clip(
        khung, fps=25.0, tao_landmarker=lambda: _LandmarkerGia([True, True, False, True])
    )
    assert kq["kps17"].shape == (4, 17, 3)
    assert kq["raw33"].shape == (4, 33, 4)
    assert kq["detected"].tolist() == [True, True, False, True]
    # khung có người: nose (slot 0 ← MP landmark 0) = (0.5*320, 0.5*240)
    assert kq["kps17"][0, 0, 0] == pytest.approx(160.0)
    assert kq["kps17"][0, 0, 1] == pytest.approx(120.0)
    assert kq["kps17"][0, 0, 2] == pytest.approx(0.9)  # visibility giữ vào conf
    # khung không người → hàng 0
    assert np.all(kq["kps17"][2] == 0.0)
    assert np.all(kq["raw33"][2] == 0.0)
    # raw33: (x, y, z, visibility) chuẩn hoá
    assert kq["raw33"][0, 0, 0] == pytest.approx(0.5)
    assert kq["raw33"][0, 0, 3] == pytest.approx(0.9)


def test_run_clip_moi_clip_mot_landmarker_va_dong():
    """MỖI CLIP MỘT LANDMARKER MỚI (KINH_NGHIEM A2) + landmarker được đóng."""
    cac_landmarker = []

    def tao():
        lm = _LandmarkerGia([True] * 3)
        cac_landmarker.append(lm)
        return lm

    khung = _khung_gia(3)
    mpb.run_clip(khung, fps=25.0, tao_landmarker=tao)
    mpb.run_clip(khung, fps=25.0, tao_landmarker=tao)
    assert len(cac_landmarker) == 2  # 2 clip → 2 landmarker mới
    assert all(lm.da_dong for lm in cac_landmarker)  # đều được đóng


def test_run_clip_ts_tang_dan_va_loi_dau_vao():
    """Timestamp tăng đơn điệu; fps <= 0 / clip rỗng / khung sai shape → ValueError."""
    kq = mpb.run_clip(_khung_gia(3), fps=24.0, tao_landmarker=lambda: _LandmarkerGia([True] * 3))
    ts = kq["timestamps_ms"]
    assert np.all(np.diff(ts) > 0)  # tăng đơn điệu (24 fps: 0, 41.67, 83.33)
    with pytest.raises(ValueError):
        mpb.run_clip(_khung_gia(3), fps=0, tao_landmarker=lambda: _LandmarkerGia([]))
    with pytest.raises(ValueError):
        mpb.run_clip([], fps=25.0, tao_landmarker=lambda: _LandmarkerGia([]))
    with pytest.raises(ValueError):
        mpb.run_clip([np.zeros((240, 320))], fps=25.0, tao_landmarker=lambda: _LandmarkerGia([]))


def test_ten_an_toan():
    """ten_an_toan: ký tự lạ → '_'; đơn ánh trên tập tên đã an toàn."""
    assert (
        mpb.ten_an_toan("ucf101:v_BodyWeightSquats_g01_c01")
        == "ucf101_v_BodyWeightSquats_g01_c01"
    )
    assert mpb.ten_an_toan('a/b\\c:d*e?"f<>g|h') == "a_b_c_d_e__f__g_h"
    # đơn ánh (idempotent): áp 2 lần = áp 1 lần
    for x in ["ucf101:v_A_g01_c01", "thứ có dấu", "ok_name-1.2", "", "///"]:
        assert mpb.ten_an_toan(mpb.ten_an_toan(x)) == mpb.ten_an_toan(x)


# ------------------------------------------------------------- script ----


def _tao_manifest(duong: Path, cac_clip: list[dict]) -> None:
    duong.parent.mkdir(parents=True, exist_ok=True)
    with open(duong, "w", encoding="utf-8", newline="") as f:
        truong = [
            "clip_id", "source", "label", "variant", "group", "path", "fps",
            "n_frames", "width", "height", "has_keypoints", "official_split",
            "frame_start", "frame_end",  # D05 — thiếu/"" = trích cả video
        ]
        writer = csv.DictWriter(f, fieldnames=truong)
        writer.writeheader()
        for dong in cac_clip:
            writer.writerow({**{c: "" for c in truong}, **dong})


def _gia_run_clip(kq_theo_luot: dict[int, dict]):
    """run_clip giả: trả kết quả theo lượt gọi, ĐỌC HẾT iterator khung."""

    def run_clip_gia(frames_iter, fps, **kw):
        khung = list(frames_iter)  # phải đọc hết iterator (iter_frames thật)
        T = len(khung)
        kq = kq_theo_luot[len(khung)]  # phân biệt clip qua số khung
        return {
            "kps17": np.full((T, 17, 3), kq["gia_tri"], dtype=np.float32),
            "raw33": np.zeros((T, 33, 4), dtype=np.float32),
            "timestamps_ms": np.arange(T, dtype=np.float32) * 1000.0 / fps,
            "detected": np.ones(T, dtype=bool),
        }

    return run_clip_gia


def test_luu_doc_npz_vong_tron(tmp_path: Path):
    """luu_npz → doc_npz: mảng giữ nguyên, metadata model/version dạng chuỗi."""
    kq = {
        "kps17": np.arange(17 * 3, dtype=np.float32).reshape(1, 17, 3),
        "raw33": np.zeros((1, 33, 4), dtype=np.float32),
        "timestamps_ms": np.array([0.0, 40.0], dtype=np.float32),
        "detected": np.array([True, False]),
    }
    duong = tmp_path / "clip.npz"
    ek.luu_npz(duong, kq, fps=25.0)
    du_lieu = ek.doc_npz(duong)
    assert np.array_equal(du_lieu["kps17"], kq["kps17"])
    assert du_lieu["detected"].tolist() == [True, False]
    assert float(du_lieu["fps"]) == pytest.approx(25.0)
    assert str(du_lieu["model_name"]) == mpb.MODEL_NAME
    assert isinstance(str(du_lieu["mediapipe_version"]), str)


def test_main_ban_ghi_day_du_va_bo_qua_lan_2(tmp_path: Path, monkeypatch):
    """Lần 1: trích đủ (run_clip giả), npz đúng công thức timestamp, stats json đúng.
    Lần 2: mọi clip đã có → KHÔNG gọi run_clip, stats tính lại từ cache."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    video1 = tmp_path / "raw" / "ucf101" / "v_A_g01_c01.mp4"
    video2 = tmp_path / "raw" / "ucf101" / "v_B_g02_c01.mp4"
    _tao_video_gia(video1, T=5)
    _tao_video_gia(video2, T=3)
    manifest = tmp_path / "manifests" / "test.csv"
    _tao_manifest(
        manifest,
        [
            {"clip_id": "ucf101:v_A_g01_c01", "label": "squat",
             "path": "raw/ucf101/v_A_g01_c01.mp4", "fps": "25.0"},
            {"clip_id": "ucf101:v_B_g02_c01", "label": "pushup",
             "path": "raw/ucf101/v_B_g02_c01.mp4", "fps": "25.0"},
        ],
    )
    stats = tmp_path / "reports" / "data" / "stats_test.json"

    # 2 clip khác số khung (5, 3) → run_clip giả phân biệt qua số khung
    run_clip_gia = _gia_run_clip(
        {5: {"gia_tri": 7.0}, 3: {"gia_tri": 9.0}}
    )
    monkeypatch.setattr(ek, "run_clip", run_clip_gia)
    monkeypatch.setattr(
        ek, "tai_model", lambda **kw: tmp_path / "models" / "fake.task"
    )  # no-op — run_clip giả không cần model thật

    ma1 = ek.main(
        ["--manifest", str(manifest), "--out-name", "kps_test", "--stats-file", str(stats)]
    )
    assert ma1 == 0

    thu_muc = tmp_path / "cache" / "kps_test"
    f1 = thu_muc / "ucf101_v_A_g01_c01.npz"
    f2 = thu_muc / "ucf101_v_B_g02_c01.npz"
    assert f1.exists() and f2.exists()
    d1 = ek.doc_npz(f1)
    assert d1["kps17"].shape == (5, 17, 3)
    assert d1["kps17"][0, 0, 0] == pytest.approx(7.0)
    assert d1["timestamps_ms"] == pytest.approx([0.0, 40.0, 80.0, 120.0, 160.0])  # i*1000/fps
    d2 = ek.doc_npz(f2)
    assert d2["kps17"].shape == (3, 17, 3)
    assert d2["kps17"][0, 0, 0] == pytest.approx(9.0)
    assert str(d1["model_name"]) == mpb.MODEL_NAME

    thong_ke = json.loads(stats.read_text(encoding="utf-8"))
    assert thong_ke["so_clip_manifest"] == 2
    assert thong_ke["so_clip_co_cache"] == 2
    assert thong_ke["so_clip_thieu_cache"] == 0
    assert thong_ke["theo_lop"]["squat"]["so_khung"] == 5
    assert thong_ke["theo_lop"]["squat"]["ty_le_khung_co_nguoi"] == 1.0
    assert thong_ke["theo_lop"]["pushup"]["so_khung"] == 3
    assert thong_ke["fps_trich"] is not None and thong_ke["fps_trich"] > 0
    assert thong_ke["tong_khung_da_trich"] == 8  # iter_frames thật đọc đủ 5 + 3 khung

    # ---- lần 2: mọi clip đã có → run_clip KHÔNG được gọi
    def run_clip_cam(frames_iter, fps, **kw):
        raise AssertionError("đã có cache mà vẫn gọi run_clip")

    monkeypatch.setattr(ek, "run_clip", run_clip_cam)
    ma2 = ek.main(
        ["--manifest", str(manifest), "--out-name", "kps_test", "--stats-file", str(stats)]
    )
    assert ma2 == 0
    thong_ke2 = json.loads(stats.read_text(encoding="utf-8"))
    assert thong_ke2["so_clip_co_cache"] == 2
    assert thong_ke2["fps_trich"] is None  # lần chạy này không trích gì mới


def test_main_clip_id_va_cham_ten(tmp_path: Path, monkeypatch):
    """Hai clip_id khác nhau an toàn hoá thành cùng tên npz → chặn sớm (ValueError)."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    v1 = tmp_path / "raw" / "a.avi"
    v2 = tmp_path / "raw" / "b.avi"
    _tao_video_gia(v1, T=2)
    _tao_video_gia(v2, T=2)
    manifest = tmp_path / "manifests" / "test.csv"
    _tao_manifest(
        manifest,
        [
            {"clip_id": "x:1", "label": "squat", "path": "raw/a.avi", "fps": "25.0"},
            {"clip_id": "x_1", "label": "pushup", "path": "raw/b.avi", "fps": "25.0"},
        ],
    )
    stats = tmp_path / "stats.json"
    monkeypatch.setattr(ek, "run_clip", _gia_run_clip({2: {"gia_tri": 1.0}}))
    with pytest.raises(ValueError):
        ek.main(
            ["--manifest", str(manifest), "--out-name", "kps_test", "--stats-file", str(stats)]
        )


def test_main_manifest_loi(tmp_path: Path, monkeypatch):
    """Manifest không tồn tại / thiếu cột bắt buộc → lỗi rõ ràng."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        ek.main(
            ["--manifest", str(tmp_path / "khong_co.csv"), "--stats-file", str(tmp_path / "s.json")]
        )
    manifest_sai = tmp_path / "manifests" / "sai.csv"
    manifest_sai.parent.mkdir(parents=True, exist_ok=True)
    manifest_sai.write_text("clip_id,label\nx,squat\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ek.main(["--manifest", str(manifest_sai), "--stats-file", str(tmp_path / "s.json")])


# ------------------------------------------- khoảng khung (D05 — phản hồi checker) ----


def test_khoang_khung_doc_dung_va_tolerant():
    """(0,0) / thiếu cột = cả video; giá trị lệch kiểu → ValueError nêu clip_id."""
    assert ek.khoang_khung({"clip_id": "a", "frame_start": "1882", "frame_end": "2462"}) == (
        1882,
        2462,
    )
    assert ek.khoang_khung({"clip_id": "a", "frame_start": "", "frame_end": ""}) == (0, 0)
    assert ek.khoang_khung({"clip_id": "a"}) == (0, 0)  # manifest cũ không có cột
    with pytest.raises(ValueError, match="a"):
        ek.khoang_khung({"clip_id": "a", "frame_start": "x", "frame_end": "2"})


def test_main_hai_doan_khac_nhuan_cung_video_tra_khung_khac_nhau(
    tmp_path: Path, monkeypatch
):
    """D05 [nặng]: hai dòng KHÁC nhãn cùng MỘT video, khoảng khung khác nhau
    (hồi quy 0026: jumpingjack [0:2) và plank [2:5)) → run_clip nhận đúng khung
    của từng khoảng, không phải cả video hai lần. run_clip giả trả giá trị theo
    NỘI DUNG từng khung (khung tô màu i*20) để bắt cả lỗi lấy NHẦM VỊ TRÍ khi
    số khung vẫn đúng (leader lần 3 mục 4)."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    video = tmp_path / "raw" / "qevd" / "0026.mp4"
    _tao_video_gia(video, T=5)  # 5 khung: khung i tô màu i*20

    def run_clip_theo_noi_dung(frames_iter, fps, **kw):
        khung = list(frames_iter)
        # main truyền sẵn f.image (ndarray) — khung giả tô màu i*20
        gia_tri = [float(k[0, 0, 0]) for k in khung]
        T = len(khung)
        return {
            "kps17": np.asarray(
                [np.full((17, 3), g, dtype=np.float32) for g in gia_tri]
            ),
            "raw33": np.zeros((T, 33, 4), dtype=np.float32),
            "timestamps_ms": np.arange(T, dtype=np.float32) * 1000.0 / fps,
            "detected": np.ones(T, dtype=bool),
        }

    manifest = tmp_path / "manifests" / "qevd.csv"
    _tao_manifest(
        manifest,
        [
            {
                "clip_id": "qualcomm_fitcoach_qevd:0026:0-2",
                "label": "jumpingjack",
                "path": "raw/qevd/0026.mp4",
                "fps": "25.0",
                "frame_start": "0",
                "frame_end": "2",
            },
            {
                "clip_id": "qualcomm_fitcoach_qevd:0026:2-5",
                "label": "plank",
                "path": "raw/qevd/0026.mp4",
                "fps": "25.0",
                "frame_start": "2",
                "frame_end": "5",
            },
        ],
    )
    stats = tmp_path / "stats.json"
    monkeypatch.setattr(ek, "run_clip", run_clip_theo_noi_dung)
    monkeypatch.setattr(ek, "tai_model", lambda **kw: tmp_path / "models" / "fake.task")

    assert ek.main(
        ["--manifest", str(manifest), "--out-name", "kps_cat", "--stats-file", str(stats)]
    ) == 0

    thu_muc = tmp_path / "cache" / "kps_cat"
    d1 = ek.doc_npz(thu_muc / "qualcomm_fitcoach_qevd_0026_0-2.npz")
    d2 = ek.doc_npz(thu_muc / "qualcomm_fitcoach_qevd_0026_2-5.npz")
    # mỗi đoạn nhận ĐÚNG số khung của khoảng đó
    assert d1["kps17"].shape == (2, 17, 3)
    assert d2["kps17"].shape == (3, 17, 3)
    # và đúng VỊ TRÍ khung: đoạn 1 = khung 0,1 (màu ≈0,20); đoạn 2 = khung 2,3,4
    # (màu ≈40,60,80) — lấy nhầm 3 khung đầu video sẽ ra màu ≈[0,20,40] ≠ [40,60,80].
    # MJPG nén hụt nên tol ±5; sai vị trí lệch ≥ 40 vẫn bị bắt.
    assert d1["kps17"][:, 0, 0].tolist() == pytest.approx([0.0, 20.0], abs=5.0)
    assert d2["kps17"][:, 0, 0].tolist() == pytest.approx([40.0, 60.0, 80.0], abs=5.0)
    thong_ke = json.loads(stats.read_text(encoding="utf-8"))
    assert thong_ke["tong_khung_da_trich"] == 5  # 2 + 3, không phải 5 + 5 (cả video)


# ------------------------------ cache theo khoảng khung (leader sửa D05 sau BLOCKED) ----


def _kq_gia(T: int) -> dict:
    return {
        "kps17": np.zeros((T, 17, 3), dtype=np.float32),
        "raw33": np.zeros((T, 33, 4), dtype=np.float32),
        "timestamps_ms": np.arange(T, dtype=np.float32) * 40.0,
        "detected": np.ones(T, dtype=bool),
    }


def _luu_cache_cu_khong_khoang(duong: Path, T: int) -> None:
    """Mô phỏng cache trước D05: không có frame_start/frame_end, trích nguyên buổi."""
    kq = _kq_gia(T)
    np.savez_compressed(
        duong,
        kps17=kq["kps17"],
        raw33=kq["raw33"],
        timestamps_ms=kq["timestamps_ms"],
        detected=kq["detected"],
        fps=np.asarray(25.0, dtype=np.float32),
    )


def test_cache_dung_duoc_theo_khoang(tmp_path: Path):
    """Cache chỉ dùng lại khi khoảng trong npz khớp dòng manifest."""
    dong_doan = {"clip_id": "q:0026:1882-2462", "frame_start": "1882", "frame_end": "2462"}
    dong_ca = {"clip_id": "ucf:v1"}
    duong = tmp_path / "c.npz"
    assert not ek.cache_dung_duoc(duong, dong_doan)  # chưa có file

    # cache cũ nguyên buổi (4400 khung, không metadata) → đoạn KHÔNG dùng lại, cả video thì được
    _luu_cache_cu_khong_khoang(duong, 4400)
    assert not ek.cache_dung_duoc(duong, dong_doan)
    assert ek.cache_dung_duoc(duong, dong_ca)

    # cache mới đúng khoảng → dùng lại
    ek.luu_npz(duong, _kq_gia(580), fps=30.0, khoang=(1882, 2462))
    assert ek.cache_dung_duoc(duong, dong_doan)
    assert not ek.cache_dung_duoc(duong, dong_ca)  # cache đoạn không thay cho cả video
    # khoảng khác → trích lại
    assert not ek.cache_dung_duoc(
        duong, {"clip_id": "x", "frame_start": "1882", "frame_end": "2400"}
    )
    # file hỏng → trích lại
    duong.write_bytes(b"khong phai npz")
    assert not ek.cache_dung_duoc(duong, dong_doan)


def test_main_cache_cu_nguyen_buoi_bi_trich_lai(tmp_path: Path, monkeypatch):
    """Hồi quy checker D05 lần 3: cache nguyên buổi mang CÙNG clip_id với một đoạn
    → main phải trích lại đúng khoảng, không bỏ qua cache cũ."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    video = tmp_path / "raw" / "qevd" / "0026.mp4"
    _tao_video_gia(video, T=5)
    manifest = tmp_path / "manifests" / "qevd.csv"
    _tao_manifest(
        manifest,
        [
            {
                "clip_id": "qualcomm_fitcoach_qevd:0026:2-5",
                "label": "plank",
                "path": "raw/qevd/0026.mp4",
                "fps": "25.0",
                "frame_start": "2",
                "frame_end": "5",
            }
        ],
    )
    thu_muc = tmp_path / "cache" / "kps_cat"
    thu_muc.mkdir(parents=True)
    _luu_cache_cu_khong_khoang(thu_muc / "qualcomm_fitcoach_qevd_0026_2-5.npz", 5)

    goi: list[int] = []

    def run_clip_dem(frames_iter, fps, **kw):
        T = len(list(frames_iter))
        goi.append(T)
        return _kq_gia(T)

    monkeypatch.setattr(ek, "run_clip", run_clip_dem)
    monkeypatch.setattr(ek, "tai_model", lambda **kw: tmp_path / "models" / "fake.task")
    stats = tmp_path / "stats.json"
    args = ["--manifest", str(manifest), "--out-name", "kps_cat", "--stats-file", str(stats)]
    assert ek.main(args) == 0
    assert goi == [3]  # trích lại đúng 3 khung của khoảng [2, 5)
    d = ek.doc_npz(thu_muc / "qualcomm_fitcoach_qevd_0026_2-5.npz")
    assert d["detected"].size == 3
    assert (int(d["frame_start"]), int(d["frame_end"])) == (2, 5)

    # chạy lần 2: cache giờ hợp lệ → bỏ qua, không gọi run_clip
    assert ek.main(args) == 0
    assert goi == [3]
