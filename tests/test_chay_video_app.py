"""Kiểm chứng đầu ra video và NPZ của demo với pipeline giả."""

import shutil

import cv2
import numpy as np
import pytest

from fitcoach.video.io import _thu_muc_tam_ascii, iter_frames, video_info
from scripts.pose import chay_video_app as demo


def _tao_video(duong):
    thu_tam = _thu_muc_tam_ascii()
    try:
        ban_tam = thu_tam / "input.mp4"
        bo_ghi = cv2.VideoWriter(str(ban_tam), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 120))
        try:
            assert bo_ghi.isOpened()
            for i in range(5):
                bo_ghi.write(np.full((120, 160, 3), 30 + 25 * i, dtype=np.uint8))
        finally:
            bo_ghi.release()
        shutil.copyfile(ban_tam, duong)
    finally:
        shutil.rmtree(thu_tam)


class PipelineGia:
    def process_video(self, path, target_fps=None, max_side=None):
        for khung in iter_frames(path, target_fps=target_fps, max_side=max_side):
            if khung.index == 2:
                yield khung, {"keypoints": None, "box": None}
                continue
            khop = np.zeros((17, 3), dtype=np.float32)
            khop[0] = (30, 40, 0.7)
            khop[1] = (35, 42, 0.2)
            yield khung, {"keypoints": khop, "box": np.array([10, 15, 120, 110])}


@pytest.fixture
def video(tmp_path, monkeypatch):
    duong = tmp_path / "Buổi tập.mp4"
    _tao_video(duong)

    def tao_pipeline_gia(device):
        assert device == "cpu"
        return PipelineGia(), {
            "ten_pose": "N1",
            "ten_detector": "run2c",
            "tau": 0.25,
            "pose_sha256": "a" * 64,
            "det_sha256": "b" * 64,
        }

    monkeypatch.setattr(demo, "tao_pipeline_app", tao_pipeline_gia)
    return duong


def test_demo_video_va_npz(video, tmp_path, capsys):
    thu_ra = tmp_path / "Kết quả có dấu"
    assert demo.main(["--video", str(video), "--out-dir", str(thu_ra), "--device", "cpu"]) == 0
    assert sorted(p.suffix for p in thu_ra.iterdir()) == [".mp4", ".npz"]
    file_video = next(thu_ra.glob("*_pose.mp4"))
    file_npz = next(thu_ra.glob("*_kps.npz"))
    assert file_video.name.isascii()
    assert file_npz.name.isascii()
    assert video_info(file_video)["fps"] == pytest.approx(20)
    assert len(list(iter_frames(file_video))) == 5

    with np.load(file_npz, allow_pickle=False) as du_lieu:
        assert set(du_lieu.files) == {
            "kps17", "raw33", "timestamps_ms", "detected", "fps", "model_name",
            "mediapipe_version", "frame_start", "frame_end", "rotate", "pose_sha256",
            "det_sha256", "tau", "chuan_hoa_conf", "boxes",
        }
        assert du_lieu["kps17"].shape == (5, 17, 3)
        np.testing.assert_allclose(du_lieu["kps17"][0, 0], [30, 40, 0.7])
        np.testing.assert_array_equal(du_lieu["kps17"][2], 0)
        assert du_lieu["raw33"].shape == (5, 0, 4)
        assert du_lieu["boxes"].shape == (5, 4)
        assert np.isnan(du_lieu["boxes"][2]).all()
        np.testing.assert_array_equal(du_lieu["boxes"][0], [10, 15, 120, 110])
        np.testing.assert_array_equal(du_lieu["detected"], [True, True, False, True, True])
        np.testing.assert_array_equal(du_lieu["timestamps_ms"], [0, 50, 100, 150, 200])
        assert float(du_lieu["fps"]) == 20
        assert du_lieu["model_name"].item() == "fitcoach:N1+run2c"
        assert du_lieu["mediapipe_version"].item() == ""
        assert du_lieu["pose_sha256"].item() == "a" * 64
        assert du_lieu["det_sha256"].item() == "b" * 64
        assert float(du_lieu["tau"]) == 0.25

    thong_bao = capsys.readouterr().out
    assert "5 khung" in thong_bao and "80.0%" in thong_bao and "ms/khung" in thong_bao
    assert str(file_video) in thong_bao and str(file_npz) in thong_bao


def test_demo_chi_npz_lay_mau(video, tmp_path):
    thu_ra = tmp_path / "npz"
    assert demo.main([
        "--video", str(video), "--out-dir", str(thu_ra), "--device", "cpu",
        "--target-fps", "10", "--max-side", "80", "--khong-ve",
    ]) == 0
    assert [p.suffix for p in thu_ra.iterdir()] == [".npz"]
    with np.load(next(thu_ra.glob("*_kps.npz")), allow_pickle=False) as du_lieu:
        np.testing.assert_array_equal(du_lieu["timestamps_ms"], [0, 100, 200])
        assert float(du_lieu["fps"]) == 10
        assert du_lieu["raw33"].shape == (3, 0, 4)
