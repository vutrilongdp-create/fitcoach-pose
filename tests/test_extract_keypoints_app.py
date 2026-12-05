"""Kiểm tra cache P14 bằng pipeline và khung hình giả lập."""

import builtins
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.seq import extract_keypoints as trich


class _PipelineGia:
    def __init__(self):
        self.thoi_diem = []

    def reset(self):
        self.thoi_diem.append([])

    def process(self, anh, t):
        self.thoi_diem[-1].append(t)
        if len(self.thoi_diem[-1]) == 2:
            return {"keypoints": None, "box": None}
        khop = np.tile((12.0, 24.0, 0.3), (17, 1))
        khop[0, 2] = 0.2
        return {"keypoints": khop, "box": np.array([4, 8, 16, 28])}


def _tao_manifest(tmp_path):
    manifest = tmp_path / "test.csv"
    manifest.write_text(
        "clip_id,label,path,fps,frame_start,frame_end\n"
        "clip1,squat,gia.mp4,30,,\n"
        "clip2,squat,gia.mp4,30,1,3\n",
        encoding="utf-8",
    )
    return manifest


def _doc_thong_ke(tmp_path, ten):
    duong = tmp_path / "reports" / "data" / f"{ten}_ucf101.json"
    return json.loads(duong.read_text(encoding="utf-8"))


def test_fitcoach_tai_mot_lan_reset_tung_clip_va_luu_du_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    monkeypatch.setattr(trich, "REPO_GOC", tmp_path)
    anh = np.zeros((24, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(trich, "iter_frames", lambda _: iter([SimpleNamespace(image=anh)] * 3))
    manifest = _tao_manifest(tmp_path)
    pipeline = _PipelineGia()
    thiet_bi_da_goi = []

    def tao_gia(device):
        thiet_bi_da_goi.append(device)
        return pipeline, {
            "ten_pose": "N1", "ten_detector": "run2c", "pose_sha256": "a" * 64,
            "det_sha256": "b" * 64, "tau": 0.25,
        }

    def khong_goi_mediapipe(*args, **kwargs):
        pytest.fail("Backend FitCoach đã gọi MediaPipe")

    import_goc = builtins.__import__

    def chan_import_mediapipe(ten, *args, **kwargs):
        if ten.split(".")[0] == "mediapipe":
            pytest.fail("Backend FitCoach đã import MediaPipe")
        return import_goc(ten, *args, **kwargs)

    monkeypatch.setattr(trich, "tao_pipeline_app", tao_gia)
    monkeypatch.setattr(trich, "tai_model", khong_goi_mediapipe)
    monkeypatch.setattr(trich, "run_clip", khong_goi_mediapipe)
    monkeypatch.setattr(trich, "mediapipe_version", khong_goi_mediapipe)
    monkeypatch.setattr(builtins, "__import__", chan_import_mediapipe)

    args = ["--manifest", str(manifest), "--backend", "fitcoach", "--device", "cpu"]
    assert trich.main(args) == 0
    assert thiet_bi_da_goi == ["cpu"]
    assert pipeline.thoi_diem == [[0.0, 1 / 30, 2 / 30], [0.0, 1 / 30]]
    thu_muc = tmp_path / "cache" / "kps_fitcoach_n1"
    du_lieu = trich.doc_npz(thu_muc / "clip1.npz")
    assert set(du_lieu) == {
        "kps17", "raw33", "timestamps_ms", "detected", "fps", "model_name",
        "mediapipe_version", "frame_start", "frame_end", "rotate", "pose_sha256",
        "det_sha256", "tau", "chuan_hoa_conf", "boxes",
    }
    assert du_lieu["model_name"].item() == "fitcoach:N1+run2c"
    assert du_lieu["mediapipe_version"].item() == ""
    assert du_lieu["pose_sha256"].item() == "a" * 64
    assert du_lieu["det_sha256"].item() == "b" * 64
    assert du_lieu["tau"].item() == 0.25
    assert du_lieu["fps"].item() == 30
    assert du_lieu["raw33"].shape == (3, 0, 4)
    assert du_lieu["kps17"].shape == (3, 17, 3)
    assert du_lieu["detected"].tolist() == [True, False, True]
    np.testing.assert_allclose(du_lieu["timestamps_ms"], np.arange(3) * 1000 / 30)
    np.testing.assert_array_equal(du_lieu["kps17"][1], 0)
    np.testing.assert_array_equal(du_lieu["boxes"][0], [4, 8, 16, 28])
    assert du_lieu["boxes"].shape == (3, 4)
    assert np.isnan(du_lieu["boxes"][1]).all()
    du_lieu_doan = trich.doc_npz(thu_muc / "clip2.npz")
    assert (du_lieu_doan["frame_start"].item(), du_lieu_doan["frame_end"].item()) == (1, 3)
    thong_ke = _doc_thong_ke(tmp_path, "kps_fitcoach_n1")["theo_lop"]["squat"]
    assert thong_ke["khung_co_nguoi"] == 3
    assert thong_ke["ty_le_khop_conf_duoi_0_3"] == round(1 / 17, 6)

    assert trich.main(args) == 0
    assert thiet_bi_da_goi == ["cpu"]
    assert len(pipeline.thoi_diem) == 2


def test_mediapipe_giu_schema_va_tinh_conf_chi_tren_khung_co_nguoi(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    monkeypatch.setattr(trich, "REPO_GOC", tmp_path)
    monkeypatch.setattr(trich, "iter_frames", lambda _: iter(()))
    monkeypatch.setattr(trich, "tai_model", lambda: None)
    monkeypatch.setattr(trich, "mediapipe_version", lambda: "gia")
    khop = np.zeros((2, 17, 3), dtype=np.float32)
    khop[0, :15, 2] = 0.8
    monkeypatch.setattr(trich, "run_clip", lambda *args, **kwargs: {
        "kps17": khop, "raw33": np.zeros((2, 33, 4)),
        "timestamps_ms": np.arange(2) * 1000 / 30, "detected": [True, False],
    })
    manifest = _tao_manifest(tmp_path)
    assert trich.main(["--manifest", str(manifest)]) == 0
    du_lieu = trich.doc_npz(tmp_path / "cache" / "kps_mediapipe" / "clip1.npz")
    assert set(du_lieu) == {
        "kps17", "raw33", "timestamps_ms", "detected", "fps", "model_name",
        "mediapipe_version", "frame_start", "frame_end", "rotate",
    }
    assert du_lieu["mediapipe_version"].item() == "gia"
    thong_ke = _doc_thong_ke(tmp_path, "kps_mediapipe")["theo_lop"]["squat"]
    assert thong_ke["ty_le_khop_conf_duoi_0_3"] == round(2 / 17, 6)


def test_goc_xoay_va_xoay_anh():
    assert trich.goc_xoay({"clip_id": "a"}) == 0
    assert trich.goc_xoay({"clip_id": "a", "rotate": ""}) == 0
    assert trich.goc_xoay({"clip_id": "a", "rotate": "90"}) == 90
    with pytest.raises(ValueError, match="rotate"):
        trich.goc_xoay({"clip_id": "a", "rotate": "45"})
    anh = np.zeros((2, 3, 3), dtype=np.uint8)
    anh[0, 0] = 255  # góc trên-trái
    xoay = trich.xoay_anh(anh, 90)
    assert xoay.shape == (3, 2, 3)
    assert xoay[0, 1, 0] == 255  # chiều kim đồng hồ: trên-trái → trên-phải
    assert trich.xoay_anh(anh, 0) is anh


def test_main_xoay_khung_truoc_khi_trich_va_cache_theo_goc(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    monkeypatch.setattr(trich, "REPO_GOC", tmp_path)
    anh = np.zeros((24, 32, 3), dtype=np.uint8)  # ngang: cao 24, rộng 32
    monkeypatch.setattr(trich, "iter_frames", lambda _: iter([SimpleNamespace(image=anh)] * 2))
    kich_thuoc = []

    class _Pipe(_PipelineGia):
        def process(self, a, t):
            kich_thuoc.append(a.shape[:2])
            return super().process(a, t)

    pipeline = _Pipe()
    monkeypatch.setattr(trich, "tao_pipeline_app", lambda device: (pipeline, {
        "ten_pose": "N1", "ten_detector": "run2c", "pose_sha256": "a" * 64,
        "det_sha256": "b" * 64, "tau": 0.25,
    }))
    manifest = tmp_path / "m.csv"
    manifest.write_text(
        "clip_id,label,path,fps,frame_start,frame_end,rotate\n"
        "c1,khong_tap,gia.mp4,30,0,2,90\n", encoding="utf-8",
    )
    args = ["--manifest", str(manifest), "--backend", "fitcoach", "--device", "cpu"]
    assert trich.main(args) == 0
    assert kich_thuoc == [(32, 24), (32, 24)]  # đã xoay thành dọc
    file_npz = tmp_path / "cache" / "kps_fitcoach_n1" / "c1.npz"
    assert trich.doc_npz(file_npz)["rotate"].item() == 90
    dong = {"clip_id": "c1", "frame_start": "0", "frame_end": "2"}
    assert trich.cache_dung_duoc(file_npz, {**dong, "rotate": "90"})
    assert not trich.cache_dung_duoc(file_npz, {**dong, "rotate": "0"})  # góc khác → trích lại
