"""Kiểm thử giải mã và cấu hình CLI khi đánh giá Penn cho app."""

import hashlib
import json

import numpy as np
import pytest
import torch

from scripts.pose import eval_penn


class PoseGia(torch.nn.Module):
    input_size = (80, 80)

    def __init__(self):
        super().__init__()
        self.cac_tau = []

    def forward(self, anh):
        return np.ones((1, 17, 3))

    def decode(self, dau_ra, **tham_so):
        self.cac_tau.append(tham_so)
        return dau_ra


class DetectorGia:
    def detect(self, anh):
        return [[10, 10, 90, 90, 1]]


@pytest.fixture
def penn_gia(tmp_path, monkeypatch):
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    monkeypatch.setattr(eval_penn, "REPO_ROOT", tmp_path)
    manifest = tmp_path / "manifests/penn_action.csv"
    manifest.parent.mkdir()
    manifest.write_text("clip_id,label,fps,official_split\npenn:0001,squat,30,test\n", encoding="utf-8")
    monkeypatch.setattr(eval_penn, "doc_anh_unicode", lambda _: np.zeros((100, 100, 3), dtype=np.uint8))
    monkeypatch.setattr(eval_penn.e0, "gt_coco17_cho_chuoi", lambda _: {
        "gt17": np.full((1, 17, 3), [50., 50., 1.]),
        "bbox": np.array([[10, 10, 90, 90]]),
        "frames": [tmp_path / "khung.jpg"],
    })
    model = PoseGia()
    monkeypatch.setattr(eval_penn, "nap_model", lambda ckpt: (model, hashlib.sha256(ckpt.read_bytes()).hexdigest()))
    monkeypatch.setattr(eval_penn.PersonDetector, "load", lambda ckpt, device: DetectorGia())
    return model


def tao_ckpt_gia(path, noi_dung=b"trong so gia"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(noi_dung)
    return hashlib.sha256(noi_dung).hexdigest()


@pytest.mark.parametrize("hop", ["gt", "detector"])
def test_cli_truyen_tau_den_decode(penn_gia, tmp_path, hop):
    ckpt = tmp_path / "pose.pth"
    tao_ckpt_gia(ckpt)

    eval_penn.main(["--ckpt", str(ckpt), "--hop", hop, "--tau", "0.25", "--ten", "N1_thu", "--device", "cpu"])

    assert penn_gia.cac_tau == [{"tau": 0.25}]  # không --app: không chuẩn hoá conf
    out = tmp_path / "reports/results" / f"N1_thu_penn_{hop}.json"
    assert json.loads(out.read_text(encoding="utf-8"))["tau"] == 0.25


@pytest.mark.parametrize(
    ("co", "ten"), [([], "E1_h2_local_penn_gt.json"), (["--max-seq", "1"], "_E1_h2_local_penn_gt_smoke.json")],
)
def test_cli_mac_dinh_giu_argmax_va_ten_cu(penn_gia, tmp_path, co, ten):
    tao_ckpt_gia(tmp_path / "runs/e1_h2_mnv3_simcc/best.pth")

    eval_penn.main(["--device", "cpu", *co])

    assert penn_gia.cac_tau == [{}]
    out = tmp_path / "reports/results" / ten
    assert json.loads(out.read_text(encoding="utf-8"))["tau"] is None


@pytest.mark.parametrize("co", [["--ckpt", "pose.pth"], ["--tau", "0.25"]])
def test_cli_app_tu_choi_co_xung_dot(co, capsys):
    with pytest.raises(SystemExit) as loi:
        eval_penn.main(["--app", *co])

    assert loi.value.code == 2
    assert "không dùng cùng" in capsys.readouterr().err


@pytest.fixture
def pose_app_gia(penn_gia, tmp_path, monkeypatch):
    pose_ckpt = tmp_path / "models/pose/p13/N1_b4000_p0_s0/last.pth"
    pose_sha256 = tao_ckpt_gia(pose_ckpt)
    monkeypatch.setitem(eval_penn.POSE_APP, "sha256", pose_sha256)
    return pose_ckpt, pose_sha256


def test_cli_app_dung_ckpt_khoa_va_ten_n1(penn_gia, pose_app_gia, tmp_path, monkeypatch):
    pose_ckpt, pose_sha256 = pose_app_gia
    det_ckpt = tmp_path / "models/detector/run2c/best.pth"
    det_sha256 = tao_ckpt_gia(det_ckpt)
    monkeypatch.setitem(eval_penn.DETECTOR_APP, "sha256", det_sha256)

    eval_penn.main(["--app", "--hop", "detector", "--device", "cpu"])

    out = tmp_path / "reports/results/N1_app_penn_detector.json"
    kq = json.loads(out.read_text(encoding="utf-8"))
    assert kq["ckpt"] == str(pose_ckpt)
    assert kq["ckpt_sha256"] == pose_sha256
    assert kq["det_ckpt"] == str(det_ckpt)
    assert kq["det_ckpt_sha256"] == det_sha256
    assert kq["tau"] == 0.25
    assert kq["chuan_hoa_conf"] is True
    assert penn_gia.cac_tau == [{"tau": 0.25, "chuan_hoa_conf": True}]

    det_ckpt.write_bytes(b"checkpoint khac")
    with pytest.raises(ValueError, match="SHA-256"):
        eval_penn.main(["--app", "--hop", "detector", "--device", "cpu"])


def test_cli_app_gt_khong_can_checkpoint_detector(pose_app_gia, tmp_path):
    eval_penn.main(["--app", "--device", "cpu"])

    out = tmp_path / "reports/results/N1_app_penn_gt.json"
    kq = json.loads(out.read_text(encoding="utf-8"))
    assert kq["det_ckpt"] is None


def test_cli_app_chap_nhan_checkpoint_detector_rieng(pose_app_gia, tmp_path):
    det_ckpt = tmp_path / "detector_rieng.pth"
    det_sha256 = tao_ckpt_gia(det_ckpt)

    eval_penn.main(["--app", "--hop", "detector", "--det-ckpt", str(det_ckpt), "--device", "cpu"])

    out = tmp_path / "reports/results/N1_app_penn_detector.json"
    kq = json.loads(out.read_text(encoding="utf-8"))
    assert kq["det_ckpt"] == str(det_ckpt)
    assert kq["det_ckpt_sha256"] == det_sha256
