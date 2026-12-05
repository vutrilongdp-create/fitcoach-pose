"""Kiểm tra cấu hình app, nạp checkpoint và chuyển nhiệt độ giải mã."""

import hashlib

import numpy as np
import pytest
import torch

from fitcoach.pose import app
from fitcoach.pose.models import PoseModel
from fitcoach.pose.tracker import PosePipeline


@pytest.fixture(scope="module")
def checkpoint_pose(tmp_path_factory):
    thu_muc = tmp_path_factory.mktemp("pose_app")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = PoseModel("H2", pretrained=False)
    return thu_muc, model.state_dict()


@pytest.mark.parametrize("ten, p13", [("best.pth", False), ("last.pth", True)])
def test_nap_pose_model(checkpoint_pose, ten, p13):
    thu_muc, trong_so = checkpoint_pose
    ckpt = thu_muc / ten
    cfg = {"model": {"name": "H2", "num_joints": 17, "input_size": [256, 192], "split_ratio": 2.0}}
    noi_dung = {"model": trong_so, "cfg": cfg}
    if p13:
        cfg.update(ten="N1", du_lieu={}, train={}, p13={"tau": 0.25})
        noi_dung["buoc"] = 4000
    torch.save(noi_dung, ckpt)

    model, sha = app.nap_pose_model(str(ckpt) if p13 else ckpt)

    assert sha == app.sha256_file(ckpt) == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert model.input_size == (256, 192)
    da_nap = model.state_dict()
    assert da_nap.keys() == trong_so.keys()
    for khoa, tensor in trong_so.items():
        assert torch.equal(da_nap[khoa], tensor), khoa


@pytest.fixture
def duong_dan_mac_dinh(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "data_root", lambda: tmp_path)
    duong_dan = [tmp_path / cau_hinh["ckpt"] for cau_hinh in (app.POSE_APP, app.DETECTOR_APP)]
    for ckpt in duong_dan:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
    return duong_dan


@pytest.mark.parametrize("vi_tri, phieu", [(0, "P13"), (1, "P10")])
def test_checkpoint_mac_dinh_thieu_file(duong_dan_mac_dinh, vi_tri, phieu):
    for i, ckpt in enumerate(duong_dan_mac_dinh):
        if i != vi_tri:
            ckpt.write_bytes(b"gia lap")
    with pytest.raises(FileNotFoundError) as loi:
        app.tao_pipeline_app(device="cpu", kiem_tra_sha=False)
    assert str(duong_dan_mac_dinh[vi_tri]) in str(loi.value)
    assert phieu in str(loi.value)


@pytest.mark.parametrize("vi_tri", [0, 1])
def test_checkpoint_mac_dinh_sha_sai(duong_dan_mac_dinh, monkeypatch, vi_tri):
    cau_hinh = (app.POSE_APP, app.DETECTOR_APP)
    for i, ckpt in enumerate(duong_dan_mac_dinh):
        ckpt.write_bytes(b"gia lap")
        if i != vi_tri:
            monkeypatch.setitem(cau_hinh[i], "sha256", app.sha256_file(ckpt))

    with pytest.raises(ValueError) as loi:
        app.tao_pipeline_app(device="cpu")
    ckpt = duong_dan_mac_dinh[vi_tri]
    assert str(ckpt) in str(loi.value)
    assert cau_hinh[vi_tri]["sha256"] in str(loi.value)
    assert app.sha256_file(ckpt) in str(loi.value)


@pytest.mark.parametrize("che_do", ["mac_dinh", "bo_kiem_sha", "ckpt_rieng"])
def test_tao_pipeline_app(duong_dan_mac_dinh, tmp_path, monkeypatch, che_do):
    tuy_chon = {}
    if che_do == "ckpt_rieng":
        pose_ckpt, det_ckpt = tmp_path / "pose_rieng.pth", tmp_path / "det_rieng.pth"
        tuy_chon.update(pose_ckpt=str(pose_ckpt), det_ckpt=det_ckpt, tau=0.4)
    else:
        pose_ckpt, det_ckpt = duong_dan_mac_dinh
    for ckpt in (pose_ckpt, det_ckpt):
        ckpt.write_bytes(ckpt.name.encode("utf-8"))
    if che_do == "mac_dinh":
        monkeypatch.setitem(app.POSE_APP, "sha256", app.sha256_file(pose_ckpt))
        monkeypatch.setitem(app.DETECTOR_APP, "sha256", app.sha256_file(det_ckpt))
    if che_do == "bo_kiem_sha":
        tuy_chon["kiem_tra_sha"] = False

    model, detector = object(), object()

    def nap_pose(ckpt):
        assert ckpt == pose_ckpt
        return model, app.sha256_file(ckpt)

    def nap_detector(ckpt, device):
        assert ckpt == det_ckpt
        assert torch.device(device).type == "cpu"
        return detector

    monkeypatch.setattr(app, "nap_pose_model", nap_pose)
    monkeypatch.setattr(app.PersonDetector, "load", nap_detector)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    pipeline, thong_tin = app.tao_pipeline_app(**tuy_chon)

    assert pipeline.pose_model is model
    assert pipeline.detector is detector
    assert pipeline.tau == thong_tin["tau"] == tuy_chon.get("tau", 0.25)
    assert thong_tin["chuan_hoa_conf"] is True
    assert pipeline._tham_so_giai_ma["chuan_hoa_conf"] is True
    assert thong_tin["thiet_bi"] == "cpu"
    assert thong_tin["pose_ckpt"] == str(pose_ckpt.resolve())
    assert thong_tin["det_ckpt"] == str(det_ckpt.resolve())
    assert thong_tin["pose_sha256"] == app.sha256_file(pose_ckpt)
    assert thong_tin["det_sha256"] == app.sha256_file(det_ckpt)
    if che_do != "ckpt_rieng":
        assert thong_tin["ten_pose"] == "N1"
        assert thong_tin["ten_detector"] == "run2c"


class DetectorGia:
    def detect(self, anh):
        return np.array([[5, 5, 45, 55, 0.9]])


class ModelArgmaxGia:
    input_size = (256, 192)

    def __call__(self, anh):
        return np.zeros((1, 17, 3))

    def decode(self, dau_ra):
        return dau_ra


class ModelSoftArgmaxGia(ModelArgmaxGia):
    def decode(self, dau_ra, *, tau):
        self.tau_da_nhan = tau
        return dau_ra


def test_pipeline_tau_none_goi_decode_cu():
    pipeline = PosePipeline(DetectorGia(), ModelArgmaxGia())
    ket_qua = pipeline.process(np.zeros((64, 64, 3), dtype=np.uint8), 0.0)
    assert pipeline.tau is None
    assert ket_qua["keypoints"].shape == (17, 3)


def test_pipeline_chuyen_tau():
    model = ModelSoftArgmaxGia()
    pipeline = PosePipeline(DetectorGia(), model, tau=0.25)
    ket_qua = pipeline.process(np.zeros((64, 64, 3), dtype=np.uint8), 0.0)
    assert model.tau_da_nhan == 0.25
    assert ket_qua["keypoints"].shape == (17, 3)


@pytest.mark.parametrize("tau", [0, -0.25, float("nan"), float("inf"), "0.25"])
def test_pipeline_tu_choi_tau_sai(tau):
    with pytest.raises(ValueError, match="tau"):
        PosePipeline(DetectorGia(), ModelArgmaxGia(), tau=tau)


class ModelGhiThamSoGia(ModelArgmaxGia):
    def decode(self, dau_ra, **tham_so):
        self.tham_so = tham_so
        return dau_ra


def test_pipeline_chuyen_chuan_hoa_conf_chi_khi_bat():
    model = ModelGhiThamSoGia()
    PosePipeline(DetectorGia(), model, tau=0.25, chuan_hoa_conf=True).process(np.zeros((64, 64, 3), np.uint8), 0.0)
    assert model.tham_so == {"tau": 0.25, "chuan_hoa_conf": True}
    PosePipeline(DetectorGia(), model).process(np.zeros((64, 64, 3), np.uint8), 0.0)
    assert model.tham_so == {}


def test_simcc_chuan_hoa_conf_theo_dinh_nhan():
    """Logits = log(nhãn Gauss) là dự đoán hoàn hảo: conf gốc ≈ 0,066, conf chuẩn hoá ≈ 1."""
    from fitcoach.pose.codecs import SimCCCodec

    codec = SimCCCodec((256, 192), split_ratio=2.0, sigma=6.0)
    dinh_x, dinh_y = codec.dinh_ly_tuong()
    assert dinh_x == pytest.approx(1 / (np.sqrt(2 * np.pi) * 6), rel=1e-3)  # sigma tính theo bin
    kps = np.array([[96.0, 128.0, 2.0]] * 17)
    x_t, y_t, _ = codec.encode(kps)
    x_l, y_l = np.log(x_t + 1e-30), np.log(y_t + 1e-30)
    goc = codec.decode(x_l, y_l, tau=0.25)
    chuan = codec.decode(x_l, y_l, tau=0.25, chuan_hoa_conf=True)
    np.testing.assert_allclose(goc[:, :2], chuan[:, :2])          # toạ độ không đổi
    assert goc[:, 2] == pytest.approx((dinh_x + dinh_y) / 2, rel=1e-4)
    assert chuan[:, 2] == pytest.approx(1.0, rel=1e-4)
    # Logits phẳng (model không biết khớp ở đâu) → conf chuẩn hoá nhỏ.
    phang = codec.decode(np.zeros_like(x_l), np.zeros_like(y_l), chuan_hoa_conf=True)
    assert (phang[:, 2] < 0.05).all()


def test_pose_model_tu_choi_chuan_hoa_conf_ngoai_simcc():
    model = PoseModel("H1", pretrained=False)
    with pytest.raises(ValueError, match="SimCC"):
        model.decode({"heatmap": torch.zeros(1, 17, 64, 48)}, chuan_hoa_conf=True)
