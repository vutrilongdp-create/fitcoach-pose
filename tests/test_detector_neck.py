"""Kiểm tra neck và checkpoint detector trên CPU."""

import pytest
import torch

from fitcoach.pose.detector import PersonDetector, PersonDetectorNet, load_checkpoint, save_checkpoint


@pytest.fixture(autouse=True)
def seed_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield
    finally:
        torch.set_num_threads(threads)


def test_neck_v2_giu_luoi_va_it_them_tham_so():
    v1 = PersonDetectorNet(pretrained=False)
    v2 = PersonDetectorNet(pretrained=False, neck="v2").eval()
    with torch.inference_mode():
        out = v2(torch.zeros(2, 3, 256, 256))
    assert {key: tuple(value.shape) for key, value in out.items()} == {
        "heatmap": (2, 1, 16, 16), "size": (2, 2, 16, 16), "offset": (2, 2, 16, 16),
    }
    n_v1 = sum(p.numel() for p in v1.parameters())
    n_v2 = sum(p.numel() for p in v2.parameters())
    assert 0 < n_v2 - n_v1 < 20_000


@pytest.mark.parametrize("neck", ["v1", "v2"])
def test_checkpoint_neck_giu_nguyen_dau_ra(tmp_path, monkeypatch, neck):
    model = PersonDetectorNet(pretrained=False, neck=neck).eval()
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "best.pth"
    train_cfg = {"neck": neck}
    save_checkpoint(path, model, optimizer, 2, 0.5, train_cfg=train_cfg)

    torch_load = torch.load
    reads = []

    def load_once(*args, **kwargs):
        reads.append(args[0])
        return torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load_once)
    runtime = PersonDetector.load(path, "cpu")
    assert reads == [path]
    assert runtime.model.cfg["neck"] == neck
    assert runtime.train_cfg == train_cfg
    with torch.inference_mode():
        images = torch.rand(1, 3, 256, 256)
        torch.testing.assert_close(runtime.model(images), model(images), rtol=0, atol=0)


def test_checkpoint_run1_thieu_neck_nap_thanh_v1(tmp_path):
    model = PersonDetectorNet(pretrained=False).eval()
    assert {key for key in model.state_dict() if key.startswith("neck.")} == {
        "neck.0.weight", "neck.0.bias", "neck.2.weight", "neck.3.weight", "neck.3.bias",
        "neck.3.running_mean", "neck.3.running_var", "neck.3.num_batches_tracked",
    }
    path = tmp_path / "run1.pth"
    cfg = {key: value for key, value in model.cfg.items() if key != "neck"}
    torch.save({"cfg": cfg, "model": model.state_dict()}, path)

    runtime = PersonDetector.load(path, "cpu")
    assert runtime.model.cfg["neck"] == "v1"
    with torch.inference_mode():
        images = torch.rand(1, 3, 256, 256)
        torch.testing.assert_close(runtime.model(images), model(images), rtol=0, atol=0)


def test_resume_checkpoint_run1_voi_neck_v2_bao_loi(tmp_path):
    model = PersonDetectorNet(pretrained=False)
    path = tmp_path / "last.pth"
    cfg = {key: value for key, value in model.cfg.items() if key != "neck"}
    torch.save({"cfg": cfg, "model": model.state_dict()}, path)

    v2 = PersonDetectorNet(pretrained=False, neck="v2")
    with pytest.raises(ValueError, match="--neck v1"):
        load_checkpoint(path, v2)
