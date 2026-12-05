"""Kiểm tra detector P11 trên dữ liệu giả, chỉ dùng CPU."""

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def seed_cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield
    torch.set_num_threads(threads)


def test_shape_detector():
    from fitcoach.pose.detector import PersonDetectorNet

    model = PersonDetectorNet(pretrained=False).eval()
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 256, 256))
    assert {key: tuple(value.shape) for key, value in out.items()} == {
        "heatmap": (2, 1, 16, 16), "size": (2, 2, 16, 16), "offset": (2, 2, 16, 16),
    }
    torch.testing.assert_close(model.heatmap.bias, torch.tensor([-2.19]))


@pytest.mark.parametrize("shape", [(117, 203), (203, 117)])
def test_letterbox_va_kep_hop(shape):
    from fitcoach.pose.detector import bo_letterbox, letterbox

    frame = np.zeros((*shape, 3), np.uint8)
    square, scale, pad_x, pad_y = letterbox(frame)
    assert square.shape == (256, 256, 3)
    assert (square[0, 0] == 114).all()
    boxes = np.array([[18, 25, 80, 99, 0.75], [-10, -10, 300, 300, 0.9]])
    transformed = boxes.copy()
    transformed[:, :4] = boxes[:, :4] * scale + [pad_x, pad_y, pad_x, pad_y]
    back = bo_letterbox(transformed, scale, pad_x, pad_y)
    np.testing.assert_allclose(back[0], boxes[0], atol=0.01)
    np.testing.assert_allclose(back[1], [0, 0, shape[1], shape[0], 0.9], atol=0.01)


@pytest.mark.parametrize("n", [1, 2])
def test_encode_decode_hop(n):
    from fitcoach.pose.detector import ap50, bo_letterbox, decode, encode_targets, letterbox

    boxes = np.array([[0, 0, 29, 37], [119, 41, 203, 117]], np.float32)[:n]
    _, scale, x, y = letterbox(np.zeros((117, 203, 3), np.uint8))
    target = encode_targets(boxes * scale + [x, y, x, y])
    out = {key: torch.from_numpy(target[key])[None] for key in ("heatmap", "size", "offset")}
    out["heatmap"] = torch.where(out["heatmap"] == 1, 12.0, -12.0)
    decoded = bo_letterbox(decode(out)[0], scale, x, y)
    assert len(decoded) == n
    assert ap50([decoded], [boxes]) == 1.0
    order = np.argsort(decoded[:, 0])
    np.testing.assert_allclose(decoded[order, :4], boxes, atol=0.01)


def test_decode_loc_dinh_va_giu_top_k():
    from fitcoach.pose.detector import decode

    heatmap = torch.full((1, 1, 16, 16), -12.0)
    heatmap[0, 0, 2, 2:4] = torch.tensor([7.0, 6.0])
    heatmap[0, 0, 9, 9] = 5.0
    shape = (1, 2, 16, 16)
    out = {"heatmap": heatmap, "size": torch.full(shape, 0.2), "offset": torch.zeros(shape)}
    assert decode(out)[0].shape == (2, 5)
    assert decode(out, top_k=1)[0].shape == (1, 5)
    assert decode(out, score_thr=1.0)[0].shape == (0, 5)


def _ghi_anh(file, image):
    file.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    assert ok
    data.tofile(file)


def test_lat_anh_va_hop_unicode(tmp_path, monkeypatch):
    from fitcoach.pose.detector_data import DetectorDataset

    file = tmp_path / "Ảnh có dấu" / "người.png"
    image = np.zeros((256, 256, 3), np.uint8)
    image[50:100, 12:68] = 255
    _ghi_anh(file, image)
    items = [{"file": file, "boxes": np.array([[12, 50, 68, 100]], np.float32)}]
    # Cô lập lật ngang: xác suất lật < 0,5, scale=1, dịch=0, ảnh giữ sáng gốc.
    monkeypatch.setattr(torch, "rand", lambda *args: torch.tensor(0.25))
    values = iter([1.0, 0.0, 0.0, 1.0, 0.0])
    monkeypatch.setattr(torch.Tensor, "uniform_", lambda self, a, b: self.fill_(next(values)))
    tensor, targets = DetectorDataset(items)[0]
    assert tensor.shape == (3, 256, 256)
    assert tensor[0, 75, 216] > tensor[0, 75, 40]
    assert torch.nonzero(targets["mask"]).tolist() == [[0, 4, 13]]
    torch.testing.assert_close(targets["offset"][:, 4, 13], torch.tensor([0.5, 0.6875]))
    np.testing.assert_array_equal(items[0]["boxes"], [[12, 50, 68, 100]])


def test_tang_cuong_lap_duoc_voi_seed(tmp_path):
    from fitcoach.pose.detector_data import DetectorDataset

    file = tmp_path / "ảnh.png"
    image = np.zeros((120, 200, 3), np.uint8)
    image[20:90, 50:80] = 255
    _ghi_anh(file, image)
    dataset = DetectorDataset([{"file": file, "boxes": np.array([[50, 20, 80, 90]])}])
    torch.manual_seed(77)
    first, first_targets = dataset[0]
    torch.manual_seed(77)
    second, second_targets = dataset[0]
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(first_targets, second_targets, rtol=0, atol=0)
    third, _ = dataset[0]
    assert not torch.equal(second, third)


def test_anh_am_loss_huu_han():
    from fitcoach.pose.detector import detector_loss, encode_targets

    targets = {key: torch.from_numpy(value)[None] for key, value in encode_targets([]).items()}
    out = {key: torch.zeros_like(targets[key], requires_grad=True)
           for key in ("heatmap", "size", "offset")}
    loss, parts = detector_loss(out, targets)
    loss.backward()
    assert not targets["heatmap"].any()
    assert torch.isfinite(loss)
    assert parts["size"].item() == parts["offset"].item() == 0
    assert out["size"].grad.count_nonzero() == 0


def test_metrics_xep_hang_va_nguoi_lon_nhat():
    from fitcoach.pose.detector import ap50, recall_largest

    boxes = np.array([[0, 0, 10, 10], [20, 20, 50, 50]])
    perfect = np.column_stack([boxes, [0.8, 0.9]])
    false = np.array([[100, 100, 120, 120, 0.95]])
    empty = np.empty((0, 4))
    assert ap50([perfect], [boxes]) == 1.0
    assert ap50([false], [boxes]) == 0.0
    assert ap50([perfect, false], [boxes, empty]) == pytest.approx(2 / 3)
    assert ap50([np.vstack([perfect[1], perfect[1], perfect[0]])], [boxes]) == pytest.approx(
        (51 * 1.0 + 50 * (2 / 3)) / 101
    )
    assert recall_largest([perfect, false], [boxes, empty]) == 1.0
    small_first = np.column_stack([boxes, [0.9, 0.8]])
    assert recall_largest([small_first], [boxes]) == 0.0
    assert recall_largest([false], [empty]) == 0.0


def _batch_gia():
    from fitcoach.pose.detector import encode_targets

    images = torch.zeros(2, 3, 256, 256)
    images[0, :, 44:151, 36:95] = 1
    images[1, :, 93:205, 142:202] = 1
    targets = [encode_targets([[36, 44, 95, 151]]), encode_targets([[142, 93, 202, 205]])]
    return images, {key: torch.from_numpy(np.stack([t[key] for t in targets])) for key in targets[0]}


def test_overfit_batch_gia():
    from fitcoach.pose.detector import PersonDetectorNet, detector_loss

    model = PersonDetectorNet(pretrained=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images, targets = _batch_gia()
    history = []
    for _ in range(40):
        optimizer.zero_grad()
        loss, _ = detector_loss(model(images), targets)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    assert np.mean(history[-5:]) < 0.5 * np.mean(history[:5])


def test_checkpoint_va_detector_runtime(tmp_path):
    from fitcoach.pose.detector import PersonDetector, PersonDetectorNet, load_checkpoint, save_checkpoint

    model = PersonDetectorNet(pretrained=False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.heatmap.bias.grad = torch.ones_like(model.heatmap.bias)
    optimizer.step()
    ckpt = tmp_path / "last.pth"
    save_checkpoint(ckpt, model, optimizer, 7, 0.25)
    new_model = PersonDetectorNet(pretrained=False).eval()
    new_optimizer = torch.optim.AdamW(new_model.parameters())
    state = load_checkpoint(ckpt, new_model, new_optimizer)
    assert (state["epoch"], state["best_metric"], state["cfg"]) == (7, 0.25, model.cfg)
    assert new_optimizer.param_groups[0]["lr"] == 0.002
    assert len(new_optimizer.state) == 1
    runtime = PersonDetector.load(ckpt, "cpu")
    with torch.inference_mode():
        images = torch.zeros(1, 3, 256, 256)
        expected = model(images)
        for key in expected:
            torch.testing.assert_close(runtime.model(images)[key], expected[key])
    frame = np.zeros((105, 173, 3), np.uint8)
    assert runtime.detect(frame).shape == (0, 5)
    assert runtime.detect_best(frame) is None


def _coco_gia(split="train"):
    start = 0 if split == "train" else 30
    images = [{"id": i, "file_name": f"{i}.png", "width": 600, "height": 300}
              for i in range(start, start + 20)]
    annotations = [
        {"id": i, "image_id": i, "category_id": 1, "bbox": [30, 40, 90, 110], "iscrowd": 0}
        for i in range(start, start + 16)
    ]
    annotations.extend([
        {"id": start + 16, "image_id": start + 16, "category_id": 1,
         "bbox": [0, 0, 90, 110], "iscrowd": 1},
        {"id": start + 17, "image_id": start + 17, "category_id": 1,
         "bbox": [0, 0, 7, 20], "iscrowd": 0},
    ])
    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person"}]}


def test_doc_coco_giu_ca_anh_am(tmp_path):
    from fitcoach.pose.detector_data import items_from_coco

    path = tmp_path / "labels.json"
    path.write_text(json.dumps(_coco_gia()), encoding="utf-8")
    items = items_from_coco(path, tmp_path)
    assert len(items) == 20
    assert items[0]["file"] == tmp_path / "0.png"
    np.testing.assert_array_equal(items[0]["boxes"], [[30, 40, 120, 150]])
    assert all(item["boxes"].shape == (0, 4) for item in items[16:])


def test_fetch_chon_va_co_hop_khong_mang(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.pose.fetch_coco_det import chon_anh, co_anh_va_nhan
    from fitcoach.pose.detector_data import items_from_coco

    coco = _coco_gia()
    selected = chon_anh(coco, n=10, seed=123)
    assert selected == chon_anh(coco, n=10, seed=123)
    assert len({image["id"] for image in selected}) == 10
    assert sum(image["id"] in (18, 19) for image in selected) == 2
    image, label = coco["images"][0], coco["annotations"][0]
    reduced, meta, labels = co_anh_va_nhan(np.zeros((300, 600, 3), np.uint8), image, [label])
    assert reduced.shape[:2] == (192, 384)
    assert (meta["file_name"], meta["height"], meta["width"]) == ("0.jpg", 192, 384)
    np.testing.assert_allclose(labels[0]["bbox"], np.array(label["bbox"]) * 0.64)
    assert labels[0]["area"] == pytest.approx(90 * 110 * 0.64**2)
    assert coco["annotations"][0]["bbox"] == [30, 40, 90, 110]
    _, _, odd_labels = co_anh_va_nhan(
        np.zeros((301, 600, 3), np.uint8), {**image, "height": 301}, [label]
    )
    np.testing.assert_allclose(odd_labels[0]["bbox"], [30 * 0.64, 40 * 193 / 301,
                                                     90 * 0.64, 110 * 193 / 301])
    path = tmp_path / "annotations_train.json"
    path.write_text(json.dumps({"images": [meta], "annotations": labels}), encoding="utf-8")
    assert items_from_coco(path, tmp_path)[0]["boxes"].shape == (1, 4)


def _ghi_coco_gia(root, split, *, nhan_tu=None):
    coco = _coco_gia(nhan_tu or split)
    coco["images"] = coco["images"][:2]
    coco["annotations"] = coco["annotations"][:2]
    for image in coco["images"]:
        _ghi_anh(root / split / image["file_name"], np.zeros((300, 600, 3), np.uint8))
    (root / f"annotations_{split}.json").write_text(json.dumps(coco), encoding="utf-8")


def test_train_resume_va_eval_cli(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.pose import eval_detector, train_detector

    for split in ("train", "val"):
        _ghi_coco_gia(tmp_path, split)
    out = tmp_path / "run_gia"
    config = ["--data-root", str(tmp_path), "--out", str(out), "--batch", "2", "--workers", "0",
              "--cpu-threads", "1", "--device", "cpu", "--no-pretrained"]
    previous = torch.are_deterministic_algorithms_enabled()
    random_state, numpy_state = random.getstate(), np.random.get_state()
    cv_threads = cv2.getNumThreads()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        train_detector.main(config + ["--epochs", "2", "--max-minutes", "0.000001"])
        early = torch.load(out / "last.pth", weights_only=True, map_location="cpu")
        assert early["epoch"] == 0
        assert not (out / "best.pth").exists()
        assert not (out / "log.csv").exists()
        train_detector.main(config + ["--epochs", "1", "--resume"])
        train_detector.main(config + ["--epochs", "2", "--resume"])
        reports = tmp_path / "reports"
        monkeypatch.setattr(eval_detector, "REPORT_DIR", reports)
        eval_detector.main(["--data-root", str(tmp_path), "--ckpt", str(out / "best.pth"),
                            "--device", "cpu", "--cpu-threads", "1"])
    finally:
        torch.use_deterministic_algorithms(previous)
        cv2.setNumThreads(cv_threads)
        random.setstate(random_state)
        np.random.set_state(numpy_state)
    state = torch.load(out / "last.pth", weights_only=True, map_location="cpu")
    assert state["epoch"] == 2
    assert state["cfg"]["neck"] == state["train_cfg"]["neck"] == "v1"
    assert state["train_cfg"]["p_xoay"] == 0.0
    assert state["train_cfg"]["extra_root"] is None
    assert state["train_cfg"]["extra_lap"] == 2
    assert state["train_cfg"]["n_extra"] == 0
    assert state["train_cfg"]["n_train"] == 2
    with (out / "log.csv").open(newline="", encoding="utf-8") as file:
        assert [row["epoch"] for row in csv.DictReader(file)] == ["1", "2"]
    result = json.loads((reports / "DET_run_gia.json").read_text(encoding="utf-8"))
    assert result["n_images"] == 2
    assert result["fps_cpu"] > 0
    assert result["seed"] == 42


def test_train_cli_xoay_neck_v2_va_tron_anh(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.pose import train_detector

    coco_root, extra_root, out = (tmp_path / name for name in ("coco", "penn", "run2_gia"))
    _ghi_coco_gia(coco_root, "train")
    _ghi_coco_gia(coco_root, "val")
    # Cố tình trùng tên file với COCO val, vì hai nguồn có id riêng.
    _ghi_coco_gia(extra_root, "train", nhan_tu="val")
    config = ["--data-root", str(coco_root), "--out", str(out), "--batch", "2", "--workers", "0",
              "--cpu-threads", "1", "--device", "cpu", "--no-pretrained", "--p-xoay", "0.5",
              "--extra-root", str(extra_root), "--extra-lap", "3"]
    previous = torch.are_deterministic_algorithms_enabled()
    random_state, numpy_state = random.getstate(), np.random.get_state()
    cv_threads = cv2.getNumThreads()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        train_detector.main(config + ["--epochs", "1", "--neck", "v2"])
        with pytest.raises(ValueError, match="neck") as exc:
            train_detector.main(config + ["--epochs", "2", "--neck", "v1", "--resume"])
        assert all(neck in str(exc.value) for neck in ("v1", "v2"))
    finally:
        torch.use_deterministic_algorithms(previous)
        cv2.setNumThreads(cv_threads)
        random.setstate(random_state)
        np.random.set_state(numpy_state)
    for name in ("best.pth", "last.pth"):
        state = torch.load(out / name, weights_only=True, map_location="cpu")
        assert state["epoch"] == 1
        assert state["cfg"]["neck"] == "v2"
        train_cfg = state["train_cfg"]
        expected = {"neck": "v2", "p_xoay": 0.5, "extra_root": str(extra_root), "extra_lap": 3,
                    "n_extra": 2, "n_train": 8, "n_val": 2}
        assert {key: train_cfg[key] for key in expected} == expected


@pytest.mark.parametrize("option, value", [("--p-xoay", "-0.01"), ("--p-xoay", "1.01"),
                                           ("--p-xoay", "nan"), ("--extra-lap", "0")])
def test_train_cli_tu_choi_tham_so_sai(monkeypatch, capsys, option, value):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.pose import train_detector

    with pytest.raises(SystemExit) as exc:
        train_detector.main([option, value])
    assert exc.value.code == 2
    assert f"{option} phải" in capsys.readouterr().err
