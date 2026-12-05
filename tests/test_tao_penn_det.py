"""Kiểm tra tập Penn cho detector bằng ảnh và nhãn giả lập."""

import json

import cv2
import numpy as np
import pytest
from scipy.io import savemat

from fitcoach.data.manifest import ClipRecord, write_manifest
from fitcoach.pose.detector_data import items_for_split, items_from_coco


@pytest.mark.parametrize("boxes, mong_doi", [
    ([], False),
    ([[10, 10, 30, 30, 0.9]], False),
    ([[40, 40, 50, 50, 0.5]], True),
    ([[40, 40, 50, 50, 0.49]], False),
    ([[20, 10, 40, 30, 0.7]], False),  # Giao đúng nửa diện tích hộp dự đoán.
    ([[21, 10, 41, 30, 0.7]], True),
    ([[13, 13, 21, 21, 0.7]], False),  # Hộp nhỏ nằm trong nhãn: IoA = 1.
    ([[0, 0, 60, 40, 0.9]], False),    # Hộp ôm cả tạ, to gấp 6 nhãn nhưng chứa tâm → vẫn là người tập.
    ([[0, 0, 60, 40, 0.9], [40, 40, 50, 50, 0.9]], True),  # Thêm một người thật ở ngoài.
])
def test_co_nguoi_khac(boxes, mong_doi):
    from scripts.pose.tao_penn_det import co_nguoi_khac

    assert co_nguoi_khac([10, 10, 30, 30], boxes) is mong_doi


def test_nhan_penn_doc_lai_duoc_bang_loader_coco(tmp_path):
    from scripts.pose.tao_penn_det import tao_coco, tao_muc_coco

    hop = np.array([3.25, 6, 33.5, 19], np.float32)
    anh, nhan = tao_muc_coco(10000, "0001_0000.jpg", 49, 39, hop)
    assert anh["id"] == nhan["image_id"] == 10000
    assert nhan["iscrowd"] == 0
    assert nhan["area"] == pytest.approx(30.25 * 13)
    file = tmp_path / "annotations_train.json"
    file.write_text(json.dumps(tao_coco([(anh, nhan)])), encoding="utf-8")
    item, = items_from_coco(file, tmp_path / "train")
    assert item["file"].name == "0001_0000.jpg"
    np.testing.assert_array_equal(item["boxes"], hop[None, :])


def test_cli_chi_chep_khung_train_hop_le(tmp_path, monkeypatch, capsys):
    from scripts.pose.tao_penn_det import main

    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    manifest = tmp_path / "manifests" / "penn_action.csv"
    write_manifest([
        ClipRecord(f"penn:{seq}", "penn_action", "pushup", group=f"penn:{seq}",
                   path=f"raw/penn_action/frames/{seq}", official_split=split)
        for seq, split in [("0001", "train"), ("0002", "test")]
    ], manifest)
    # Không tạo file nhãn hay ảnh của 0002 để test lộ ngay nếu mở clip test.
    goc = tmp_path / "raw" / "penn_action"
    frames = goc / "frames" / "0001"
    frames.mkdir(parents=True)
    (goc / "labels").mkdir()
    ok, jpg = cv2.imencode(".jpg", np.zeros((21, 39, 3), np.uint8))
    assert ok
    for t in range(7):
        jpg.tofile(frames / f"{t:04d}.jpg")
    bbox = np.tile([-3.0, 2.0, 30.0, 40.0], (6, 1))
    bbox[2, 0] = np.nan
    bbox[4, 2] = 7  # Sau khi kẹp vào ảnh, chiều rộng còn 7 px.
    savemat(goc / "labels" / "0001.mat", {"nframes": 7, "bbox": bbox,
            "x": np.ones((7, 13)), "y": np.ones((7, 13)), "dimensions": [39, 21],
            "action": "pushup", "train": 1})

    args = ["--moi", "2", "--khong-loc"]
    main(args)
    cache = tmp_path / "cache" / "penn_det"
    item, = items_for_split(cache, "train")
    assert item["file"].name == "0001_0000.jpg"
    assert item["file"].read_bytes() == (frames / "0000.jpg").read_bytes()
    np.testing.assert_array_equal(item["boxes"], [[0, 2, 30, 21]])
    assert "hộp lỗi 3" in capsys.readouterr().out

    truoc = item["file"].stat().st_mtime_ns
    json_truoc = (cache / "annotations_train.json").read_bytes()
    main(args)
    assert item["file"].stat().st_mtime_ns == truoc
    assert (cache / "annotations_train.json").read_bytes() == json_truoc
