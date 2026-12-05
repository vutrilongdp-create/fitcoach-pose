"""Đọc ảnh và hộp COCO cho detector, kể cả ảnh không có người."""

import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.detector import INPUT_SIZE, detector_tensor, encode_targets, letterbox


def person_annotations(coco):
    """Gom nhãn lớp người theo id ảnh. COCO chính thức dùng category_id=1."""
    categories = [c["id"] for c in coco.get("categories", []) if c["name"] == "person"]
    person_id = categories[0] if categories else 1
    grouped = {}
    for annotation in coco["annotations"]:
        if annotation["category_id"] == person_id:
            grouped.setdefault(annotation["image_id"], []).append(annotation)
    return grouped


def items_from_coco(annotation_json, image_dir) -> list[dict]:
    """Đọc nhãn xyxy và giữ danh sách đầy đủ từ trường images."""
    with Path(annotation_json).open(encoding="utf-8") as file:
        coco = json.load(file)
    grouped = person_annotations(coco)
    items = []
    for image in coco["images"]:
        boxes = []
        width, height = image["width"], image["height"]
        for annotation in grouped.get(image["id"], []):
            x, y, w, h = annotation["bbox"]
            if annotation.get("iscrowd", 0) or not np.isfinite((x, y, w, h)).all():
                continue
            x1, x2 = max(0, x), min(width, x + w)
            y1, y2 = max(0, y), min(height, y + h)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes.append([x1, y1, x2, y2])
        items.append({"file": Path(image_dir) / image["file_name"],
                      "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4)})
    return items


def items_for_split(root, split, annotation=None):
    """Tìm ảnh tập con hoặc train2017/val2017 và đọc JSON tương ứng."""
    root = Path(root)
    image_dir = root / split
    if not image_dir.is_dir():
        image_dir = root / f"{split}2017"
    if annotation is None:
        annotation = f"annotations_{split}.json"
        if not (root / annotation).is_file():
            annotation = Path("annotations") / f"person_keypoints_{split}2017.json"
    return items_from_coco(root / annotation, image_dir)


def xoay_hop_90(box, width, height):
    """Xoay hộp xyxy theo chiều kim đồng hồ, dùng kích thước ảnh trước xoay."""
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64).T
    # Tọa độ là mép pixel nên mép y đổi thành height - y.
    return np.stack((height - y2, x1, height - y1, x2), axis=-1).astype(np.float32)


def xoay_hop_90_nguoc(box, width, height):
    """Xoay hộp xyxy ngược chiều kim đồng hồ, dùng kích thước ảnh trước xoay."""
    x1, y1, x2, y2 = np.asarray(box, dtype=np.float64).T
    return np.stack((y1, width - x2, y2, width - x1), axis=-1).astype(np.float32)


def _uniform(low, high):
    # DataLoader tự seed torch RNG khác nhau theo worker và theo epoch.
    return torch.empty(()).uniform_(low, high).item()


def _xoay_ngau_nhien(image, boxes, p_xoay):
    # Khi tắt xoay, giữ nguyên chuỗi số ngẫu nhiên cho các bước tăng cường run1.
    if p_xoay == 0 or torch.rand(()).item() >= p_xoay:
        return image, boxes
    height, width = image.shape[:2]
    # Chỉ xoay 90° vì góc lẻ làm hộp phình ra; tránh 180° vì camera tập luôn đặt thẳng.
    if torch.rand(()).item() < 0.5:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), xoay_hop_90(boxes, width, height)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), xoay_hop_90_nguoc(boxes, width, height)


def _augment(image, boxes, p_xoay=0.0):
    image, boxes = _xoay_ngau_nhien(image, boxes, p_xoay)
    height, width = image.shape[:2]
    if torch.rand(()).item() < 0.5:
        image = cv2.flip(image, 1)
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

    # Co quanh tâm và dịch tối đa 15% để mô phỏng người đứng gần hoặc lệch camera.
    scale = _uniform(0.6, 1.4)
    dx = (1 - scale) * width / 2 + _uniform(-0.15, 0.15) * width
    dy = (1 - scale) * height / 2 + _uniform(-0.15, 0.15) * height
    shift = (scale - 1) / 2  # Cùng quy ước tâm pixel với letterbox.
    matrix = np.array([[scale, 0, dx + shift], [0, scale, dy + shift]], dtype=np.float32)
    image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
    boxes = boxes * scale + np.array([dx, dy, dx, dy], dtype=np.float32)
    # Sau khi dịch, chỉ giữ phần hộp còn nhìn được trong ảnh.
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    # Bỏ "hộp" chỉ còn vệt mỏng ở mép ảnh (< 4 px): không còn nhìn ra người, dạy sai mạng.
    boxes = boxes[(boxes[:, 2:4] - boxes[:, :2] >= 4).all(axis=1)]
    contrast, brightness = _uniform(0.8, 1.2), _uniform(-25, 25)
    image = ((image.astype(np.float32) - 127.5) * contrast + 127.5 + brightness)
    return image.clip(0, 255).astype(np.uint8), boxes


class DetectorDataset(Dataset):
    """Trả ảnh đã chuẩn hoá và đích của ba nhánh detector."""

    def __init__(self, items, train=True, size=INPUT_SIZE, p_xoay=0.0):
        self.items = items
        self.train = train
        self.size = size
        self.p_xoay = p_xoay

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = doc_anh_unicode(item["file"])
        boxes = item["boxes"].copy()
        if self.train:
            image, boxes = _augment(image, boxes, self.p_xoay)
        square, scale, pad_x, pad_y = letterbox(image, self.size)
        boxes = boxes * scale + np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)
        targets = {k: torch.from_numpy(v) for k, v in encode_targets(boxes, self.size).items()}
        return detector_tensor(square), targets


def predict_items(detector, items, *, warmup=0, deadline=None):
    """Chạy val như app. FPS đo từ frame BGR đã đọc đến khi có hộp."""
    predictions = []
    elapsed = 0.0
    detector.model.eval()
    for index, item in enumerate(items):
        if deadline is not None and perf_counter() >= deadline:
            return None
        frame = doc_anh_unicode(item["file"])
        if index == 0:
            for _ in range(warmup):
                detector.detect(frame)
        start = perf_counter()
        predictions.append(detector.detect(frame))
        # detect trả numpy trên CPU, nên kết quả CUDA đã được đồng bộ ở đây.
        elapsed += perf_counter() - start
    fps = len(items) / elapsed if elapsed else 0.0
    return predictions, fps
