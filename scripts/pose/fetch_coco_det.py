r"""Tạo tập con COCO 2017 cho detector người.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\fetch_coco_det.py
"""

import argparse
import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import cache_dir, raw_dir
from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.detector_data import person_annotations

MAX_SIDE = 384
MIN_FREE = 2 * 1024**3


def _kich_thuoc_cache(image):
    width, height = image["width"], image["height"]
    scale = min(1.0, MAX_SIDE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def chon_anh(coco, n, seed):
    """Lấy khoảng 85% ảnh có hộp hợp lệ và 15% ảnh không có nhãn người."""
    grouped = person_annotations(coco)
    positive, negative = [], []
    for image in coco["images"]:
        annotations = grouped.get(image["id"], [])
        if not annotations:
            negative.append(image)
            continue
        width, height = _kich_thuoc_cache(image)
        sx, sy = width / image["width"], height / image["height"]
        # Ảnh chỉ có crowd/hộp quá nhỏ không phải ví dụ âm sạch.
        if any(not a.get("iscrowd", 0) and a["bbox"][2] * sx >= 8 and a["bbox"][3] * sy >= 8
               for a in annotations):
            positive.append(image)
    if n < 0 or n > len(positive) + len(negative):
        raise ValueError(f"Yêu cầu {n} ảnh nhưng chỉ có {len(positive) + len(negative)} ảnh hợp lệ.")
    n_negative = max(n - len(positive), min(len(negative), int(0.15 * n + 0.5)))
    rng = random.Random(seed)
    selected = rng.sample(positive, n - n_negative) + rng.sample(negative, n_negative)
    rng.shuffle(selected)
    return selected


def _co_nhan(image, annotations, width, height):
    sx, sy = width / image["width"], height / image["height"]
    meta = {"id": image["id"], "file_name": f"{image['id']}.jpg", "width": width, "height": height}
    labels = []
    for annotation in annotations:
        x, y, w, h = annotation["bbox"]
        labels.append({
            "id": annotation["id"], "image_id": image["id"],
            "category_id": annotation["category_id"], "iscrowd": annotation.get("iscrowd", 0),
            "bbox": [x * sx, y * sy, w * sx, h * sy],
            "area": annotation.get("area", w * h) * sx * sy,
        })
    return meta, labels


def co_anh_va_nhan(img_bgr, image, annotations):
    """Co cạnh dài về tối đa 384 và đưa nhãn về hệ pixel của ảnh được lưu."""
    if img_bgr.shape[:2] != (image["height"], image["width"]):
        raise ValueError("Kích thước ảnh khác kích thước ghi trong JSON COCO.")
    width, height = _kich_thuoc_cache(image)
    if (height, width) != img_bgr.shape[:2]:
        img_bgr = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    # Hai cạnh bị làm tròn riêng khi resize, nên mỗi trục có một hệ số.
    meta, labels = _co_nhan(image, annotations, width, height)
    return img_bgr, meta, labels


def _ghi_file(path, data):
    """Chỉ công bố ảnh hoặc manifest khi đã ghi đầy đủ."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _tai_anh(image, annotations, split, directory):
    width, height = _kich_thuoc_cache(image)
    meta, labels = _co_nhan(image, annotations, width, height)
    path = directory / meta["file_name"]
    if path.is_file():
        try:
            if doc_anh_unicode(path).shape[:2] == (height, width):
                return meta, labels
        except (OSError, ValueError, cv2.error):
            pass  # Ảnh hỏng không được tính là cache hợp lệ.

    url = f"http://images.cocodataset.org/{split}2017/{Path(image['file_name']).name}"
    for attempt in range(1, 4):
        try:
            with urlopen(url, timeout=30) as response:
                data = np.frombuffer(response.read(), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if img is None:
                raise ValueError("Nội dung tải về không giải mã được thành ảnh.")
            resized, meta, labels = co_anh_va_nhan(img, image, annotations)
            ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise ValueError("Mã hoá JPEG thất bại.")
            _ghi_file(path, encoded.tobytes())
            return meta, labels
        except (OSError, HTTPException, ValueError, cv2.error) as error:
            if attempt == 3:
                raise RuntimeError(f"Ảnh {image['id']} thất bại sau 3 lần: {error}") from error


def _tai_split(coco, selected, split, cache, workers):
    directory = cache / split
    directory.mkdir(parents=True, exist_ok=True)
    grouped = person_annotations(coco)
    images, annotations = [], []
    print(f"{split}: {len(selected)} ảnh, gồm {sum(i['id'] not in grouped for i in selected)} ảnh âm.",
          flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(_tai_anh, image, grouped.get(image["id"], []), split, directory)
                for image in selected]
        for count, job in enumerate(jobs, 1):
            meta, labels = job.result()
            images.append(meta)
            annotations.extend(labels)
            if count % 100 == 0 or count == len(jobs):
                print(f"{split}: {count}/{len(jobs)} ảnh sẵn sàng.", flush=True)
    subset = {"images": images, "annotations": annotations,
              "categories": [c for c in coco.get("categories", []) if c["name"] == "person"]}
    _ghi_file(cache / f"annotations_{split}.json", json.dumps(subset).encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tạo tập con COCO cho detector P11.")
    parser.add_argument("--n-train", type=int, default=4000)
    parser.add_argument("--n-val", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.n_train, args.n_val, args.workers) < 1:
        parser.error("Số ảnh và số worker phải dương.")
    raw = raw_dir("coco2017_keypoints")
    cache = cache_dir("coco_det")
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < MIN_FREE:
        raise OSError(f"Ổ chứa {cache} phải còn trống ít nhất 2 GiB.")

    coco, selected = {}, {}
    for split, n in (("train", args.n_train), ("val", args.n_val)):
        with (raw / f"person_keypoints_{split}2017.json").open(encoding="utf-8") as file:
            coco[split] = json.load(file)
        selected[split] = chon_anh(coco[split], n, args.seed)
    train_ids = {image["id"] for image in selected["train"]}
    assert train_ids.isdisjoint(image["id"] for image in selected["val"]), "Trùng ảnh train/val."
    for split in ("train", "val"):
        _tai_split(coco[split], selected[split], split, cache, args.workers)
    total_bytes = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
    print(f"Tổng dung lượng cache: {total_bytes / 1024**2:.1f} MiB ({cache}).", flush=True)


if __name__ == "__main__":
    main()
