r"""Tạo tập ảnh Penn Action train theo định dạng COCO để trộn khi train detector.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\tao_penn_det.py

Nén thư mục cache/penn_det bên dưới FITCOACH_DATA thành zip rồi tải lên Kaggle làm dataset.
"""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.manifest import read_manifest
from fitcoach.data.penn_action import load_sequence
from fitcoach.paths import cache_dir, data_root
from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.detector import PersonDetector


def co_nguoi_khac(gt, boxes, diem=0.5, ioa=0.5) -> bool:
    """Tìm hộp điểm cao nằm chủ yếu ngoài người tập và không chứa tâm người tập."""
    tam_x, tam_y = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
    for x1, y1, x2, y2, score in boxes:
        if not (score >= diem and x2 > x1 and y2 > y1):
            continue
        # Hộp chứa tâm người tập là chính người đó (squat có tạ: hộp ôm cả bánh tạ, to gấp đôi nhãn).
        # Không loại trừ trường hợp này thì sẽ bỏ oan rất nhiều khung squat hợp lệ.
        if x1 <= tam_x <= x2 and y1 <= tam_y <= y2:
            continue
        giao_w = max(0.0, min(x2, gt[2]) - max(x1, gt[0]))
        giao_h = max(0.0, min(y2, gt[3]) - max(y1, gt[1]))
        # Chia theo diện tích hộp dự đoán: hộp nhỏ nằm trong nhãn vẫn có thể là người tập.
        if giao_w * giao_h < ioa * (x2 - x1) * (y2 - y1):
            return True
    return False


def tao_muc_coco(image_id, file_name, width, height, hop):
    """Tạo một mục ảnh và một nhãn COCO từ hộp xyxy đã kẹp."""
    x1, y1, x2, y2 = map(float, hop)
    w, h = x2 - x1, y2 - y1
    anh = {"id": image_id, "file_name": file_name, "width": width, "height": height}
    nhan = {"id": image_id, "image_id": image_id, "category_id": 1, "iscrowd": 0,
            "bbox": [x1, y1, w, h], "area": w * h}
    return anh, nhan


def tao_coco(cac_muc):
    """Gom các cặp ảnh, nhãn thành nội dung COCO với id ảnh duy nhất."""
    images, annotations, ids = [], [], set()
    for anh, nhan in cac_muc:
        if anh["id"] in ids:
            raise ValueError(f"Trùng id ảnh Penn: {anh['file_name']}.")
        ids.add(anh["id"])
        images.append(anh)
        annotations.append(nhan)
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "person"}]}


def _ghi_file(path, data):
    """Ghi qua file tạm cùng thư mục để lần chạy sau không gặp file chép dở."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tam = Path(file.name)
    try:
        tam.write_bytes(data)
        tam.replace(path)
    finally:
        tam.unlink(missing_ok=True)


def _lay_khung(clip, moi, detector, thu_muc_anh, dem):
    seq_id = Path(clip.path).name
    seq = load_sequence(seq_id)
    # Đối chiếu cờ gốc của Penn với manifest trước khi đọc hoặc chép ảnh.
    assert clip.official_split == seq["official_split"] == "train", f"{seq_id} không thuộc Penn train."
    for t in range(0, len(seq["frames"]), moi):
        if t >= len(seq["bbox_valid"]) or not seq["bbox_valid"][t] or not np.isfinite(seq["bbox"][t]).all():
            dem["hop_loi"] += 1
            continue
        goc = seq["frames"][t]
        anh = doc_anh_unicode(goc)
        h, w = anh.shape[:2]
        hop = np.clip(seq["bbox"][t], 0, [w, h, w, h])
        if (hop[2:] - hop[:2] < 8).any():
            dem["hop_loi"] += 1
            continue
        # Penn chỉ gán nhãn người tập, nên bỏ khung để người khác không bị học thành nền.
        if detector is not None and co_nguoi_khac(hop, detector.detect(anh)):
            dem["nguoi_khac"] += 1
            continue
        ten = f"{seq_id}_{t:04d}.jpg"
        dich = thu_muc_anh / ten
        if not dich.is_file():
            _ghi_file(dich, goc.read_bytes())
        dem["lay"] += 1
        yield tao_muc_coco(int(seq_id) * 10000 + t, ten, w, h, hop)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tạo tập ảnh Penn train cho detector người.")
    parser.add_argument("--moi", type=int, default=3, help="Lấy một khung mỗi N khung.")
    parser.add_argument("--ckpt", type=Path, default=data_root() / "models" / "detector" / "run1" / "best.pth")
    parser.add_argument("--khong-loc", action="store_true", help="Bỏ bước lọc người đứng xem bằng detector.")
    args = parser.parse_args(argv)
    if args.moi < 1:
        parser.error("--moi phải từ 1 trở lên.")

    penn = read_manifest(data_root() / "manifests" / "penn_action.csv")
    train = [clip for clip in penn if clip.official_split == "train"]
    nhom_test = {clip.group for clip in penn if clip.official_split == "test"}
    assert nhom_test.isdisjoint(clip.group for clip in train), "Trùng nhóm Penn train/test."

    cache = cache_dir("penn_det")
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < 1024**3:
        raise OSError(f"Ổ chứa {cache} phải còn trống ít nhất 1 GiB.")
    thu_muc_anh = cache / "train"
    thu_muc_anh.mkdir(exist_ok=True)
    detector = None if args.khong_loc else PersonDetector.load(args.ckpt, "cpu")

    cac_muc = []
    theo_lop = defaultdict(Counter)
    for clip in train:
        cac_muc.extend(_lay_khung(clip, args.moi, detector, thu_muc_anh, theo_lop[clip.label]))
    coco = tao_coco(cac_muc)
    file_nhan = cache / "annotations_train.json"
    _ghi_file(file_nhan, json.dumps(coco, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    for lop, dem in sorted(theo_lop.items()):
        print(f"{lop}: lấy {dem['lay']}, bỏ vì người khác {dem['nguoi_khac']}, bỏ vì hộp lỗi {dem['hop_loi']}.")
    tong_byte = file_nhan.stat().st_size + sum(p.stat().st_size for p in thu_muc_anh.glob("*.jpg"))
    print(f"Tổng {len(cac_muc)} khung. Dung lượng {tong_byte / 1e6:.1f} MB ({cache}).")


if __name__ == "__main__":
    main()
