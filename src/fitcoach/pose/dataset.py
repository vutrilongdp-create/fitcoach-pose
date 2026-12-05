"""Dataset top-down cho pose: đọc ảnh, cắt/affine quanh người, encode target.

Item đầu vào: dict với khoá ``image_path`` (đường dẫn ảnh), ``keypoints``
(17, 3) toạ độ pixel ảnh gốc (x, y, vis/conf), ``bbox`` (x1, y1, x2, y2).

``PoseDataset.__getitem__`` trả về dict:
- ``image``: tensor (3, H, W) float32, RGB chuẩn hoá ImageNet
  (mean/std của torchvision ImageNet — SUY LUẬN, phiếu ghi "chuẩn hoá ImageNet"
  không liệt kê hằng số);
- target của codec: heatmap codec → ``"heatmap" (17, h, w)``; SimCC →
  ``"x_target" (17, W·k)`` + ``"y_target" (17, H·k)``; hồi quy → ``"target"
  (17, 2)`` chuẩn hoá [0, 1];
- ``weight``: (17,) float32 từ codec;
- với SimCC, ``x_target_lr``, ``y_target_lr`` và ``weight_lr`` là đích đổi
  chéo hai bên nếu ``bat_bien_lr`` đúng (mẫu Penn), còn lại giống đích gốc;
- ``meta``: ``affine_inv`` (2, 3) đưa toạ độ output thẳng về toạ độ ẢNH GỐC
  (phản xạ lật đã gộp trong ma trận), ``image_path``, ``flip`` (cờ cho biết
  cần đổi cặp L/R khi đối chiếu khớp theo slot).

Ảnh đọc an toàn đường dẫn Unicode (np.fromfile + cv2.imdecode — KINH_NGHIEM.md §B).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from fitcoach.pose.codecs import HeatmapCodec, RegressionCodec, SimCCCodec
from fitcoach.pose.transforms import (
    TopDownAugment,
    affine_points,
    bbox_to_center_scale,
    get_affine,
)

__all__ = [
    "MEAN_IMAGENET",
    "STD_IMAGENET",
    "doc_anh_unicode",
    "PoseDataset",
    "items_from_coco_crops",
    "items_from_penn",
]

MEAN_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def doc_anh_unicode(duong_dan) -> np.ndarray:
    """Đọc ảnh BGR an toàn đường dẫn Unicode trên Windows."""
    du_lieu = np.fromfile(str(duong_dan), dtype=np.uint8)
    anh = cv2.imdecode(du_lieu, cv2.IMREAD_COLOR)
    if anh is None:
        raise ValueError(f"Không đọc được ảnh: {duong_dan}")
    return anh


def _kps_tu_mang(mang: np.ndarray) -> np.ndarray:
    """Chuẩn hoá mảng keypoints 51 số (COCO) / 34 số (x, y) / (17, 3) → (17, 3)."""
    mang = np.asarray(mang, dtype=np.float64).reshape(-1)
    if mang.size == 51:
        return mang.reshape(17, 3)
    if mang.size == 34:
        return np.concatenate([mang.reshape(17, 2), np.ones((17, 1))], axis=1)
    if mang.size == 17 * 3:
        return mang.reshape(17, 3)
    raise ValueError(f"keypoints phải có 51 hoặc 34 số, nhận được {mang.size}")


def _bbox_tu_kps(kps: np.ndarray, ty_le_dem: float = 0.1) -> np.ndarray:
    """Suy bbox (x1,y1,x2,y2) từ khớp có vis > 0, đệm 10% kích thước."""
    diem = kps[kps[:, 2] > 0][:, :2]
    if diem.shape[0] == 0:
        raise ValueError("Không có khớp nào có vis > 0 để suy bbox")
    x1, y1 = diem.min(axis=0)
    x2, y2 = diem.max(axis=0)
    dem = max(x2 - x1, y2 - y1) * ty_le_dem
    return np.array([x1 - dem, y1 - dem, x2 + dem, y2 + dem])


class PoseDataset(Dataset):
    """Dataset pose top-down.

    ``items``: list item như mô tả module. ``codec``: một codec P02.
    ``train=True``: tăng cường qua ``TopDownAugment`` (truyền sẵn qua
    ``augment=`` hoặc để mặc định); ``train=False``: affine tất định
    (rot 0, hệ số 1) — dùng cho val/test. ``rng``: Generator với seed cố định
    (mặc định seed 0 — AGENTS.md luật seed); dùng num_workers=0 khi DataLoader
    trong test (KINH_NGHIEM.md §B).
    """

    def __init__(
        self,
        items,
        codec,
        input_size: tuple[int, int] = (256, 192),
        train: bool = True,
        padding: float = 1.25,
        augment: TopDownAugment | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.items = list(items)
        self.codec = codec
        self.input_size = (int(input_size[0]), int(input_size[1]))  # (H, W)
        self.train = bool(train)
        self.padding = float(padding)
        self.augment = augment
        self.rng = rng if rng is not None else np.random.default_rng(0)
        if self.augment is None and self.train:
            self.augment = TopDownAugment()
        self.out_wh = (self.input_size[1], self.input_size[0])  # (W, H)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        anh = doc_anh_unicode(item["image_path"])  # BGR
        kps = np.asarray(item["keypoints"], dtype=np.float64).reshape(17, 3).copy()
        center, scale = bbox_to_center_scale(
            item["bbox"],
            aspect=self.input_size[1] / self.input_size[0],
            padding=self.padding,
        )
        if self.train:
            anh_out, kps_out, meta_aug = self.augment(
                anh, kps, (center, scale), self.out_wh, self.rng
            )
        else:
            M = get_affine(center, scale, 0.0, self.out_wh)
            anh_out = cv2.warpAffine(
                anh, M.astype(np.float32), self.out_wh, flags=cv2.INTER_LINEAR
            )
            kps_xy = affine_points(kps[:, :2], M)
            vis = kps[:, 2].copy()
            trong_khung = (
                (kps_xy[:, 0] >= 0)
                & (kps_xy[:, 0] <= self.out_wh[0] - 1)
                & (kps_xy[:, 1] >= 0)
                & (kps_xy[:, 1] <= self.out_wh[1] - 1)
            )
            vis[~trong_khung] = 0.0
            kps_out = np.concatenate([kps_xy, vis[:, None]], axis=1)
            meta_aug = {
                "affine": M,
                "affine_inv": cv2.invertAffineTransform(
                    M.astype(np.float32)
                ).astype(np.float64),
                "flip": False,
            }

        # BGR → RGB, chuẩn hoá ImageNet
        anh_rgb = cv2.cvtColor(anh_out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        anh_rgb = (anh_rgb - MEAN_IMAGENET) / STD_IMAGENET
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(anh_rgb.transpose(2, 0, 1))
        ).float()

        them = {}
        if isinstance(self.codec, HeatmapCodec):
            nhom, wt = self.codec.encode(kps_out)
            targets = {"heatmap": torch.from_numpy(nhom)}
        elif isinstance(self.codec, SimCCCodec):
            xt, yt, wt = self.codec.encode(kps_out)
            targets = {
                "x_target": torch.from_numpy(xt),
                "y_target": torch.from_numpy(yt),
            }
            bat_bien_lr = item.get("nguon") == "penn"
            if bat_bien_lr:
                from fitcoach.pose.keypoints import doi_slot_trai_phai_than

                # Sau affine/lật, đổi slot của nhãn Penn để thử cả hai quy ước bên.
                xt_lr, yt_lr, wt_lr = self.codec.encode(doi_slot_trai_phai_than(kps_out))
                them = {"x_target_lr": torch.from_numpy(xt_lr),
                        "y_target_lr": torch.from_numpy(yt_lr),
                        "weight_lr": torch.from_numpy(np.asarray(wt_lr, dtype=np.float32))}
            else:
                them = {"x_target_lr": targets["x_target"],
                        "y_target_lr": targets["y_target"],
                        "weight_lr": torch.from_numpy(np.asarray(wt, dtype=np.float32))}
            them["bat_bien_lr"] = bat_bien_lr
        elif isinstance(self.codec, RegressionCodec):
            norm, wt = self.codec.encode(kps_out)
            targets = {"target": torch.from_numpy(norm)}
        else:
            raise ValueError(f"Codec không hỗ trợ: {type(self.codec)!r}")

        meta = {
            "affine_inv": meta_aug["affine_inv"],
            "image_path": str(item["image_path"]),
            "flip": bool(meta_aug.get("flip", False)),
        }
        return {
            "image": image_tensor,
            **targets,
            **them,
            "weight": torch.from_numpy(np.asarray(wt, dtype=np.float32)),
            "meta": meta,
        }


def items_from_coco_crops(annotation_json) -> list[dict]:
    """Đọc items từ json cắt người (định dạng D07).

    Chấp nhận hai dạng [SUY LUẬN — phiếu chỉ ghi "file, keypoints, ..."]:
    - list phần tử: ``{"file" / "image_path" / "file_name"`, ``keypoints`` (51
      số kiểu COCO hoặc 34 số hoặc (17, 3)), ``bbox`` (tuỳ chọn — thiếu thì suy
      từ keypoints), ``group`` hoặc ``file_name_goc`` (tuỳ chọn)};
    - dict kiểu COCO: ``{"images": [{"id", "file_name"}], "annotations":
      [{"image_id", "keypoints", "bbox"}]}``.
    Đường dẫn file tương đối giải theo thư mục chứa json. Visibility kiểu COCO
    (0/1/2) được giữ nguyên — codec P02 coi vis > 0 là có nhãn.
    """
    duong = Path(annotation_json)
    with open(duong, "r", encoding="utf-8") as f:
        du_lieu = json.load(f)
    goc = duong.parent
    items: list[dict] = []

    def _them(tap_tin, kps_raw, bbox_raw, nhom=None) -> None:
        if tap_tin is None:
            raise ValueError("Thiếu đường dẫn file của item")
        p = Path(tap_tin)
        if not p.is_absolute():
            p = goc / p
        kps = _kps_tu_mang(kps_raw)
        bbox = (
            np.asarray(bbox_raw, dtype=np.float64).reshape(4)
            if bbox_raw is not None
            else _bbox_tu_kps(kps)
        )
        item = {"image_path": str(p), "keypoints": kps, "bbox": bbox}
        if nhom is not None:
            item["group"] = str(nhom)
        items.append(item)

    if isinstance(du_lieu, dict) and "annotations" in du_lieu:
        images = {
            im.get("id"): (im.get("file_name") or im.get("file"))
            for im in du_lieu.get("images", [])
        }
        for ann in du_lieu["annotations"]:
            tap_tin = (
                images.get(ann.get("image_id"))
                or ann.get("file")
                or ann.get("file_name")
            )
            _them(tap_tin, ann.get("keypoints"), ann.get("bbox"), ann.get("group"))
    elif isinstance(du_lieu, list):
        for e in du_lieu:
            tap_tin = e.get("file") or e.get("image_path") or e.get("file_name")
            # D07 cắt từng người thành một file; giữ tên ảnh gốc để nhóm các crop cùng ảnh.
            _them(tap_tin, e.get("keypoints"), e.get("bbox"), e.get("group", e.get("file_name_goc")))
    else:
        raise ValueError("Định dạng json không nhận diện được (list hoặc kiểu COCO)")
    return items


def items_from_penn(records) -> list[dict]:
    """Chuyển records Penn Action thành items cho PoseDataset.

    Dùng ``fitcoach.data.penn_action`` NẾU có (import trong hàm — module có thể
    được lane dữ liệu thêm sau): nếu có hàm ``records_to_items`` thì gọi.
    Không có thì tự chuyển với quy ước [SUY LUẬN]: record = ``{"frames":
    [đường dẫn ảnh theo khung], "joints": (T, 13, 2) hoặc (13, 2), "bboxes":
    (T, 4) tuỳ chọn}`` — mỗi khung một item; joints 13 khớp Penn qua
    ``penn13_to_coco17`` (vis = 1); bbox thiếu → suy từ joints (đệm 10%).
    """
    try:
        from fitcoach.data import penn_action as mod_penn  # type: ignore
    except ImportError:
        mod_penn = None
    if mod_penn is not None and hasattr(mod_penn, "records_to_items"):
        return mod_penn.records_to_items(records)  # type: ignore[union-attr]

    from fitcoach.pose.keypoints import penn13_to_coco17

    items: list[dict] = []
    for rec in records:
        frames = rec["frames"]
        joints = np.asarray(rec["joints"], dtype=np.float64)
        if joints.ndim == 2:  # một khung: (13, 2)
            joints = joints[None]
        bboxes = rec.get("bboxes")
        if joints.shape[0] != len(frames):
            raise ValueError(
                f"Số khung ({len(frames)}) khác số mảng joints ({joints.shape[0]})"
            )
        for t, tap_tin in enumerate(frames):
            so_khop = joints.shape[1]
            kps17 = penn13_to_coco17(joints[t], np.ones(so_khop))
            if bboxes is not None:
                bbox = np.asarray(bboxes[t], dtype=np.float64).reshape(4)
            else:
                bbox = _bbox_tu_kps(np.concatenate([joints[t], np.ones((so_khop, 1))], axis=1))
            items.append(
                {"image_path": str(tap_tin), "keypoints": kps17, "bbox": bbox}
            )
    return items
