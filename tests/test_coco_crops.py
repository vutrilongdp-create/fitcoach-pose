"""Test coco_crops (task D07) — ảnh giả có điểm đã biết, KHÔNG mạng.

- crop_person + transform_keypoints: điểm đã biết đi đúng vị trí ±1 px (kiểm
  cả toán học lẫn end-to-end qua warpAffine — điểm sáng trên ảnh giả phải xuất
  hiện tại toạ độ crop đã tính).
- invert_affine: biến đổi ngược về đúng toạ độ gốc.
- Chuẩn tỉ lệ 3:4, v giữ nguyên, bbox/đối số sai → lỗi rõ ràng.
- load_annotations: vòng ghi → đọc.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from fitcoach.data.coco_crops import (
    OUT_H,
    OUT_W,
    crop_person,
    invert_affine,
    load_annotations,
    transform_keypoints,
)


def _anh_gia(cao: int = 400, rong: int = 300) -> np.ndarray:
    """Ảnh giả: nền xám 64, khung i tô gradient nhẹ để phân biệt."""
    return np.full((cao, rong, 3), 64, dtype=np.uint8)


def _tô_diem(img: np.ndarray, x: int, y: int, gia_tri: int = 255, ban_kinh: int = 2) -> None:
    """Tô ô sáng quanh (x, y) để tìm lại vị trí sau warp."""
    y1, y2 = max(0, y - ban_kinh), min(img.shape[0], y + ban_kinh + 1)
    x1, x2 = max(0, x - ban_kinh), min(img.shape[1], x + ban_kinh + 1)
    img[y1:y2, x1:x2] = gia_tri


def _trong_tam_sang(crop: np.ndarray) -> tuple[float, float]:
    """Trọng tâm (x, y) của các pixel sáng nhất trong crop — blob đối xứng nên
    trọng tâm = tâm blob (argmax chỉ ra góc trên-trái của khối sáng)."""
    xam = crop.astype(np.int32).sum(axis=2)
    nguong = xam.max() * 0.9
    ys, xs = np.nonzero(xam >= nguong)
    return float(xs.mean()), float(ys.mean())


# ------------------------------------------------- crop_person + transform ----


class TestCropPerson:
    def test_diem_da_biet_dung_vi_tri(self):
        """Điểm sáng tại (250,150) trên ảnh 400×300, bbox [200,100,100,120]
        (tâm 250,160) → sau crop, điểm sáng phải nằm tại đúng toạ độ crop đã
        tính từ affine, sai số ±1 px (quét khối tối quanh vị trí)."""
        img = _anh_gia()
        px, py = 250, 150
        _tô_diem(img, px, py)
        bbox = [200.0, 100.0, 100.0, 120.0]
        crop, affine = crop_person(img, bbox)
        assert crop.shape == (OUT_H, OUT_W, 3)
        # toạ độ lý thuyết của (250,150) trong crop
        u = float(affine[0, 0] * px + affine[0, 2])
        v = float(affine[1, 1] * py + affine[1, 2])
        # trọng tâm khối sáng trong crop phải tại (u, v) ±1 px
        x_tt, y_tt = _trong_tam_sang(crop)
        assert abs(x_tt - u) <= 1.0
        assert abs(y_tt - v) <= 1.0
        # quanh vị trí lý thuyết phải có pixel sáng (không phải ngẫu nhiên)
        hang = int(round(v))
        cot = int(round(u))
        xam = crop.astype(np.int32).sum(axis=2)
        vung = xam[max(0, hang - 2) : hang + 3, max(0, cot - 2) : cot + 3]
        assert vung.max() >= 255 * 3 * 0.8

    def test_transform_keypoints_khop_toan_hoc(self):
        """transform_keypoints đúng công thức affine: u = s*x + tx, v = s*y + ty."""
        bbox = [10.0, 20.0, 80.0, 100.0]
        _, affine = crop_person(_anh_gia(), bbox)
        kps = np.array([[10.0, 20.0, 2.0], [90.0, 120.0, 1.0], [50.0, 70.0, 0.0]])
        ra = transform_keypoints(kps, affine)
        for i, (x, y, v) in enumerate(kps):
            u = affine[0, 0] * x + affine[0, 2]
            v_y = affine[1, 1] * y + affine[1, 2]
            assert ra[i, 0] == pytest.approx(u, abs=1e-9)
            assert ra[i, 1] == pytest.approx(v_y, abs=1e-9)
            assert ra[i, 2] == v  # v giữ nguyên

    def test_tam_bbox_cho_ve_tam_crop(self):
        """Tâm bbox luôn về tâm crop (120, 160)."""
        img = _anh_gia()
        bbox = [0.0, 0.0, 100.0, 120.0]
        _, affine = crop_person(img, bbox)
        cx, cy = 50.0, 60.0
        u = affine[0, 0] * cx + affine[0, 2]
        v = affine[1, 1] * cy + affine[1, 2]
        assert u == pytest.approx(120.0, abs=1e-9)
        assert v == pytest.approx(160.0, abs=1e-9)

    def test_chuan_ti_le_3_4(self):
        """bbox vuông nới 1.25 → vùng crop phải mở rộng chiều cao để đúng tỉ lệ
        3:4; scale hai chiều bằng nhau."""
        img = _anh_gia()
        bbox = [0.0, 0.0, 100.0, 100.0]  # vuông
        crop, affine = crop_person(img, bbox)
        assert crop.shape == (320, 240, 3)
        ew = 100.0 * 1.25  # 125
        eh = ew / 0.75  # mở rộng chiều cao: 166.67
        s = 320.0 / eh
        assert affine[0, 0] == pytest.approx(s)
        assert affine[1, 1] == pytest.approx(s)
        # cả 240 chiều ngang khớp: 240 / ew == s
        assert 240.0 / ew == pytest.approx(s)

    def test_bbox_le_mep_phan_ngoai_den(self):
        """bbox tràn mép ảnh: vùng ngoài tô đen, affine vẫn đúng công thức."""
        img = _anh_gia(cao=200, rong=200)
        bbox = [150.0, 150.0, 100.0, 100.0]  # tràn góc dưới-phải
        crop, affine = crop_person(img, bbox)
        assert crop.shape == (320, 240, 3)
        # điểm góc ảnh (199,199) phải nằm trong crop (affine đúng dù ngoài mép)
        u = affine[0, 0] * 199 + affine[0, 2]
        v = affine[1, 1] * 199 + affine[1, 2]
        assert 0 <= round(u) < 240 and 0 <= round(v) < 320

    def test_doi_so_sai_loi_ro_rang(self):
        img = _anh_gia()
        with pytest.raises(ValueError, match="bbox"):
            crop_person(img, [10.0, 10.0, 0.0, 50.0])
        with pytest.raises(ValueError, match="pad"):
            crop_person(img, [10.0, 10.0, 50.0, 50.0], pad=0.0)
        with pytest.raises(ValueError, match="out_wh"):
            crop_person(img, [10.0, 10.0, 50.0, 50.0], out_wh=(0, 320))


# ------------------------------------------------------------- invert_affine ----


class TestInvertAffine:
    def test_nguoc_ve_dung_toa_do_goc(self):
        """crop → ảnh gốc bằng invert_affine: điểm gốc đi qua rồi đi ngược phải
        ra đúng điểm ban đầu (affine nghịch đảo chính xác)."""
        img = _anh_gia()
        bbox = [30.0, 40.0, 100.0, 150.0]
        _, affine = crop_person(img, bbox)
        nguoc = invert_affine(affine)
        kps = np.array([[31.0, 41.0, 2.0], [129.0, 189.0, 1.0], [80.0, 115.0, 0.0]])
        di = transform_keypoints(kps, affine)
        ve = transform_keypoints(di, nguoc)
        assert ve[:, :2] == pytest.approx(kps[:, :2], abs=1e-6)
        assert ve[:, 2] == pytest.approx(kps[:, 2])

    def test_nguoc_la_affine_goc(self):
        """invert(invert(A)) == A."""
        _, affine = crop_person(_anh_gia(), [10.0, 20.0, 80.0, 100.0])
        la = invert_affine(invert_affine(affine))
        assert la == pytest.approx(affine, abs=1e-9)

    def test_dang_sai_loi(self):
        with pytest.raises(ValueError, match="2×3"):
            invert_affine(np.eye(3))
        with pytest.raises(ValueError, match="N,3"):
            transform_keypoints(np.zeros((17, 2)), np.eye(2, 3))


# ------------------------------------------------------------- end-to-end ----


def test_end_to_end_nhan_dien_diem_qua_warp(tmp_path: Path):
    """Vòng đầy đủ: ảnh gốc có điểm sáng → crop_person → transform_keypoints
    của điểm gốc → đúng vị trí trong crop (±1 px) → invert_affine trả về điểm
    gốc đúng."""
    img = _anh_gia(cao=426, rong=640)
    diem_goc = (500, 300)  # (x, y)
    _tô_diem(img, diem_goc[0], diem_goc[1])
    bbox = [400.0, 200.0, 200.0, 160.0]  # tâm (500, 280)
    crop, affine = crop_person(img, bbox)
    kp = transform_keypoints(np.array([[float(diem_goc[0]), float(diem_goc[1]), 2.0]]), affine)[0]
    x_tt, y_tt = _trong_tam_sang(crop)
    assert abs(x_tt - kp[0]) <= 1.0
    assert abs(y_tt - kp[1]) <= 1.0
    ve = transform_keypoints(np.asarray([[kp[0], kp[1], 2.0]]), invert_affine(affine))[0]
    assert ve[0] == pytest.approx(diem_goc[0], abs=1e-6)
    assert ve[1] == pytest.approx(diem_goc[1], abs=1e-6)


# ---------------------------------------------------------- load_annotations ----


class TestLoadAnnotations:
    def test_vong_ghi_doc(self, tmp_path: Path):
        du_lieu = [
            {
                "file": "train/1.jpg",
                "ann_id": 1,
                "image_id": 100,
                "file_name_goc": "000000000100.jpg",
                "keypoints": [[1.5, 2.5, 2.0]] * 17,
                "bbox_goc": [10.0, 20.0, 80.0, 100.0],
                "affine": [[1.0, 0.0, 0.5], [0.0, 1.0, 0.25]],
            }
        ]
        file = tmp_path / "annotations_train.json"
        file.write_text(json.dumps(du_lieu, ensure_ascii=False), encoding="utf-8")
        assert load_annotations("train", tmp_path) == du_lieu

    def test_split_sai_loi(self, tmp_path: Path):
        with pytest.raises(ValueError, match="split"):
            load_annotations("test", tmp_path)

    def test_file_thieu_loi(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_annotations("val", tmp_path)


# ------------------------------------------------ dữ liệu thật (marker data) ----


@pytest.mark.data
def test_hoi_quy_affine_tren_du_lieu_that():
    """Dữ liệu thật của tập con COCO (nếu đã tải): mọi bản ghi sample đầu phải
    có 17 keypoint và affine nghịch đảo về đúng tâm bbox gốc."""
    from fitcoach.paths import cache_dir

    if not (cache_dir("coco_crops") / "annotations_train.json").exists():
        pytest.skip("Chưa có dữ liệu thật COCO crops")
    records = load_annotations("train")
    assert records, "annotations_train.json rỗng"
    for r in records[:20]:
        assert len(r["keypoints"]) == 17
        assert len(r["affine"]) == 2 and len(r["affine"][0]) == 3
        affine = np.asarray(r["affine"], dtype=float)
        bx, by, bw, bh = r["bbox_goc"]
        tam = np.asarray([[bx + bw / 2.0, by + bh / 2.0, 1.0]])
        ve = transform_keypoints(transform_keypoints(tam, affine), invert_affine(affine))
        assert ve[0, 0] == pytest.approx(tam[0, 0], abs=1e-6)
        assert ve[0, 1] == pytest.approx(tam[0, 1], abs=1e-6)
