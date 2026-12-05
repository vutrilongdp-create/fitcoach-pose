"""Kiểm tra transforms + dataset top-down (P04).

Chấm toạ độ đã biết trên ảnh giả: sau augment (xoay/co giãn), toạ độ khớp
trùng vị trí chấm ±1.5 px; lật đổi đúng trái↔phải; khớp ngoài khung / vis=0
→ weight 0; meta affine nghịch đảo đưa điểm về ảnh gốc ±1 px.
"""

import json

import cv2
import numpy as np
import pytest
import torch

from fitcoach.pose.codecs import HeatmapCodec, RegressionCodec, SimCCCodec
from fitcoach.pose.dataset import (
    PoseDataset,
    doc_anh_unicode,
    items_from_coco_crops,
    items_from_penn,
)
from fitcoach.pose.keypoints import FLIP_PAIRS
from fitcoach.pose.transforms import (
    TopDownAugment,
    affine_points,
    bbox_to_center_scale,
    get_affine,
)


def _tao_anh_cham(cham, W=128, H=96):
    """Ảnh đen + chấm tròn (BGR: đỏ, xanh lá) tại toạ độ cho trước."""
    anh = np.zeros((H, W, 3), dtype=np.uint8)
    mau = [(0, 0, 255), (0, 255, 0)]
    for (x, y), m in zip(cham, mau):
        cv2.circle(anh, (int(round(x)), int(round(y))), 3, m, -1)
    return anh


def _centroid(anh, mau_bgr):
    """Tâm khối các pixel gần đúng màu BGR cho trước → (x, y)."""
    b, g, r = anh[:, :, 0], anh[:, :, 1], anh[:, :, 2]
    if mau_bgr == "do":
        mat_na = (r > 150) & (g < 100) & (b < 100)
    else:
        mat_na = (g > 150) & (r < 100) & (b < 100)
    toa_do = np.column_stack(np.nonzero(mat_na))[:, ::-1]  # (y, x) → (x, y)
    assert toa_do.shape[0] > 0, "Không tìm thấy chấm màu"
    return toa_do.mean(axis=0)


# ---------------------------------------------------------------------------
# transforms: affine khớp với warp ảnh
# ---------------------------------------------------------------------------


def test_diem_trung_tam_theo_affine_dung_vi_tri_cham():
    """Sau xoay/co giãn, toạ độ khớp trùng vị trí chấm ±1.5 px."""
    W, H = 128, 96
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[5] = (30, 40, 1)  # chấm đỏ
    kps[6] = (90, 60, 1)  # chấm xanh lá
    anh = _tao_anh_cham([(30, 40), (90, 60)], W, H)
    aug = TopDownAugment(
        rot=30, scale=(0.9, 0.9), flip_p=0.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([10, 8, 118, 88], aspect=W / H, padding=1.0)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (W, H), np.random.default_rng(0))
    c_do = _centroid(img_out, "do")
    c_xanh = _centroid(img_out, "xanh")
    assert np.linalg.norm(c_do - kps_out[5, :2]) < 1.5
    assert np.linalg.norm(c_xanh - kps_out[6, :2]) < 1.5


def test_lat_doi_dung_trai_phai():
    """Lật với bbox LỆCH TÂM: vai trái mới đè đúng chấm của vai phải cũ."""
    W, H = 128, 96
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    # người lệch tâm: toàn bộ khớp nằm trong bbox [70..120]×[22..73]
    kps[5] = (80, 40, 1)  # vai trái — chấm đỏ
    kps[6] = (110, 40, 1)  # vai phải — chấm xanh lá
    for i in range(17):
        if i not in (5, 6):
            kps[i] = (72 + (i * 3) % 45, 25 + (i * 5) % 45, 1.0)
    anh = _tao_anh_cham([(80, 40), (110, 40)], W, H)
    aug = TopDownAugment(
        rot=0, scale=(1.0, 1.0), flip_p=1.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([70, 20, 120, 75], aspect=W / H, padding=1.0)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (W, H), np.random.default_rng(1))
    assert meta["flip"] is True
    # người lệch tâm vẫn nằm trọn trong cửa sổ cắt sau lật (center được phản xạ)
    assert bool((kps_out[:, 2] > 0).all())
    c_do = _centroid(img_out, "do")
    c_xanh = _centroid(img_out, "xanh")
    # vai trái MỚI (kps 5) phải nằm đúng chấm xanh (vai phải cũ đã đảo x)
    assert np.linalg.norm(c_xanh - kps_out[5, :2]) < 1.5
    # vai phải MỚI (kps 6) phải nằm đúng chấm đỏ (vai trái cũ đã đảo x)
    assert np.linalg.norm(c_do - kps_out[6, :2]) < 1.5


def _doi_cap_khops(diem: np.ndarray) -> np.ndarray:
    """Đổi cặp L/R theo FLIP_PAIRS (không đảo toạ độ — dùng khi hoàn tác slot)."""
    ket_qua = diem.copy()
    for i, j in FLIP_PAIRS:
        ket_qua[[i, j]] = ket_qua[[j, i]]
    return ket_qua


def test_meta_affine_nghich_dao_ve_anh_goc_khong_lat():
    """meta affine nghịch đảo đưa toạ độ output về ảnh gốc ±1 px."""
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[5] = (30, 40, 1)
    kps[6] = (90, 60, 1)
    kps[8] = (110, 20, 1)
    anh = np.zeros((96, 128, 3), dtype=np.uint8)
    aug = TopDownAugment(
        rot=30, scale=(1.0, 1.0), flip_p=0.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([10, 8, 118, 88], aspect=128 / 96, padding=1.0)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (128, 96), np.random.default_rng(3))
    diem_ve = affine_points(kps_out[:, :2], meta["affine_inv"])
    assert np.abs(diem_ve - kps[:, :2]).max() < 1.0


def test_meta_affine_nghich_dao_co_lat_ve_anh_goc():
    """Có lật (bbox lệch tâm): affine_inv đưa thẳng về ảnh GỐC; đổi cặp lần nữa
    về đúng slot khớp gốc ±1 px."""
    W, H = 128, 96
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[5] = (80, 40, 1)   # vai trái
    kps[6] = (110, 60, 1)  # vai phải
    anh = np.zeros((H, W, 3), dtype=np.uint8)
    aug = TopDownAugment(
        rot=0, scale=(1.0, 1.0), flip_p=1.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([70, 20, 120, 75], aspect=W / H, padding=1.0)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (W, H), np.random.default_rng(4))
    assert meta["flip"] is True
    diem_ve = affine_points(kps_out[:, :2], meta["affine_inv"])
    # affine_inv đưa về vị trí gốc của khớp ĐỐI XỨNG (vì slot đã đổi cặp khi lật)
    assert np.abs(diem_ve[5, :2] - kps[6, :2]).max() < 1.0
    assert np.abs(diem_ve[6, :2] - kps[5, :2]).max() < 1.0
    # đổi cặp lần nữa → đúng slot gốc ±1 px (không cần đảo x — đã gộp trong ma trận)
    goc = _doi_cap_khops(diem_ve)
    assert np.abs(goc - kps[:, :2]).max() < 1.0


def _kps_trong_bbox(bbox, rng):
    """17 khớp ngẫu nhiên bên trong bbox (đều quanh tâm)."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    kps = np.zeros((17, 3))
    for i in range(17):
        dx = rng.uniform(-0.15, 0.15) * (x2 - x1)
        dy = rng.uniform(-0.15, 0.15) * (y2 - y1)
        kps[i] = (cx + dx, cy + dy, 1.0)
    return kps


def test_checker_640x480_bbox_lech_tam_lat():
    """Đặc tả checker: 640×480, bbox [420,100,600,440], flip_p=1, rot 0, scale 1 —
    (a) mọi khớp vis > 0, (b) chấm vai trái gốc trùng kps_out vai PHẢI ±1.5 px."""
    W, H = 640, 480
    rng = np.random.default_rng(5)
    kps = _kps_trong_bbox([420, 100, 600, 440], rng)
    kps[5] = (450, 150, 1)  # vai trái — chấm đỏ
    kps[6] = (570, 150, 1)  # vai phải
    anh = np.zeros((H, W, 3), dtype=np.uint8)
    cv2.circle(anh, (450, 150), 3, (0, 0, 255), -1)
    aug = TopDownAugment(
        rot=0, scale=(1.0, 1.0), flip_p=1.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([420, 100, 600, 440], aspect=192 / 256, padding=1.25)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (192, 256), np.random.default_rng(6))
    assert meta["flip"] is True
    # (a) mọi khớp còn trong khung → vis > 0 (center đã phản xạ theo ảnh)
    assert bool((kps_out[:, 2] > 0).all())
    # (b) chấm vai trái gốc (450,150) → sau lật+warp trùng kps_out vai PHẢI (slot 6)
    c_do = _centroid(img_out, "do")
    assert np.linalg.norm(c_do - kps_out[6, :2]) < 1.5


def test_checker_640x480_lat_rot30_scale09():
    """Biến thể checker: rot 30 + scale 0.9 có lật — khớp quanh tâm bbox vẫn
    đầy đủ vis, chấm vai trái gốc vẫn bám đúng slot vai phải."""
    W, H = 640, 480
    rng = np.random.default_rng(7)
    kps = _kps_trong_bbox([450, 150, 570, 390], rng)  # gọn quanh tâm bbox (510, 270)
    kps[5] = (450, 150, 1)  # vai trái — chấm đỏ
    kps[6] = (570, 150, 1)  # vai phải
    anh = np.zeros((H, W, 3), dtype=np.uint8)
    cv2.circle(anh, (450, 150), 3, (0, 0, 255), -1)
    aug = TopDownAugment(
        rot=30, scale=(0.9, 0.9), flip_p=1.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
    )
    center, scale = bbox_to_center_scale([420, 100, 600, 440], aspect=192 / 256, padding=1.25)
    img_out, kps_out, meta = aug(anh, kps, (center, scale), (192, 256), np.random.default_rng(8))
    assert meta["flip"] is True
    assert bool((kps_out[:, 2] > 0).all())
    c_do = _centroid(img_out, "do")
    assert np.linalg.norm(c_do - kps_out[6, :2]) < 1.5


def test_bbox_to_center_scale_chinh_ti_le_va_padding():
    center, scale = bbox_to_center_scale([0, 0, 80, 100], aspect=0.75, padding=1.25)
    assert np.allclose(center, [40.0, 50.0])
    # w/h = 0.8 > aspect 0.75 → h giãn về w/aspect, nhân padding
    assert np.allclose(scale, [80 * 1.25, (80 / 0.75) * 1.25])
    center2, scale2 = bbox_to_center_scale([0, 0, 60, 100], aspect=0.75, padding=1.25)
    # w/h = 0.6 < aspect → w giãn về h·aspect
    assert np.allclose(scale2, [75 * 1.25, 100 * 1.25])
    with pytest.raises(ValueError):
        bbox_to_center_scale([10, 10, 10, 50])  # bbox rỗng
    with pytest.raises(ValueError):
        bbox_to_center_scale([1, 2, 3])  # thiếu số


def test_get_affine_va_affine_points_nhat_quan():
    M = get_affine([64, 48], [108, 81], 25, (128, 96))
    M_inv = get_affine([64, 48], [108, 81], 25, (128, 96), inv=True)
    diem = np.array([[64.0, 48.0], [10.0, 20.0], [100.0, 80.0]])
    diem_out = affine_points(diem, M)
    # tâm bản vá → tâm output
    assert np.allclose(diem_out[0], [64.0, 48.0], atol=1e-6)
    # ra→về đúng nguyên bản (float64)
    assert np.allclose(affine_points(diem_out, M_inv), diem, atol=1e-9)
    with pytest.raises(ValueError):
        affine_points(np.zeros((17, 3)), M)  # sai số cột
    with pytest.raises(ValueError):
        affine_points(np.zeros((17, 2)), np.eye(3)[:, :2])  # M sai hình


# ---------------------------------------------------------------------------
# dataset: cấu trúc, weight, meta
# ---------------------------------------------------------------------------


def _tao_item_anh(tmp_path, ten="anh_0.png", W=128, H=96):
    thu_muc = tmp_path / "du_lieu"
    thu_muc.mkdir(exist_ok=True)
    anh = np.zeros((H, W, 3), dtype=np.uint8)
    tap_tin = thu_muc / ten
    cv2.imencode(".png", anh)[1].tofile(str(tap_tin))
    return tap_tin


def test_pose_dataset_cau_truc_ba_codec(tmp_path):
    tap_tin = _tao_item_anh(tmp_path)
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[:, 0] = np.linspace(10, 110, 17)
    kps[:, 1] = np.linspace(8, 88, 17)
    items = [{"image_path": str(tap_tin), "keypoints": kps, "bbox": [10, 8, 110, 88]}]
    # heatmap
    ds = PoseDataset(
        items, HeatmapCodec((96, 128), (24, 32)), input_size=(96, 128), train=False
    )
    s = ds[0]
    assert s["image"].shape == (3, 96, 128) and s["image"].dtype == torch.float32
    assert s["heatmap"].shape == (17, 24, 32)
    assert s["weight"].shape == (17,) and float(s["weight"].max()) == 1.0
    assert s["meta"]["affine_inv"].shape == (2, 3)
    assert s["meta"]["image_path"] == str(tap_tin)
    assert s["meta"]["flip"] is False
    # chuẩn hoá ImageNet: nền đen → giá trị âm, pixel sáng hơn mean → dương
    assert float(s["image"].min()) < 0.0
    # simcc
    ds2 = PoseDataset(
        items, SimCCCodec((96, 128), 2.0, 6.0), input_size=(96, 128), train=False
    )
    s2 = ds2[0]
    assert s2["x_target"].shape == (17, 256)  # W·k = 128·2
    assert s2["y_target"].shape == (17, 192)  # H·k = 96·2
    # regression
    ds3 = PoseDataset(
        items, RegressionCodec((96, 128)), input_size=(96, 128), train=False
    )
    s3 = ds3[0]
    assert s3["target"].shape == (17, 2)
    assert bool((s3["target"] >= 0).all()) and bool((s3["target"] <= 1).all())


def test_khop_ngoai_khung_va_vis0_weight_0(tmp_path):
    """Khớp ngoài khung (cả từ đầu lẫn do augment) → vis 0 → weight 0."""
    tap_tin = _tao_item_anh(tmp_path)
    kps = np.zeros((17, 3))
    kps[:, 2] = 1.0
    kps[5] = (64, 48, 1)   # tâm bbox — luôn trong khung
    kps[6] = (-50, 48, 1)  # ngoài khung nguồn → sau augment vẫn ngoài (|rot| ≤ 30)
    kps[7] = (64, 48, 0)   # vis = 0 từ đầu
    items = [{"image_path": str(tap_tin), "keypoints": kps, "bbox": [10, 8, 118, 88]}]
    ds = PoseDataset(
        items,
        HeatmapCodec((96, 128), (24, 32)),
        input_size=(96, 128),
        train=True,
        augment=TopDownAugment(
            rot=30, scale=(1.0, 1.0), flip_p=0.0, color_p=0.0, blur_p=0.0, occlusion_p=0.0
        ),
        rng=np.random.default_rng(2),
    )
    s = ds[0]
    wt = s["weight"].numpy()
    assert wt[5] == 1.0
    assert wt[6] == 0.0
    assert wt[7] == 0.0
    assert s["heatmap"].shape == (17, 24, 32)


def test_doc_anh_unicode(tmp_path):
    thu_muc = tmp_path / "thư mục ảnh"
    thu_muc.mkdir()
    anh = np.full((96, 128, 3), 128, dtype=np.uint8)
    tap_tin = thu_muc / "ảnh khung 0.png"
    cv2.imencode(".png", anh)[1].tofile(str(tap_tin))
    doc = doc_anh_unicode(tap_tin)
    assert doc.shape == (96, 128, 3)
    assert int(doc.mean()) == 128


# ---------------------------------------------------------------------------
# items_from_coco_crops / items_from_penn
# ---------------------------------------------------------------------------


def test_items_from_coco_crops_list_va_coco(tmp_path):
    goc = tmp_path / "crops"
    goc.mkdir()
    anh = np.zeros((96, 128, 3), dtype=np.uint8)
    cv2.imencode(".png", anh)[1].tofile(str(goc / "a_0.png"))
    kps = np.zeros((17, 3))
    kps[:, 0] = np.linspace(10, 110, 17)
    kps[:, 1] = np.linspace(8, 88, 17)
    kps[:, 2] = 2  # COCO: visible
    flat = kps.reshape(-1).tolist()
    # dạng list
    duong = goc / "annotations.json"
    duong.write_text(
        json.dumps([{"file": "a_0.png", "keypoints": flat, "bbox": [10, 8, 110, 88]}]),
        encoding="utf-8",
    )
    items = items_from_coco_crops(duong)
    assert items[0]["image_path"] == str(goc / "a_0.png")
    assert items[0]["keypoints"].shape == (17, 3)
    assert np.allclose(items[0]["bbox"], [10, 8, 110, 88])
    # dạng COCO
    duong2 = goc / "coco.json"
    duong2.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a_0.png"}],
                "annotations": [{"image_id": 1, "keypoints": flat, "bbox": [10, 8, 110, 88]}],
            }
        ),
        encoding="utf-8",
    )
    items2 = items_from_coco_crops(duong2)
    assert items2[0]["image_path"] == str(goc / "a_0.png")
    # bbox thiếu → suy từ keypoints
    duong3 = goc / "ko_bbox.json"
    duong3.write_text(json.dumps([{"file": "a_0.png", "keypoints": flat}]), encoding="utf-8")
    items3 = items_from_coco_crops(duong3)
    assert items3[0]["bbox"].shape == (4,)
    assert items3[0]["bbox"][0] < 10  # có đệm ra ngoài điểm ngoài cùng


def test_items_from_penn_fallback():
    rng = np.random.default_rng(0)
    joints = rng.uniform(0, 100, (2, 13, 2))
    records = [{"frames": ["f0.png", "f1.png"], "joints": joints}]
    items = items_from_penn(records)
    assert len(items) == 2
    # head Penn (0) → nose COCO; l_shoulder Penn (1) → COCO 5
    assert np.allclose(items[0]["keypoints"][0, :2], joints[0, 0])
    assert np.allclose(items[0]["keypoints"][5, :2], joints[0, 1])
    assert items[0]["keypoints"].shape == (17, 3)
    assert items[0]["keypoints"][1, 2] == 0.0  # mắt/tai thiếu → vis 0
    assert items[0]["bbox"].shape == (4,)
    # một khung: joints (13, 2)
    items1 = items_from_penn([{"frames": ["f0.png"], "joints": joints[0]}])
    assert len(items1) == 1 and items1[0]["keypoints"].shape == (17, 3)
    # số khung khác số mảng joints → lỗi
    with pytest.raises(ValueError):
        items_from_penn([{"frames": ["f0.png"], "joints": joints}])
