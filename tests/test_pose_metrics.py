"""Kiểm tra metric pose (P06): PCK, MAE góc, OKS-AP.

Nghiệm thu: pred = GT → PCK 1.0, MAE 0; lệch đúng ngưỡng → PCK tính đúng;
khớp vis 0 bị bỏ; OKS-AP = 1.0 khi pred trùng khớp GT (json tạm).
"""

import json
import math

import numpy as np
import pytest

from fitcoach.pose.metrics import angle_mae, oks_ap, pck


def _gt_co_dinh() -> np.ndarray:
    """17 khớp gt cố định, phân bố hợp lệ trong khung 640×480."""
    rng = np.random.default_rng(0)
    gt = np.zeros((1, 17, 3))
    gt[:, :, 0] = rng.uniform(50, 550, (1, 17))
    gt[:, :, 1] = rng.uniform(50, 400, (1, 17))
    gt[:, :, 2] = 1.0
    return gt


# ---------------------------------------------------------------------------
# pck
# ---------------------------------------------------------------------------


def test_pck_pred_bang_gt_la_1_0():
    gt = _gt_co_dinh()
    vis = np.ones((1, 17))
    ket_qua = pck(gt[:, :, :2], gt[:, :, :2], vis, bbox=[[0, 0, 640, 480]])
    assert ket_qua["mean"] == pytest.approx(1.0)
    assert ket_qua["n"] == 17
    assert ket_qua["per_joint"] == pytest.approx(np.ones(17))


def test_pck_lech_dung_nguong_tinh_dung():
    """Lỗi ≤ thr × max cạnh bbox → đúng; lớn hơn → sai; biên ≤ tính đúng."""
    gt = np.zeros((1, 17, 3))
    gt[:, :, 2] = 1.0
    vis = np.ones((1, 17))
    bbox = [[0, 0, 100, 100]]  # max cạnh 100 → ngưỡng 0.2 × 100 = 20 px
    # khớp 0: lỗi đúng 20 px (≤ ngưỡng → đúng); khớp 1: lỗi 20.0001 px → sai
    pred = gt[:, :, :2].copy()
    pred[0, 0] = (20.0, 0.0)
    pred[0, 1] = (20.0001, 0.0)
    ket_qua = pck(pred, gt[:, :, :2], vis, bbox=bbox, thr=0.2)
    assert ket_qua["per_joint"][0] == pytest.approx(1.0)
    assert ket_qua["per_joint"][1] == pytest.approx(0.0)
    # các khớp còn lại pred == gt → đúng; mean = 16/17
    assert ket_qua["mean"] == pytest.approx(16 / 17)


def test_pck_khop_vis_0_bi_bo():
    gt = _gt_co_dinh()
    vis = np.ones((1, 17))
    vis[0, 0] = 0.0  # khớp 0 không có nhãn
    pred = gt[:, :, :2].copy()
    pred[0, 0] = (500.0, 500.0)  # lệch xa — nhưng vis 0 nên không bị phạt
    ket_qua = pck(pred, gt[:, :, :2], vis, bbox=[[0, 0, 640, 480]])
    assert ket_qua["n"] == 16  # chỉ 16 khớp được tính
    assert ket_qua["mean"] == pytest.approx(1.0)
    assert np.isnan(ket_qua["per_joint"][0])  # khớp 0 không có mẫu → NaN


def test_pck_norm_torso():
    """norm='torso': scale = khoảng cách vai trái (5) – hông phải (12)."""
    gt = np.zeros((1, 17, 3))
    gt[:, :, 2] = 1.0
    gt[0, 5] = (100.0, 100.0, 1.0)  # vai trái
    gt[0, 12] = (200.0, 200.0, 1.0)  # hông phải → torso = 100√2 ≈ 141.42
    vis = np.ones((1, 17))
    torso = 100 * math.sqrt(2)  # khoảng cách vai trái → hông phải ≈ 141.42 px
    pred = gt[:, :, :2].copy()
    pred[0, 3] = gt[0, 3, :2] + (torso, 0.0)  # lỗi đúng bằng torso, thr=1.0 → đúng
    pred[0, 4] = gt[0, 4, :2] + (torso + 1.0, 0.0)  # lỗi hơn ngưỡng → sai
    ket_qua = pck(pred, gt[:, :, :2], vis, thr=1.0, norm="torso")
    assert ket_qua["per_joint"][3] == pytest.approx(1.0)
    assert ket_qua["per_joint"][4] == pytest.approx(0.0)


def test_pck_bbox_tu_gt_khi_none():
    gt = _gt_co_dinh()
    vis = np.ones((1, 17))
    ket_qua = pck(gt[:, :, :2], gt[:, :, :2], vis, bbox=None, thr=0.2)
    # bbox suy từ GT (max cạnh > 0) → mọi khớp đúng → mean 1.0
    assert ket_qua["mean"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        pck(gt[:, :, :2], gt[:, :, :2], vis, norm="sai")


def test_pck_nhieu_mau_va_batch():
    rng = np.random.default_rng(1)
    N = 4
    gt = np.zeros((N, 17, 3))
    gt[:, :, 0] = rng.uniform(50, 550, (N, 17))
    gt[:, :, 1] = rng.uniform(50, 400, (N, 17))
    gt[:, :, 2] = 1.0
    vis = np.ones((N, 17))
    bbox = np.tile([0, 0, 640, 480], (N, 1))
    pred = gt[:, :, :2] + rng.uniform(0, 5, (N, 17, 2))  # lỗi nhỏ ≤ ngưỡng
    ket_qua = pck(pred, gt[:, :, :2], vis, bbox=bbox)
    assert ket_qua["n"] == N * 17
    assert ket_qua["mean"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# angle_mae
# ---------------------------------------------------------------------------


def test_angle_mae_pred_bang_gt_la_0():
    gt = _gt_co_dinh()
    gt[:, :, 2] = 1.0
    ket_qua = angle_mae(gt, gt)
    assert ket_qua["mean"] == pytest.approx(0.0)
    assert all(v == pytest.approx(0.0) for v in ket_qua["per_angle"].values())


def test_angle_mae_lech_goc_biet_truoc():
    """Góc khuỷu trái GT = 90°, pred = 60° → MAE l_elbow = 30°."""
    gt = np.zeros((1, 17, 3))
    gt[:, :, 2] = 1.0
    gt[0, 5] = (1.0, 0.0, 1.0)  # vai trái
    gt[0, 7] = (0.0, 0.0, 1.0)  # khuỷu trái (đỉnh)
    gt[0, 9] = (0.0, 1.0, 1.0)  # cổ tay trái → góc 90°
    pred = gt.copy()
    pred[0, 9] = (0.5, math.sqrt(3) / 2, 1.0)  # vector 60° → góc 60°
    ket_qua = angle_mae(pred, gt)
    assert ket_qua["per_angle"]["l_elbow"] == pytest.approx(30.0, abs=1e-6)
    # các góc của khớp (0,0) suy biến → NaN → bỏ khỏi mean
    assert math.isnan(ket_qua["per_angle"]["l_knee"])
    # góc còn có giá trị ngoài l_elbow: l_shoulder (11,5,7 thẳng hàng) = 0° ở
    # cả pred lẫn gt → lệch 0 → mean = (30 + 0) / 2
    assert ket_qua["per_angle"]["l_shoulder"] == pytest.approx(0.0, abs=1e-6)
    assert ket_qua["mean"] == pytest.approx(15.0, abs=1e-6)


def test_angle_mae_nan_buoc_khoi():
    """Mẫu 2 có khớp kém tin cậy → góc NaN → MAE chỉ tính mẫu hợp lệ."""
    gt = np.zeros((2, 17, 3))
    gt[:, :, 2] = 1.0
    for b in range(2):
        gt[b, 5] = (1.0, 0.0, 1.0)
        gt[b, 7] = (0.0, 0.0, 1.0)
        gt[b, 9] = (0.0, 1.0, 1.0)  # góc l_elbow 90°
    pred = gt.copy()
    pred[0, 9] = (1.0, 1.0, 1.0)  # mẫu 0: góc 45° → lệch 45°
    pred[1, 9, 2] = 0.1  # mẫu 1: conf thấp → góc NaN → bỏ
    ket_qua = angle_mae(pred, gt)
    # chỉ mẫu 0 được tính → MAE l_elbow = 45° (không bị mẫu NaN kéo về 22.5)
    assert ket_qua["per_angle"]["l_elbow"] == pytest.approx(45.0, abs=1e-6)


def test_angle_mae_sai_hinh_bao_loi():
    gt = np.zeros((1, 17, 3))
    with pytest.raises(ValueError):
        angle_mae(np.zeros((1, 16, 3)), gt)


# ---------------------------------------------------------------------------
# oks_ap
# ---------------------------------------------------------------------------


def _gt_json(tmp_path):
    """GT COCO nhỏ: 2 ảnh × 1 người, 17 khớp."""
    rng = np.random.default_rng(2)
    annotations = []
    for i, image_id in enumerate((1, 2)):
        kps = np.zeros((17, 3))
        kps[:, 0] = rng.uniform(50, 550, 17)
        kps[:, 1] = rng.uniform(50, 400, 17)
        kps[:, 2] = 2  # COCO visible
        annotations.append(
            {
                "id": i + 1,
                "image_id": image_id,
                "category_id": 1,
                "keypoints": kps.reshape(-1).tolist(),
                "bbox": [20.0, 20.0, 500.0, 350.0],
                "area": 500.0 * 350.0,
                "num_keypoints": 17,
                "iscrowd": 0,
            }
        )
        if i == 0:
            flat_1 = kps.reshape(-1).tolist()
        else:
            flat_2 = kps.reshape(-1).tolist()
    gt = {
        "images": [
            {"id": 1, "width": 640, "height": 480},
            {"id": 2, "width": 640, "height": 480},
        ],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "person", "keypoints": []}
        ],
        "annotations": annotations,
    }
    duong = tmp_path / "gt_pose.json"
    duong.write_text(json.dumps(gt), encoding="utf-8")
    return str(duong), flat_1, flat_2


def test_oks_ap_pred_trung_khop_la_1_0(tmp_path):
    duong_gt, flat_1, flat_2 = _gt_json(tmp_path)
    pred = [
        {
            "image_id": 1,
            "category_id": 1,
            "keypoints": flat_1,
            "score": 0.9,
            "bbox": [20.0, 20.0, 500.0, 350.0],
        },
        {
            "image_id": 2,
            "category_id": 1,
            "keypoints": flat_2,
            "score": 0.8,
            "bbox": [20.0, 20.0, 500.0, 350.0],
        },
    ]
    ket_qua = oks_ap(pred, duong_gt)
    assert ket_qua["AP"] == pytest.approx(1.0)
    assert ket_qua["AP50"] == pytest.approx(1.0)
    assert ket_qua["AP75"] == pytest.approx(1.0)
    assert ket_qua["AR"] == pytest.approx(1.0)


def test_oks_ap_rong_tra_nan(tmp_path):
    duong_gt, _, _ = _gt_json(tmp_path)
    ket_qua = oks_ap([], duong_gt)  # không có dự đoán → NaN, không crash
    assert math.isnan(ket_qua["AP"])
    assert math.isnan(ket_qua["AR"])


def test_oks_ap_ar_khac_ar50_khi_pred_lech(tmp_path):
    """Pred lệch 30 px: AR (trung bình OKS, stats[5]) khác AR50 (stats[6]) —
    wrapper phải trả đúng stats[5] của COCOeval, không nhầm AR50 thành AR."""
    duong_gt, flat_1, flat_2 = _gt_json(tmp_path)

    def lech_30px(flat):
        kps = np.asarray(flat, dtype=np.float64).reshape(17, 3)
        kps[:, 0] += 30.0
        return kps.reshape(-1).tolist()

    pred = [
        {
            "image_id": 1,
            "category_id": 1,
            "keypoints": lech_30px(flat_1),
            "score": 0.9,
            "bbox": [20.0, 20.0, 500.0, 350.0],
        },
        {
            "image_id": 2,
            "category_id": 1,
            "keypoints": lech_30px(flat_2),
            "score": 0.8,
            "bbox": [20.0, 20.0, 500.0, 350.0],
        },
    ]
    ket_qua = oks_ap(pred, duong_gt)
    # đối chiếu trực tiếp COCOeval (cùng GT/pred) để chốt ánh xạ chỉ số
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(duong_gt)
    coco_dt = coco_gt.loadRes(pred)
    ev = COCOeval(coco_gt, coco_dt, iouType="keypoints")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    assert ket_qua["AR"] == pytest.approx(float(ev.stats[5]))
    # lệch 30 px: một phần ngưỡng OKS hỏng → AR (trung bình) < AR50 —
    # nếu wrapper lấy nhầm stats[6] thì assert trên sẽ thất bại
    assert float(ev.stats[5]) < float(ev.stats[6])


def test_pck_torso_khop_vis0_khong_anh_huong_metric():
    """Torso chỉ hợp lệ khi cả vai trái và hông phải CÓ NHÃN — đổi toạ độ khớp
    vis=0 không được làm thay đổi kết quả (lỗi v1: khớp không nhãn quyết định
    scale, đổi toạ độ nó làm PCK lật từ 0 sang 1)."""
    from fitcoach.pose.metrics import pck as _pck

    def gt_moi(vai_trai_x: float):
        gt = np.zeros((1, 17, 3))
        gt[0, 12] = (100.0, 0.0, 1.0)       # hông phải có nhãn
        gt[0, 5] = (vai_trai_x, 0.0, 0.0)   # vai trái KHÔNG có nhãn
        vis = np.ones((1, 17))
        vis[0, 5] = 0.0
        return gt, vis

    gt1, vis1 = gt_moi(0.0)
    gt2, vis2 = gt_moi(10000.0)  # đổi toạ độ khớp vis=0
    pred_lech = gt1[:, :, :2] + np.array([0.0, 50.0])  # mọi khớp lệch 50 px
    k1 = _pck(pred_lech, gt1[:, :, :2], vis1, thr=0.2, norm="torso")
    k2 = _pck(pred_lech, gt2[:, :, :2], vis2, thr=0.2, norm="torso")
    # torso không hợp lệ (vai trái vis 0) → mẫu bị bỏ → kết quả không đổi
    assert k1["n"] == 0 and math.isnan(k1["mean"])
    assert k2["n"] == 0 and math.isnan(k2["mean"])
    # kiểm chứng thêm: hai mẫu có nhãn đủ → torso dùng bình thường
    gt3 = gt1.copy()
    gt3[0, 5] = (0.0, 0.0, 1.0)  # vai trái có nhãn
    vis3 = np.ones((1, 17))
    k3 = _pck(gt3[:, :, :2] + np.array([0.0, 50.0]), gt3[:, :, :2], vis3, thr=0.2, norm="torso")
    # torso = 100 → ngưỡng 20 < 50 → toàn bộ sai, n = 17
    assert k3["n"] == 17 and k3["mean"] == pytest.approx(0.0)
