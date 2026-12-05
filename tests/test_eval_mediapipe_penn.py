"""Test P07 — hàm ghép kết quả E0 với dữ liệu GIẢ (không cần MediaPipe thật).

Chạm code thật của ``scripts/pose/eval_mediapipe_penn.py`` qua importlib
(hàm ``tinh_metrics`` / ``chon_chuoi_test`` / ``gt_coco17_cho_chuoi`` /
``_so_json`` thuần numpy — không đụng landmarker).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from fitcoach.pose.metrics import pck
from scipy.io import savemat

_DUONG_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "pose" / "eval_mediapipe_penn.py"
)
_spec = importlib.util.spec_from_file_location("eval_mediapipe_penn", _DUONG_SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def mot_pose(x_dich: float = 0.0, y_dich: float = 0.0, conf: float = 1.0) -> np.ndarray:
    """Pose "người đứng" giả 1 khung (1,17,3): khớp 5–16 + nose (≈ head Penn).

    Toạ độ lệch ra (200, 200) để khớp nào cũng xa gốc — khung không phát hiện
    (pred = (0,0)) thì SAI LỚN mọi khớp, không lọt ngưỡng PCK. Khoảng cách
    trái/phải của cặp khớp 60–100 px > ngưỡng 32 px (bbox 160 × 0.2) → đổi chéo
    trái/phải gây sai RÕ mọi khớp (test bản nới bắt được).
    """
    kps = np.zeros((1, 17, 3), dtype=np.float64)
    gia_tri = {
        5: (10, 20), 6: (90, 20), 7: (5, 45), 8: (95, 45),
        9: (0, 70), 10: (100, 70), 11: (20, 70), 12: (80, 70),
        13: (20, 110), 14: (80, 110), 15: (20, 150), 16: (80, 150),
    }
    for k, (x, y) in gia_tri.items():
        kps[0, k] = (200.0 + x + x_dich, 200.0 + y + y_dich, conf)
    kps[0, 0] = (200.0 + 45.0 + x_dich, 200.0 + 12.0 + y_dich, conf)  # nose ≈ head
    return kps


def mau_gia(
    T: int = 2,
    pred_lech: tuple[float, float] = (0.0, 0.0),
    detected=None,
    lop: str = "squat",
    thoi_gian: float = 1.0,
    gt_lech: tuple[float, float] = (0.0, 0.0),
) -> dict:
    """Một "chuỗi" giả cho ``tinh_metrics``: bbox (0,0,100,160) → scale 160 →
    ngưỡng PCK@0.2 = 32 px. GT mặc định ở (200, 200) (mot_pose) — ``gt_lech``
    dịch thêm (ví dụ (-200,-200) để GT gần gốc). Khung không phát hiện được ép
    TRƯỢT qua ``ep_tru_khong_phat_hien`` (mô phỏng main)."""
    gt = np.concatenate([mot_pose(gt_lech[0], gt_lech[1]) for _ in range(T)])
    pred = gt.copy()
    if pred_lech != (0.0, 0.0):
        pred[:, :, 0] += pred_lech[0]
        pred[:, :, 1] += pred_lech[1]
    if detected is None:
        detected = np.ones(T, dtype=bool)
    else:
        detected = np.asarray(detected, dtype=bool)
        pred[~detected] = 0.0  # run_clip: khung không phát hiện → hàng 0
    bbox = np.tile(np.array([0.0, 0.0, 100.0, 160.0]), (T, 1))
    pred = mod.ep_tru_khong_phat_hien(pred, gt, bbox, detected)
    return {
        "lop": lop,
        "seq_id": "g1",
        "pred17": pred,
        "gt17": gt,
        "gt17_lr": mod.doi_cho_trai_phai_than(gt),
        "bbox": bbox,
        "detected": detected,
        "thoi_gian_infer_s": thoi_gian,
        "thoi_gian_dau_cuoi_s": thoi_gian + 1.0,
    }


# ---------------------------------------------------------------------------
# tinh_metrics
# ---------------------------------------------------------------------------


def test_pred_bang_gt_pck_la_1_mae_la_0():
    k = mod.tinh_metrics([mau_gia()], thr=0.2)
    assert k["pck_mean"] == pytest.approx(1.0)
    # 12 khớp có nhãn chuẩn × 2 khung = 24 (nose loại khỏi PCK chính, mắt/tai vis 0)
    assert k["pck_n"] == 24
    per = np.asarray(k["pck_per_joint"])
    assert np.isnan(per[0])  # nose loại khỏi PCK chính (xấp xỉ head)
    assert np.isnan(per[1:5]).all()  # mắt/tai Penn không có
    np.testing.assert_allclose(per[5:17], 1.0)
    assert k["mae_goc_mean"] == pytest.approx(0.0, abs=1e-9)
    for gia_tri in k["mae_goc_per_angle"].values():
        assert gia_tri == pytest.approx(0.0, abs=1e-9)
    assert k["ti_le_khung_chua_phat_hien"] == pytest.approx(0.0)


def test_pck_head_rieng_nose_tu_gt():
    mau = mau_gia(T=1)
    gt = mau["gt17"].copy()
    pred = gt.copy()
    # head Penn = nose của gt17 (mot_pose) — pred lệch 30 px ≤ ngưỡng 32 → 1.0
    pred[0, 0, 0] += 30.0
    mau["pred17"], mau["gt17"] = pred, gt
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["pck_head"] == pytest.approx(1.0)
    assert k["pck_head_n"] == 1
    # lệch 33 px > 32 → 0.0
    mau2 = mau_gia(T=1)
    mau2["pred17"][0, 0, 0] += 33.0
    k2 = mod.tinh_metrics([mau2], thr=0.2)
    assert k2["pck_head"] == pytest.approx(0.0)


def test_pck_bien_nguong_lech_dung_32px():
    k_dung = mod.tinh_metrics([mau_gia(pred_lech=(32.0, 0.0))], thr=0.2)
    assert k_dung["pck_mean"] == pytest.approx(1.0)  # biên ≤ tính là đúng
    k_sai = mod.tinh_metrics([mau_gia(pred_lech=(32.001, 0.0))], thr=0.2)
    assert k_sai["pck_mean"] == pytest.approx(0.0)


def test_khung_khong_phat_hien_dung_ket():
    mau = mau_gia(T=2, detected=[True, False])
    k = mod.tinh_metrics([mau], thr=0.2)
    # khung 2 được ÉP TRƯỢT (ep_tru_khong_phat_hien) → sai mọi khớp
    assert k["ti_le_khung_chua_phat_hien"] == pytest.approx(0.5)
    per = np.asarray(k["pck_per_joint"])
    np.testing.assert_allclose(per[5:17], 0.5)
    assert k["pck_mean"] == pytest.approx(0.5)
    # khung không phát hiện → góc NaN (conf 0) → bị bỏ khỏi MAE, MAE = 0
    assert k["mae_goc_mean"] == pytest.approx(0.0, abs=1e-9)


def test_khung_khong_phat_hien_gt_gan_goc_van_truot():
    # GT gần gốc (vai trái (20,20) — sai số (0,0)→vai ≈ 28.3 ≤ ngưỡng 32): nếu
    # KHÔNG ép trượt, khung mất người sẽ được tính "đúng" ảo (phản hồi [nhẹ]
    # checker lần 1). Ép trượt phải cho PCK = 0.5 (khung tốt đúng / khung mất sai).
    mau = mau_gia(T=2, detected=[True, False], gt_lech=(-200.0, -200.0))
    k = mod.tinh_metrics([mau], thr=0.2)
    per = np.asarray(k["pck_per_joint"])
    np.testing.assert_allclose(per[5:17], 0.5)
    assert k["pck_head"] == pytest.approx(0.5)


def test_ep_tru_khong_phat_hien_gt_gan_goc():
    # Kiểm trực tiếp ep_tru_khong_phat_hien: pred (0,0) với GT gần gốc thì vài
    # khớp "đúng" ảo; ép trượt → sai mọi khớp nhưng n giữ số nhãn hợp lệ.
    gt = mot_pose(-200.0, -200.0)  # vai trái (20,20), nose (30,12)
    pred = gt.copy()
    pred[0, :, :2] = 0.0
    pred[0, :, 2] = 0.0
    bbox = np.array([[0.0, 0.0, 100.0, 160.0]])
    k0 = pck(pred[:, :, :2], gt[:, :, :2], gt[:, :, 2], bbox, thr=0.2, norm="bbox")
    assert k0["mean"] > 0.0  # lỗi ảo trước khi ép (ít nhất vai trái (20,20) "đúng")
    pred_ep = mod.ep_tru_khong_phat_hien(pred, gt, bbox, np.array([False]))
    k1 = pck(pred_ep[:, :, :2], gt[:, :, :2], gt[:, :, 2], bbox, thr=0.2, norm="bbox")
    assert k1["mean"] == pytest.approx(0.0)
    assert k1["n"] == k0["n"]  # mẫu số không đổi (nhãn hợp lệ vẫn được giữ)


def test_mae_nhom_knee_goi_trai_xoay_10_do():
    mau = mau_gia(T=1)
    pred = mau["pred17"].copy()
    # GT gối trái (220, 310) — hông (220, 270), cổ chân (220, 350): góc 180°.
    # Xoay vector gối→cổ chân 10°: góc pred = 170° → MAE l_knee = 10°.
    pred[0, 15, 0] = 220.0 + 40.0 * np.sin(np.radians(10.0))
    pred[0, 15, 1] = 310.0 + 40.0 * np.cos(np.radians(10.0))
    mau["pred17"] = pred
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["mae_goc_per_angle"]["l_knee"] == pytest.approx(10.0, abs=1e-6)
    assert k["mae_goc_per_angle"]["r_knee"] == pytest.approx(0.0, abs=1e-9)
    assert k["mae_goc_nhom"]["knee"] == pytest.approx(5.0, abs=1e-6)
    # mean MAE = trung bình CÁC GÓC của angle_mae (8 góc): chỉ l_knee = 10°,
    # 7 góc còn lại = 0 → mean = 10/8
    assert k["mae_goc_mean"] == pytest.approx(10.0 / 8.0, abs=1e-9)


def test_fps_va_thoi_gian():
    k = mod.tinh_metrics([mau_gia(T=2, thoi_gian=1.0), mau_gia(T=3, thoi_gian=2.0)], thr=0.2)
    assert k["so_khung"] == 5
    # fps_infer = N / tổng thời gian suy luận (1+2 = 3s) → 5/3
    assert k["fps_infer"] == pytest.approx(5.0 / 3.0)
    # fps_dau_cuoi = N / tổng thời gian đầu-cuối (2+3 = 5s — thoi_gian + 1s/chuỗi)
    assert k["fps_dau_cuoi"] == pytest.approx(1.0)


def test_theo_lop_tach_dung():
    a = mau_gia(T=1, lop="squat")
    b = mau_gia(T=1, lop="pushup", pred_lech=(32.001, 0.0))
    k_squat = mod.tinh_metrics([a], thr=0.2)
    k_pushup = mod.tinh_metrics([b], thr=0.2)
    assert k_squat["pck_mean"] == pytest.approx(1.0)
    assert k_pushup["pck_mean"] == pytest.approx(0.0)


def test_tinh_metrics_rong():
    with pytest.raises(ValueError):
        mod.tinh_metrics([])


def test_pck_lr_bat_bien_chon_tot_hon_theo_khung():
    # BẢN NỚI bất biến trái/phải: khung 1 pred = GT thẳng (đúng), khung 2 pred
    # = GT đổi chéo (ghép đúng theo quy ước ngược) → bản thẳng PCK 0.5, bản nới
    # chọn cách tốt hơn THEO TỪNG KHUNG → 1.0.
    mau = mau_gia(T=2)
    pred = mau["gt17"].copy()
    pred[1, :, :2] = mau["gt17_lr"][1, :, :2]
    mau["pred17"] = pred
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["pck_mean"] == pytest.approx(0.5)  # bản thẳng: khung 2 sai mọi khớp
    assert k["pck_lr_bat_bien"] == pytest.approx(1.0)  # bản nới: cả 2 khung đúng
    assert k["so_khung_chon_b"] == 1
    assert k["so_khung_chon_a"] == 1


def test_pck_lr_bat_bien_khong_thap_hon_ban_thang():
    # Bản nới (chọn max theo khung) không bao giờ thấp hơn bản thẳng — kiểm với
    # pred = GT thẳng ở cả 2 khung: mọi khớp khung nào cũng chọn cách (a).
    mau = mau_gia(T=3, pred_lech=(10.0, 5.0))
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["pck_lr_bat_bien"] == pytest.approx(k["pck_mean"])
    assert k["so_khung_chon_b"] == 0
    assert k["so_khung_chon_a"] == 3


def test_pck_lr_bat_bien_vis_dung_ben_mot_ben_khuat():
    # Hồi quy [nặng] checker lần 2: doi_cho_trai_phai_than đổi CẢ vis — bản nới
    # phải chấm MỖI CÁCH bằng visibility đi cùng nhãn của chính nó (13,655/18,271
    # khung test có ít nhất một cặp vis bất đối xứng). GT cổ tay trái khuất
    # (vis 0) → đổi chéo chuyển khớp 9 sang vis của khớp 10 (thấy); khung 2 pred
    # ghép đúng theo cách (b) chỉ được chấm đúng nếu dùng vis_b.
    mau = mau_gia(T=2)
    gt = mau["gt17"].copy()
    gt[:, 9, 2] = 0.0  # cổ tay trái (COCO 9) khuất theo quy ước thẳng
    mau["gt17"] = gt
    mau["gt17_lr"] = mod.doi_cho_trai_phai_than(gt)
    pred = gt.copy()
    pred[1, :, :2] = mau["gt17_lr"][1, :, :2]  # khung 2 ghép đúng theo (b)
    pred[1, :, 2] = mau["gt17_lr"][1, :, 2]
    mau["pred17"] = pred
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["so_khung_chon_b"] == 1  # khung 2 được chọn (b) khi chấm bằng vis_b
    assert k["so_khung_chon_a"] == 1
    assert k["pck_lr_bat_bien"] == pytest.approx(1.0)
    # bản nới KHÔNG gồm khớp đầu (nose không đổi chéo — báo riêng); khung 1 chọn
    # (a): 11 khớp (khớp 9 khuất theo vis_a); khung 2 chọn (b): 11 khớp (đổi chéo
    # chuyển vis KÈM toạ độ — khớp 10 mang vis của khớp 9 = 0)
    assert k["pck_lr_bat_bien_n"] == 22


# ---------------------------------------------------------------------------
# chon_chuoi_test — vòng tròn giữa các lớp
# ---------------------------------------------------------------------------


def _rows_gia() -> list[dict]:
    rows = []
    for i in range(5):
        rows.append({"seq_id": f"s{i:03d}", "label": "squat", "fps": 30.0})
    for i in range(4):
        rows.append({"seq_id": f"p{i:03d}", "label": "pushup", "fps": 30.0})
    for i in range(3):
        rows.append({"seq_id": f"j{i:03d}", "label": "jumpingjack", "fps": 30.0})
    return sorted(rows, key=lambda r: r["seq_id"])


def test_chon_chuoi_vong_tron_du_3_lop():
    chon = mod.chon_chuoi_test(_rows_gia(), 6)
    assert [r["label"] for r in chon] == [
        "squat", "pushup", "jumpingjack", "squat", "pushup", "jumpingjack",
    ]


def test_chon_chuoi_khoi_hinh():
    rows = _rows_gia()
    assert len(mod.chon_chuoi_test(rows, None)) == 12
    assert len(mod.chon_chuoi_test(rows, 100)) == 12
    assert mod.chon_chuoi_test(rows, 0) == []
    # nhiều hơn số của lớp ít: vòng tròn quay lại từ đầu lớp đó
    chon = mod.chon_chuoi_test(rows, 10)
    assert sum(1 for r in chon if r["label"] == "jumpingjack") == 3
    assert sum(1 for r in chon if r["label"] == "squat") == 4


# ---------------------------------------------------------------------------
# gt_coco17_cho_chuoi — dữ liệu giả qua .mat thật (scipy)
# ---------------------------------------------------------------------------


def test_gt_coco17_cho_chuoi_gia(tmp_path):
    T = 3
    rng = np.random.default_rng(0)
    joint_x = rng.uniform(50.0, 300.0, size=(13, T))
    joint_y = rng.uniform(50.0, 300.0, size=(13, T))
    joint_x[5, :] = 0.0  # khớp Penn 5 (l_wrist) không thấy → vis 0
    joint_y[5, :] = 0.0
    bbox = np.array([[10.0, 20.0, 110.0, 170.0], [10.0, 20.0, 110.0, 170.0]])  # thiếu hàng 3
    (tmp_path / "labels").mkdir()
    (tmp_path / "frames" / "9001").mkdir(parents=True)
    savemat(
        tmp_path / "labels" / "9001.mat",
        {
            "joint_x": joint_x,
            "joint_y": joint_y,
            "bbox": bbox,
            "nframes": np.array([[T]]),
            "train": np.array([[1]]),
            "action": np.array(["squat"]),
            "dimensions": np.array([640.0, 480.0]),
        },
    )
    seq = {"seq_id": "9001", "label": "squat", "fps": 30.0, "root": tmp_path}
    gt = mod.gt_coco17_cho_chuoi(seq)
    assert gt["gt17"].shape == (T, 17, 3)
    assert (gt["gt17"][:, 1:5, 2] == 0).all()  # mắt/tai Penn không có → vis 0
    assert (gt["gt17"][:, 0, 2] == 1).all()  # nose = head Penn (toạ độ > 0)
    assert (gt["gt17"][:, 9, 2] == 0).all()  # l_wrist vis 0 → COCO 9
    assert (gt["gt17"][:, 9, :2] == 0).all()
    np.testing.assert_allclose(gt["bbox"][0], [10.0, 20.0, 110.0, 170.0])
    np.testing.assert_allclose(gt["bbox"][1], [10.0, 20.0, 110.0, 170.0])
    # hàng 3 không có bbox → hộp bao khớp CÓ NHÃN của GT
    co_nhan = gt["gt17"][2][gt["gt17"][2][:, 2] > 0][:, :2]
    np.testing.assert_allclose(
        gt["bbox"][2],
        [co_nhan[:, 0].min(), co_nhan[:, 1].min(), co_nhan[:, 0].max(), co_nhan[:, 1].max()],
    )


# ---------------------------------------------------------------------------
# _so_json — NaN/inf → null cho json
# ---------------------------------------------------------------------------


def test_so_json_nan_thanh_none():
    du_lieu = {
        "a": np.float32(1.5),
        "b": float("nan"),
        "c": np.int64(3),
        "d": np.array([1.0, np.nan, np.inf]),
        "e": {"f": float("-inf")},
    }
    ket_qua = mod._so_json(du_lieu)
    assert ket_qua == {"a": 1.5, "b": None, "c": 3, "d": [1.0, None, None], "e": {"f": None}}


# ---------------------------------------------------------------------------
# Leader sửa sau BLOCKED (phản hồi checker P07 lần 3)
# ---------------------------------------------------------------------------


def test_pck_lr_bat_bien_khung_mat_nguoi_truot_ca_hai_cach():
    """Khung detected=False: toạ độ ép trượt (GT + 2×160+100 = +420) có thể TRÙNG
    GT đã đổi bên → trước khi sửa, bản nới tính đúng 1 khớp. Sau sửa: cả hai cách
    ghép đều trượt nhờ cờ detected, mẫu số giữ nguyên số khớp thân có nhãn."""
    mau = mau_gia(T=1, detected=[False])
    gt = mau["gt17"].copy()
    gt[0, 9, :2] = (0.0, 0.0)  # cổ tay trái
    gt[0, 10, :2] = (420.0, 420.0)  # cổ tay phải = cổ tay trái + 420 → va chạm sau đổi bên
    gt[0, 15, 2] = 0.0  # visibility bất đối xứng: cổ chân trái khuất
    mau["gt17"] = gt
    mau["gt17_lr"] = mod.doi_cho_trai_phai_than(gt)
    mau["pred17"] = mod.ep_tru_khong_phat_hien(np.zeros_like(gt), gt, mau["bbox"], mau["detected"])
    # tiền đề: toạ độ ép trượt của cổ tay trái trùng GT đổi bên (đúng ca checker)
    assert np.allclose(mau["pred17"][0, 9, :2], mau["gt17_lr"][0, 9, :2])
    k = mod.tinh_metrics([mau], thr=0.2)
    assert k["pck_mean"] == pytest.approx(0.0)
    assert k["pck_lr_bat_bien"] == pytest.approx(0.0)
    assert k["pck_lr_bat_bien_n"] == 11  # 12 khớp thân − 1 khớp khuất, không đổi theo cách ghép
    assert k["pck_lr_bat_bien_n"] == k["pck_n"]


def test_tong_hop_theo_lop_tu_dau_vao_tron():
    """Một danh sách TRỘN hai lớp đi qua đúng hàm main dùng → theo_lop tách đúng."""
    cac_mau = [
        mau_gia(T=1, lop="squat"),
        mau_gia(T=2, lop="pushup", pred_lech=(32.001, 0.0)),
        mau_gia(T=1, lop="squat"),
    ]
    theo_lop, so_chuoi = mod.tong_hop_theo_lop(cac_mau, thr=0.2)
    assert list(theo_lop) == ["pushup", "squat"]
    assert so_chuoi == {"pushup": 1, "squat": 2}
    assert theo_lop["squat"]["pck_mean"] == pytest.approx(1.0)
    assert theo_lop["squat"]["so_khung"] == 2
    assert theo_lop["pushup"]["pck_mean"] == pytest.approx(0.0)
    assert theo_lop["pushup"]["so_khung"] == 2
