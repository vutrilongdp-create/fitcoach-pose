"""Kiểm tra bảng khớp COCO-17, lật ngang, ánh xạ Penn13/MP33 và góc khớp (P01)."""

import numpy as np
import pytest

from fitcoach.pose.keypoints import (
    ANGLE_DEFS,
    ANGLE_FLIP_PAIRS,
    COCO17,
    FLIP_PAIRS,
    MP33_TO_COCO17,
    PENN13,
    PENN13_TO_COCO17,
    PENN_HEAD_APPROX,
    SKELETON,
    flip_keypoints,
    joint_angles,
    mp33_to_coco17,
    penn13_to_coco17,
    trunk_inclination,
)

W = 640  # bề rộng ảnh giả lập (pixel)


def tu_the_gia() -> np.ndarray:
    """Tư thế giả lập LỆCH trái–phải (không đối xứng) để bắt lỗi hoán đổi cặp.

    Mọi bộ 3 khớp trong ANGLE_DEFS đều không thẳng hàng nên góc nào cũng
    tính được; các góc trái ≠ góc phải để nhầm cặp sẽ thấy ngay.
    """
    toa_do = {
        0: (0.50, 0.05),
        1: (0.45, 0.02), 2: (0.55, 0.02), 3: (0.43, 0.06), 4: (0.57, 0.06),
        5: (0.30, 0.25), 6: (0.72, 0.22),
        7: (0.25, 0.45), 8: (0.78, 0.42),
        9: (0.15, 0.50), 10: (0.85, 0.58),
        11: (0.40, 0.55), 12: (0.58, 0.52),
        13: (0.38, 0.75), 14: (0.65, 0.78),
        15: (0.33, 0.93), 16: (0.60, 0.90),
    }
    kps = np.zeros((17, 3), dtype=np.float64)
    for chi_so, (x, y) in toa_do.items():
        kps[chi_so, 0] = x
        kps[chi_so, 1] = y
        kps[chi_so, 2] = 1.0
    return kps


# ---------------------------------------------------------------------------
# Bảng COCO-17 và lật ngang
# ---------------------------------------------------------------------------


def test_coco17_du_17_ten_duy_nhat():
    assert len(COCO17) == 17
    assert len(set(COCO17)) == 17


def test_flip_pairs_khop_ten_trai_phai():
    assert len(FLIP_PAIRS) == 8
    cac_chi_so = [c for cap in FLIP_PAIRS for c in cap]
    assert len(set(cac_chi_so)) == len(cac_chi_so)  # không khớp nào vào 2 cặp
    assert 0 not in cac_chi_so  # nose không có cặp
    for i, j in FLIP_PAIRS:
        assert COCO17[i].startswith("left_")
        assert COCO17[j].startswith("right_")


# Bộ 19 cạnh xương COCO mong đợi (theo phản hồi checker lần 1 — đã bỏ 2 cạnh
# mũi–cổ chân sai và 2 cạnh gối–cổ chân lặp ngược chiều).
SKELETON_MONG_MUON = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)


def test_skeleton_chi_so_hop_le():
    for i, j in SKELETON:
        assert 0 <= i < 17 and 0 <= j < 17 and i != j


def test_skeleton_dung_bo_19_canh_mong_muon():
    assert len(SKELETON) == 19
    assert set(SKELETON) == set(SKELETON_MONG_MUON)


def test_skeleton_khong_trung_canh_vo_huong():
    canh_vo_huong = [tuple(sorted(cap)) for cap in SKELETON]
    assert len(set(canh_vo_huong)) == len(canh_vo_huong)


def test_flip_hai_lan_bang_nguyen_ban():
    kps = tu_the_gia()
    ket_qua = flip_keypoints(flip_keypoints(kps, W), W)
    # width - 1 - (width - 1 - x) trên số thực có sai số làm tròn ~1e-14,
    # nên so sánh xấp xỉ (về mặt hình học là nguyên bản).
    assert np.allclose(ket_qua, kps, atol=1e-9)


def test_flip_hai_lan_bang_nguyen_ban_batch_float32():
    kps = np.stack([tu_the_gia(), tu_the_gia() * 2.0]).astype(np.float32)
    ket_qua = flip_keypoints(flip_keypoints(kps, W), W)
    assert ket_qua.dtype == np.float32
    # Đo lẻ trên tư thế giả lập: sai số tối đa float32 ≈ 2.9e-5 (lệnh tái tạo
    # trong reports/tasks/P01.md mục "Kết quả đo") → khoan dung 1e-4.
    assert np.allclose(ket_qua, kps, atol=1e-4)


def test_flip_hai_lan_toa_do_nguyen_chinh_xac_tuyet_doi():
    # Toạ độ và width đều nguyên → width - 1 - x là phép nguyên chính xác,
    # lật hai lần phải trả về nguyên bản từng bit.
    kps = tu_the_gia()
    kps[:, 0] = np.arange(17) * 30 + 5
    ket_qua = flip_keypoints(flip_keypoints(kps, W), W)
    assert np.array_equal(ket_qua, kps)


def test_flip_mot_lan_vai_trai_moi_bang_vai_phai_cu_da_dao_x():
    kps = tu_the_gia()
    da_lat = flip_keypoints(kps, W)
    # Vai trái mới (COCO 5) = vai phải cũ (COCO 6) với x đã đảo
    assert da_lat[5, 0] == pytest.approx(W - 1 - kps[6, 0])
    assert da_lat[5, 1] == pytest.approx(kps[6, 1])
    assert da_lat[5, 2] == pytest.approx(kps[6, 2])
    # Vai phải mới = vai trái cũ với x đã đảo
    assert da_lat[6, 0] == pytest.approx(W - 1 - kps[5, 0])
    assert da_lat[6, 1] == pytest.approx(kps[5, 1])
    # Nose: giữ nguyên vị trí, chỉ đảo x
    assert da_lat[0, 0] == pytest.approx(W - 1 - kps[0, 0])
    assert da_lat[0, 1] == pytest.approx(kps[0, 1])


def test_flip_sai_hinh_dang_bao_loi():
    with pytest.raises(ValueError):
        flip_keypoints(np.zeros((17, 2)), W)


# ---------------------------------------------------------------------------
# Góc khớp
# ---------------------------------------------------------------------------


def test_goc_tam_giac_vuong_bang_90_do():
    kps = np.zeros((17, 3), dtype=np.float64)
    kps[:, 2] = 1.0
    kps[5] = (1.0, 0.0, 1.0)  # vai trái
    kps[7] = (0.0, 0.0, 1.0)  # khuỷu trái (đỉnh góc)
    kps[9] = (0.0, 1.0, 1.0)  # cổ tay trái, vuông góc với vai
    goc = joint_angles(kps)
    assert goc["l_elbow"] == pytest.approx(90.0, abs=1e-6)


def test_goc_lat_doi_dung_cap_angle_flip_pairs():
    kps = tu_the_gia()
    goc_goc = joint_angles(kps)
    goc_lat = joint_angles(flip_keypoints(kps, W))
    for ten_trai, ten_phai in ANGLE_FLIP_PAIRS:
        # Góc lật của bên trái = góc gốc của bên phải (phản xạ giữ nguyên góc)
        assert goc_lat[ten_trai] == pytest.approx(goc_goc[ten_phai], abs=1e-6)
        assert goc_lat[ten_phai] == pytest.approx(goc_goc[ten_trai], abs=1e-6)


def test_goc_tu_the_gia_lech_trai_phai_va_trong_0_180():
    goc = joint_angles(tu_the_gia())
    assert set(goc) == set(ANGLE_DEFS)
    for ten, gia_tri in goc.items():
        assert np.isfinite(gia_tri), f"góc {ten} bị NaN trên tư thế giả lập"
        assert 0.0 <= gia_tri <= 180.0
    # Tư thế giả lập không đối xứng → có ít nhất một góc trái ≠ góc phải
    khac_nhau = [
        (trai, phai)
        for trai, phai in ANGLE_FLIP_PAIRS
        if not np.isclose(goc[trai], goc[phai])
    ]
    assert khac_nhau


def test_goc_nan_khi_conf_thap():
    kps = tu_the_gia()
    kps[9, 2] = 0.1  # cổ tay trái kém tin cậy → l_elbow NaN
    goc = joint_angles(kps, min_conf=0.3)
    assert np.isnan(goc["l_elbow"])
    assert np.isfinite(goc["r_elbow"])
    # Hạ ngưỡng xuống dưới 0.1 → không còn NaN
    goc2 = joint_angles(kps, min_conf=0.05)
    assert np.isfinite(goc2["l_elbow"])


def test_goc_nan_khi_vector_suy_bien():
    kps = tu_the_gia()
    kps[15, :2] = kps[13, :2]  # cổ chân trái trùng gối trái → l_knee NaN
    goc = joint_angles(kps)
    assert np.isnan(goc["l_knee"])


def test_goc_batch_tra_ve_hinh_dung_lo():
    kps = np.stack([tu_the_gia(), tu_the_gia() * 2.0])
    goc = joint_angles(kps)
    for ten, gia_tri in goc.items():
        assert gia_tri.shape == (2,)


def test_trunk_inclination_dung_lech_duoi_thang_nghieng_45_va_nam_ngang():
    kps = np.zeros((17, 3), dtype=np.float64)
    kps[:, 2] = 1.0
    kps[11] = (0.4, 0.6, 1.0); kps[12] = (0.6, 0.6, 1.0)  # hông
    # Đứng thẳng: vai ở trên hông (y nhỏ hơn) cùng cột x
    kps[5] = (0.4, 0.2, 1.0); kps[6] = (0.6, 0.2, 1.0)
    assert trunk_inclination(kps) == pytest.approx(0.0, abs=1e-6)
    # Nghiêng 45°: vai lệch ngang bằng chênh dọc
    kps2 = kps.copy()
    kps2[5] = (0.8, 0.2, 1.0); kps2[6] = (1.0, 0.2, 1.0)
    assert trunk_inclination(kps2) == pytest.approx(45.0, abs=1e-6)
    # Nằm ngang: vai cùng y với hông, lệch x
    kps3 = kps.copy()
    kps3[5] = (0.8, 0.6, 1.0); kps3[6] = (1.0, 0.6, 1.0)
    assert trunk_inclination(kps3) == pytest.approx(90.0, abs=1e-6)
    # Đoạn suy biến (trung điểm vai trùng trung điểm hông) → NaN
    kps4 = kps.copy()
    kps4[5] = (0.5, 0.6, 1.0); kps4[6] = (0.5, 0.6, 1.0)
    assert np.isnan(trunk_inclination(kps4))


# ---------------------------------------------------------------------------
# Ánh xạ Penn Action 13 → COCO-17
# ---------------------------------------------------------------------------


def test_penn13_khop_ten_sang_coco17():
    assert len(PENN13) == 13 and len(PENN13_TO_COCO17) == 13
    assert PENN_HEAD_APPROX is True
    assert COCO17[PENN13_TO_COCO17[0]] == "nose"  # head → nose (xấp xỉ)
    for k in range(1, 13):
        ten_mong_muon = PENN13[k].replace("l_", "left_").replace("r_", "right_")
        assert COCO17[PENN13_TO_COCO17[k]] == ten_mong_muon


def test_penn13_to_coco17_dung_chi_so_va_khop_thieu_vis_0():
    joints = np.arange(13 * 2, dtype=np.float64).reshape(13, 2)
    vis = np.ones(13)
    out = penn13_to_coco17(joints, vis)
    assert out.shape == (17, 3)
    for k, chi_so_coco in enumerate(PENN13_TO_COCO17):
        assert out[chi_so_coco, 0] == pytest.approx(joints[k, 0])
        assert out[chi_so_coco, 1] == pytest.approx(joints[k, 1])
        assert out[chi_so_coco, 2] == pytest.approx(1.0)
    # Mắt / tai không có trong Penn Action → visibility 0
    for chi_so_thieu in (1, 2, 3, 4):
        assert out[chi_so_thieu, 2] == 0.0
    # vis 0 ở khớp Penn Action truyền đúng sang khớp COCO tương ứng
    vis2 = np.ones(13)
    vis2[3] = 0.0  # l_elbow Penn (khớp 3) không thấy
    out2 = penn13_to_coco17(joints, vis2)
    assert out2[7, 2] == 0.0  # COCO l_elbow = 7


def test_penn13_to_coco17_batch():
    joints = np.random.default_rng(0).random((2, 13, 2))
    vis = np.full((2, 13), 0.9)
    out = penn13_to_coco17(joints, vis)
    assert out.shape == (2, 17, 3)
    assert out[0, 5, 0] == pytest.approx(joints[0, 1, 0])  # l_shoulder
    assert out[1, 12, 2] == pytest.approx(0.9)  # r_hip


def test_penn13_to_coco17_toa_do_bat_doi_xung_dung_ben_theo_bang():
    """Hồi quy P07 lần 2 mục 3 — quy ước ĐÃ CHỌN: GIỮ ánh xạ THẲNG (không đổi
    chéo trái/phải), vì ĐO ở scripts/pose/check_penn_lr.py cho thấy đổi chéo chỉ
    tốt hơn ở 71.8% chuỗi test có kết luận (< ngưỡng 95% của chỉ đạo leader; số
    theo hướng người: reports/results/penn_lr_convention.json). Toạ độ trái/phải
    BẤT ĐỐI XỨNG → sau ánh xạ khớp COCO nhận đúng toạ độ theo bảng
    PENN13_TO_COCO17 và visibility đi theo toạ độ."""
    joints = np.zeros((13, 2))
    vis = np.zeros(13)
    joints[0] = (50.0, 10.0)  # head Penn
    joints[1] = (20.0, 30.0)  # "l_shoulder" Penn — trái ảnh
    joints[2] = (80.0, 30.0)  # "r_shoulder" Penn — phải ảnh
    vis[1] = 0.9  # vis khác nhau giữa cặp để kiểm vis đi theo toạ độ
    vis[2] = 0.5
    out = penn13_to_coco17(joints, vis)
    # Ánh xạ thẳng: Penn khớp 1 ("l_shoulder") → COCO 5 (left_shoulder)
    assert out[5, 0] == pytest.approx(20.0)
    assert out[5, 1] == pytest.approx(30.0)
    assert out[5, 2] == pytest.approx(0.9)
    assert out[6, 0] == pytest.approx(80.0)
    assert out[6, 2] == pytest.approx(0.5)
    # Toàn bộ bảng: khớp Penn k → chỉ số COCO PENN13_TO_COCO17[k], vis theo k
    for k, chi_so in enumerate(PENN13_TO_COCO17):
        assert out[chi_so, 0] == pytest.approx(joints[k, 0])
        assert out[chi_so, 1] == pytest.approx(joints[k, 1])
        assert out[chi_so, 2] == pytest.approx(vis[k])
    # Mắt/tai không có trong Penn → vis 0
    for chi_so_thieu in (1, 2, 3, 4):
        assert out[chi_so_thieu, 2] == 0.0


def test_penn13_to_coco17_sai_hinh_dang_bao_loi():
    with pytest.raises(ValueError):
        penn13_to_coco17(np.zeros((13, 3)), np.ones(13))  # joints sai số cột
    with pytest.raises(ValueError):
        penn13_to_coco17(np.zeros((13, 2)), np.ones(10))  # vis sai số khớp


# ---------------------------------------------------------------------------
# Ánh xạ MediaPipe 33 → COCO-17
# ---------------------------------------------------------------------------


def test_mp33_to_coco17_bang_hop_le():
    assert len(MP33_TO_COCO17) == 17
    assert all(0 <= m < 33 for m in MP33_TO_COCO17)
    assert len(set(MP33_TO_COCO17)) == 17  # không dùng chung một landmark
    ten_mong_muon = (
        0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
    )
    assert MP33_TO_COCO17 == ten_mong_muon  # đúng bảng chỉ số ghi trong phiếu


def test_mp33_to_coco17_dung_chi_so():
    lm = np.arange(33 * 3, dtype=np.float64).reshape(33, 3)  # x, y, z
    vis = np.ones(33)
    out = mp33_to_coco17(lm, vis)
    assert out.shape == (17, 3)
    for i, chi_so_mp in enumerate(MP33_TO_COCO17):
        assert out[i, 0] == pytest.approx(lm[chi_so_mp, 0])
        assert out[i, 1] == pytest.approx(lm[chi_so_mp, 1])
        assert out[i, 2] == pytest.approx(1.0)
    # Cột z bị bỏ qua: truyền lm (33, 2) cho kết quả (x, y) giống hệt
    out2 = mp33_to_coco17(lm[:, :2], vis)
    assert np.array_equal(out2[:, :2], out[:, :2])
    # vis 0 của landmark MediaPipe truyền đúng sang khớp COCO
    vis3 = np.ones(33)
    vis3[15] = 0.0  # MediaPipe 15 = left_wrist
    out3 = mp33_to_coco17(lm, vis3)
    assert out3[9, 2] == 0.0  # COCO left_wrist = 9


def test_mp33_to_coco17_batch():
    lm = np.random.default_rng(1).random((2, 33, 4))  # x, y, z, presence
    vis = np.full((2, 33), 0.8)
    out = mp33_to_coco17(lm, vis)
    assert out.shape == (2, 17, 3)
    assert out[1, 13, 0] == pytest.approx(lm[1, 25, 0])  # COCO 13 ← MP 25


def test_mp33_to_coco17_sai_hinh_dang_bao_loi():
    with pytest.raises(ValueError):
        mp33_to_coco17(np.zeros((33, 1)), np.ones(33))  # thiếu cột y
    with pytest.raises(ValueError):
        mp33_to_coco17(np.zeros((32, 2)), np.ones(32))  # sai số landmark
    with pytest.raises(ValueError):
        mp33_to_coco17(np.zeros((33, 2)), np.ones(30))  # vis sai số landmark
