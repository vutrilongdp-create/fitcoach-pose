"""Test đặc trưng chuỗi keypoint (A01).

Khung xương giả: người đứng thẳng giữa ảnh — tay trái duỗi thẳng (khuỷu 180°),
tay phải gập 90°, gối trái duỗi, gối phải gập 90°, thân thẳng đứng. Chuỗi có
2 loại chuyển động: cả thân tịnh tiến đều (+2/+1 px/khung — triệt tiêu sau
chuẩn hoá) và cổ tay trái trượt tương đối +6 px/khung (tạo vận tốc và góc
thay đổi). conf đặt 0.9 toàn bộ để mọi góc đều xác định (không NaN).

Các test in số đo (sai số lật, số cửa sổ, giá trị nội suy) ra stdout — chạy
pytest với ``-rP`` để in lại làm bằng chứng cho báo cáo A01.
"""

from __future__ import annotations

import numpy as np
import pytest

from fitcoach.pose.keypoints import flip_keypoints
from fitcoach.seq.features import (
    build_features,
    fill_gaps,
    flip_features,
    normalize_skeleton,
    sliding_windows,
)

FPS = 30
W_ANH = 640
CAC_KIND = ("coords", "angles", "coords+angles", "coords+angles+vel")


def _tao_kps(T: int = 5) -> np.ndarray:
    """Khung xương giả (T, 17, 3) đứng thẳng; chuyển động theo khung t:

    - toàn thân tịnh tiến (+2, +1) px/khung — sau chuẩn hoá triệt tiêu
      (bất biến tịnh tiến, dùng để assert vel = 0 cho các khớp "đi theo thân");
    - cổ tay trái (khớp 9) trượt ngang +6 px/khung TƯƠNG ĐỐI với thân —
      tạo vận tốc chuẩn hoá khác 0 và làm góc khuỷu trái thay đổi.
    """
    cx = 320.0
    diem = {
        0: (cx, 120),  # nose
        1: (cx - 8, 115), 2: (cx + 8, 115),  # mắt
        3: (cx - 12, 125), 4: (cx + 12, 125),  # tai
        5: (cx - 50, 150), 6: (cx + 50, 150),  # vai
        7: (cx - 50, 200), 8: (cx + 50, 200),  # khuỷu
        9: (cx - 50, 250), 10: (cx + 100, 200),  # cổ tay (trái duỗi, phải gập 90°)
        11: (cx - 30, 250), 12: (cx + 30, 250),  # hông
        13: (cx - 30, 300), 14: (cx + 80, 300),  # gối
        15: (cx - 30, 350), 16: (cx + 30, 350),  # cổ chân
    }
    kps = np.zeros((T, 17, 3))
    for t in range(T):
        for i, (x, y) in diem.items():
            kps[t, i, 0] = x + 2.0 * t
            kps[t, i, 1] = y + 1.0 * t
            kps[t, i, 2] = 0.9
        kps[t, 9, 0] += 6.0 * t  # cổ tay trái trượt tương đối
    return kps


# --------------------------------------------------- tính nhất quán lật ----


@pytest.mark.parametrize("kind", CAC_KIND)
@pytest.mark.parametrize("be_rong", [320, 640, 1920])
def test_flip_nhat_quan_moi_kind(kind: str, be_rong: int):
    """build_features(flip_keypoints(kps, w)) ≈ flip_features(build_features(kps)).

    ≈ vì sai số làm tròn float của phép lật toạ độ ảnh; ngưỡng nghiệm thu 1e-5.
    In sai số max ra stdout (pytest -rP) làm bằng chứng báo cáo.
    """
    kps = _tao_kps()
    feat, ten = build_features(kps, FPS, kind)
    feat_flip, ten_flip = build_features(flip_keypoints(kps, be_rong), FPS, kind)
    assert ten == ten_flip
    feat_doi = flip_features(feat, ten)
    sai_so = float(np.max(np.abs(feat_flip.astype(np.float64) - feat_doi.astype(np.float64))))
    print(f"[flip] kind={kind} width={be_rong}: sai_so_max={sai_so:.3e}")
    assert sai_so < 1e-5, (kind, be_rong, sai_so)
    # lật hai lần = nguyên bản (KINH_NGHIEM R-22)
    assert np.allclose(flip_features(feat_doi, ten), feat, atol=1e-12)


def test_flip_features_ho_tro_3_chieu():
    """flip_features dùng được cho (N, W, F) — kết quả trùng lật từng cửa sổ."""
    feat, ten = build_features(_tao_kps(), FPS, "coords+angles")
    cua_so, _ = sliding_windows(feat, FPS, win_s=0.1, hop_s=0.05)
    assert cua_so.shape[0] >= 1
    doi_3c = flip_features(cua_so, ten)
    for i in range(cua_so.shape[0]):
        assert np.allclose(doi_3c[i], flip_features(cua_so[i], ten), atol=1e-12)


# --------------------------------------- chuẩn hoá bất biến tịnh tiến/co giãn ----


def test_normalize_bat_invariant_tinh_tien_va_co_gian():
    """normalize_skeleton bất biến với tịnh tiến và co giãn đồng nhất của ảnh."""
    kps = _tao_kps()
    goc = normalize_skeleton(kps)

    kps_tinh_tien = kps.copy()
    kps_tinh_tien[:, :, :2] += np.array([37.0, -21.0])
    assert np.allclose(normalize_skeleton(kps_tinh_tien), goc, atol=1e-9)

    kps_co_gian = kps.copy()
    kps_co_gian[:, :, :2] *= 2.5  # phóng to ảnh 2.5 lần (x và y)
    assert np.allclose(normalize_skeleton(kps_co_gian), goc, atol=1e-9)

    # build_features("coords") cũng bất biến (đã chuẩn hoá bên trong)
    feat1, ten1 = build_features(kps, FPS, "coords")
    feat2, ten2 = build_features(kps_co_gian, FPS, "coords")
    assert ten1 == ten2
    assert np.allclose(feat1, feat2, atol=1e-6)


def test_normalize_giu_conf_va_ve_0_tam():
    """Tâm (giữa hông) sau chuẩn hoá = (0, 0); conf giữ nguyên; scale = 1 thân."""
    kps = _tao_kps()
    chuan = normalize_skeleton(kps)
    tam = 0.5 * (chuan[:, 11, :2] + chuan[:, 12, :2])
    assert np.allclose(tam, 0.0, atol=1e-12)
    assert np.allclose(chuan[:, :, 2], kps[:, :, 2])  # conf giữ nguyên
    chieu_dai = np.linalg.norm(
        0.5 * (chuan[:, 5, :2] + chuan[:, 6, :2]) - tam, axis=1
    )
    assert np.allclose(chieu_dai, 1.0, atol=1e-12)  # thân dài đúng 1


def test_normalize_suy_bien_loi():
    """Chiều dài thân trung vị = 0 (khung xương suy biến) → ValueError."""
    kps = _tao_kps(T=3)
    kps[:, 5, :2] = 100.0  # vai = hông = cùng điểm → thân dài 0
    kps[:, 6, :2] = 100.0
    kps[:, 11, :2] = 100.0
    kps[:, 12, :2] = 100.0
    with pytest.raises(ValueError):
        normalize_skeleton(kps)


# ------------------------------------------------------------ fill_gaps ----


def test_fill_gaps_noi_suy_dung():
    """Khoảng thiếu ≤ max_gap nội suy tuyến tính đúng; conf điền = min 2 khung kề."""
    kps = np.full((5, 17, 3), 0.9)
    kps[0, 9] = (0.0, 10.0, 0.9)  # wrist trái
    kps[1, 9] = (99.0, 99.0, 0.05)
    kps[2, 9] = (99.0, 99.0, 0.05)
    kps[3, 9] = (99.0, 99.0, 0.05)
    kps[4, 9] = (40.0, 50.0, 0.9)
    day = fill_gaps(kps, min_conf=0.3, max_gap=5)
    # nội suy tuyến tính x: 0 → 40 qua 3 điểm → 10, 20, 30; y: 10 → 50 → 20, 30, 40
    gia_tri_x = [round(float(day[t, 9, 0]), 9) for t in range(5)]
    gia_tri_y = [round(float(day[t, 9, 1]), 9) for t in range(5)]
    print(f"[fill_gaps] x={gia_tri_x} y={gia_tri_y}")
    assert gia_tri_x == [0.0, 10.0, 20.0, 30.0, 40.0]
    assert gia_tri_y == [10.0, 20.0, 30.0, 40.0, 50.0]
    assert day[1, 9, 2] == pytest.approx(0.9)  # min(0.9, 0.9)
    assert np.allclose(day[:, :9, :3], kps[:, :9, :3])  # khớp khác không đụng tới
    assert kps[1, 9, 0] == 99.0  # input không bị thay đổi


def test_fill_gaps_khoang_dai_va_dau_cuoi_giu_nguyen():
    """Gap > max_gap hoặc nằm ở đầu/cuối chuỗi → không nội suy."""
    kps = np.full((10, 17, 3), 0.9)
    # gap 6 khung (t=2..7) > max_gap=5 → giữ nguyên
    kps[1, 13] = (10.0, 10.0, 0.9)
    kps[2:8, 13] = (99.0, 99.0, 0.05)
    kps[8, 13] = (70.0, 70.0, 0.9)
    # gap ở đầu chuỗi (t=0..1) → không có láng giềng trái → giữ nguyên
    kps[0:2, 15] = (99.0, 99.0, 0.05)
    kps[2, 15] = (20.0, 20.0, 0.9)
    # gap ở cuối chuỗi (t=9) → không có láng giềng phải → giữ nguyên
    kps[9, 16] = (99.0, 99.0, 0.05)
    day = fill_gaps(kps, min_conf=0.3, max_gap=5)
    assert np.all(day[2:8, 13, 2] == 0.05)  # gap dài không điền
    assert np.all(day[0:2, 15, 2] == 0.05)  # đầu chuỗi không điền
    assert day[9, 16, 2] == 0.05  # cuối chuỗi không điền
    # gap đúng max_gap (5 khung) vẫn được điền: t=2..6, láng giềng t=1 (x=0) và t=7 (x=50)
    kps2 = np.full((10, 17, 3), 0.9)
    kps2[1, 5] = (0.0, 0.0, 0.8)
    kps2[2:7, 5] = (99.0, 99.0, 0.05)
    kps2[7, 5] = (50.0, 0.0, 0.6)
    day2 = fill_gaps(kps2, min_conf=0.3, max_gap=5)
    # nội suy tuyến tính trên 6 khoảng: t=2 → 50*(2-1)/6 = 8.3333..., ..., t=6 → 41.6666...
    mong = [0.0, 8.333333, 16.666667, 25.0, 33.333333, 41.666667, 50.0]
    nhan = [round(float(day2[t, 5, 0]), 6) for t in range(1, 8)]
    print(f"[fill_gaps] gap=5 khung: x(t=1..7)={nhan}")
    assert nhan == mong
    assert day2[4, 5, 2] == pytest.approx(0.6)  # min(0.8, 0.6)


def test_fill_gaps_conf_bang_nguong_la_hop_le():
    """conf đúng bằng min_conf được coi là HỢP LỆ (điều kiện là conf < min_conf)."""
    kps = np.full((3, 17, 3), 0.3)
    kps[1, 7] = (99.0, 99.0, 0.29)  # chỉ khung giữa thiếu
    day = fill_gaps(kps, min_conf=0.3, max_gap=5)
    assert day[1, 7, 0] == pytest.approx(kps[0, 7, 0])  # nội suy 2 điểm trùng nhau
    assert day[1, 7, 2] == pytest.approx(0.3)


# ----------------------------------------------------- sliding_windows ----


def test_sliding_windows_so_cua_so_dung_cong_thuc():
    """N = 1 + (T - W) // bước khi T ≥ W, ngược lại 0; nội dung cửa sổ đúng khung."""
    rng = np.random.default_rng(7)
    feat = rng.random((200, 4)).astype(np.float32)
    # fps=30: W = round(2*30) = 60, bước = round(0.5*30) = 15
    cua_so, bat_dau = sliding_windows(feat, FPS, win_s=2.0, hop_s=0.5)
    so_mong = 1 + (200 - 60) // 15  # = 10
    print(f"[windows] fps=30 T=200: W=60 buoc=15 N={len(bat_dau)} bat_dau={bat_dau}")
    assert len(bat_dau) == so_mong == 10
    assert cua_so.shape == (10, 60, 4)
    assert bat_dau == list(range(0, 141, 15))
    for i, s in enumerate(bat_dau):
        assert np.array_equal(cua_so[i], feat[s : s + 60])
        assert s + 60 <= 200
    # T < W → 0 cửa sổ, mảng rỗng đúng hình
    cua_so0, bat_dau0 = sliding_windows(feat[:50], FPS, 2.0, 0.5)
    assert cua_so0.shape == (0, 60, 4) and bat_dau0 == []
    # T = W → đúng 1 cửa sổ
    cua_so1, bat_dau1 = sliding_windows(feat[:60], FPS, 2.0, 0.5)
    assert cua_so1.shape == (1, 60, 4) and bat_dau1 == [0]


def test_sliding_windows_fps_le():
    """fps=25: W=50, bước=round(12.5)=12 (làm tròn half-even — ghi trong docstring)."""
    feat = np.zeros((120, 3), dtype=np.float32)
    cua_so, bat_dau = sliding_windows(feat, 25, win_s=2.0, hop_s=0.5)
    so_mong = 1 + (120 - 50) // 12  # = 6
    print(f"[windows] fps=25 T=120: W=50 buoc=12 N={len(bat_dau)}")
    assert len(bat_dau) == so_mong == 6
    assert cua_so.shape == (6, 50, 3)
    assert bat_dau == [0, 12, 24, 36, 48, 60]


def test_sliding_windows_loi_dau_vao():
    feat = np.zeros((100, 4))
    with pytest.raises(ValueError):
        sliding_windows(feat.reshape(10, 10, 4), FPS)  # sai số chiều
    with pytest.raises(ValueError):
        sliding_windows(feat, 0)  # fps <= 0
    with pytest.raises(ValueError):
        sliding_windows(feat, FPS, win_s=0.01)  # W = 0
    with pytest.raises(ValueError):
        sliding_windows(feat, FPS, hop_s=0.01)  # bước = 0


# ------------------------------------------------------- build_features ----


@pytest.mark.parametrize(
    "kind, f_mong",
    [("coords", 34), ("angles", 9), ("coords+angles", 43), ("coords+angles+vel", 86)],
)
def test_build_features_hinh_dang_ten(kind: str, f_mong: int):
    """(T, F) float32; tên cột đủ, không trùng; số cột đúng công thức nhóm."""
    feat, ten = build_features(_tao_kps(), FPS, kind)
    print(f"[build_features] kind={kind}: F={feat.shape[1]} (mong doi {f_mong})")
    assert feat.shape == (5, f_mong)
    assert feat.dtype == np.float32
    assert len(ten) == f_mong
    assert len(set(ten)) == f_mong  # tên không trùng
    assert np.isfinite(feat).all()  # conf đầy đủ → không NaN


def test_build_features_gia_tri_goc_chinh_xac():
    """Tư thế thiết kế: khuỷu/gối trái duỗi 180°, phải gập 90°, thân thẳng đứng.

    Góc chia 180 (ghi rõ): 180° → 1.0; 90° → 0.5; trunk 0° → 0.0.
    """
    feat, ten = build_features(_tao_kps(), FPS, "angles")
    d = dict(zip(ten, feat[0].astype(np.float64).tolist()))
    for cot in ("angle_l_elbow", "angle_l_knee"):
        assert d[cot] == pytest.approx(1.0, abs=1e-6), cot
    for cot in ("angle_r_elbow", "angle_r_knee"):
        assert d[cot] == pytest.approx(0.5, abs=1e-6), cot
    assert d["angle_trunk"] == pytest.approx(0.0, abs=1e-6)
    for cot in ten:  # mọi góc trong [0, 1] (sau chia 180)
        assert 0.0 <= d[cot] <= 1.0, (cot, d[cot])
    gia_tri = {c: round(d[c], 6) for c in ten}
    print(f"[angles] khung 0: {gia_tri}")


def test_build_features_vel_dung_cong_thuc():
    """vel[t] = (feat[t] - feat[t-1]) * fps; khung đầu = 0.

    Chuỗi giả: cả thân tịnh tiến đều (+2/+1 px/khung) → sau chuẩn hoá vel của
    khớp "đi theo thân" = 0 (bất biến tịnh tiến); cổ tay trái trượt tương đối
    +6 px/khung, scale = chiều dài thân = 100 px → vel = (6/100)*30 = 1.8 và
    góc khuỷu trái thay đổi → vel góc ≠ 0.
    """
    feat, ten = build_features(_tao_kps(T=4), FPS, "coords+angles+vel")
    d = {t: i for i, t in enumerate(ten)}
    assert feat[0, d["vel_nose_x"]] == 0.0  # khung đầu = 0
    # tịnh tiến đều cả thân → triệt tiêu sau chuẩn hoá (khớp "đi theo thân")
    assert feat[1, d["vel_nose_x"]] == pytest.approx(0.0, abs=1e-6)
    assert feat[1, d["vel_nose_y"]] == pytest.approx(0.0, abs=1e-6)
    assert feat[1, d["vel_left_knee_x"]] == pytest.approx(0.0, abs=1e-6)
    # cổ tay trái trượt tương đối +6 px/khung → vel_x = (6/100)*30 = 1.8
    assert feat[1, d["vel_left_wrist_x"]] == pytest.approx(1.8, abs=1e-6)
    # góc khuỷu trái thay đổi theo t (cổ tay trượt xa dần trục đứng tay)
    assert abs(feat[1, d["vel_angle_l_elbow"]]) > 1e-4
    # gối trái bất động tương đối → vel góc = 0
    assert feat[2, d["vel_angle_l_knee"]] == pytest.approx(0.0, abs=1e-6)
    print(
        f"[vel] vel_left_wrist_x[1]={float(feat[1, d['vel_left_wrist_x']]):.6f} "
        f"vel_nose_x[1]={float(feat[1, d['vel_nose_x']]):.6f} "
        f"vel_angle_l_elbow[1]={float(feat[1, d['vel_angle_l_elbow']]):.6f} "
        f"vel_angle_l_knee[2]={float(feat[2, d['vel_angle_l_knee']]):.6f}"
    )
    # cột coords gốc không đổi sau khi thêm vel
    feat_ca, ten_ca = build_features(_tao_kps(T=4), FPS, "coords+angles")
    assert np.array_equal(feat[:, : len(ten_ca)], feat_ca)


def test_build_features_loi_dau_vao():
    kps = _tao_kps()
    with pytest.raises(ValueError):
        build_features(kps, FPS, "coords+vel")  # kind không hợp lệ
    with pytest.raises(ValueError):
        build_features(kps, 0, "coords")  # fps <= 0
    with pytest.raises(ValueError):
        build_features(kps, float("nan"), "coords")  # fps NaN
    with pytest.raises(ValueError):
        build_features(kps[:, :10], FPS, "coords")  # sai số khớp
    with pytest.raises(ValueError):
        build_features(np.zeros((0, 17, 3)), FPS, "coords")  # chuỗi rỗng


# ------------------------------------------------------- flip_features ----


def test_flip_features_loi_ten_cot():
    feat = np.zeros((3, 2))
    with pytest.raises(ValueError):
        flip_features(feat, ["a", "b", "c"])  # số cột lệch
    with pytest.raises(KeyError):
        flip_features(feat, ["cot_la", "cot_xau"])  # tên không nhận diện được
