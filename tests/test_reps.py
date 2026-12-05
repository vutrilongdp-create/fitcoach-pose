"""Test đếm rep và đo plank từ keypoint (A05 — bản leader sau BLOCKED lần 3).

Toàn bộ dùng dữ liệu GIẢ. Máy đếm: ngưỡng TUYỆT ĐỐI theo bài (``NGUONG``),
chu kỳ đầy đủ NGHỈ → LÀM → NGHỈ, mỗi pha giữ ≥ max(1, round(0.08·fps)) khung,
thời lượng rời nghỉ → quay lại nghỉ trong [0.3, 8] s; khe NaN ≤ 0.2 s nội suy,
dài hơn → trạng thái không rõ (rep đã xong vẫn giữ). Plank: 3 trạng thái mỗi
khung, thân đo bằng mọi cặp vai–hông còn tin cậy, chỉ vá khe toàn KHÔNG RÕ.

Test hồi quy cho các phản ví dụ checker đánh dấu "REG-checker" (kèm lần: L1/L2/L3).
Các test in số đo ra stdout — chạy pytest với ``-rP`` để in lại làm bằng chứng.
"""

from __future__ import annotations

import numpy as np
import pytest

from fitcoach.seq.reps import (
    NGUONG,
    _dem_chu_ky,
    count_from_keypoints,
    count_reps,
    plank_hold,
    smooth,
)

FPS = 25.0
CHU_KY_S = 1.5  # chu kỳ một rep trong tín hiệu giả


# ---------------------------------------------------------------------------
# Tín hiệu tổng hợp
# ---------------------------------------------------------------------------


def _tin_cos(base: float, amp: float, so_chu_ky: int, seed: int | None = None,
             noise: float = 0.0, bat_dau_cao: bool = True) -> np.ndarray:
    """Cosine ``base ± amp·cos(2πt/CHU_KY_S)``.

    ``bat_dau_cao=True`` (squat/pushup — nghỉ CAO): bắt đầu ở CỰC ĐẠI;
    ``False`` (jumpingjack — nghỉ THẤP): bắt đầu ở CỰC TIỂU (cũng kết thúc ở
    nghỉ vì số chu kỳ nguyên).
    """
    t = np.arange(int(round(so_chu_ky * CHU_KY_S * FPS))) / FPS
    dau = amp if bat_dau_cao else -amp
    s = base + dau * np.cos(2 * np.pi * t / CHU_KY_S)
    if noise > 0:
        s = s + np.random.default_rng(seed).normal(0.0, noise, t.size)
    return s


def _nghi(s: np.ndarray, giay: float, gia_tri: float) -> np.ndarray:
    """Nối thêm đoạn nghỉ (hằng) sau tín hiệu."""
    return np.concatenate([s, np.full(int(round(giay * FPS)), gia_tri)])


# ---------------------------------------------------------------------------
# Khung xương giả theo bài
# ---------------------------------------------------------------------------


def _kps_co_ban(T: int) -> np.ndarray:
    kps = np.zeros((T, 17, 3), dtype=np.float64)
    kps[:, :, 2] = 1.0  # mọi khớp đủ tin cậy mặc định
    return kps


def _gan_diem(kps: np.ndarray, diem: dict[int, tuple[float, float]]) -> None:
    for j, (x, y) in diem.items():
        kps[:, j, 0] = x
        kps[:, j, 1] = y


def _kps_squat(dx: np.ndarray) -> np.ndarray:
    """Gối lệch ngang ``dx`` mỗi bên (hông (0.47/0.53, 0.20), gối (0.5∓dx, 0.40),
    cổ chân (0.48/0.52, 0.60)). dx=0.03 → gối ~178°, dx=0.2 → gối ~98°."""
    kps = _kps_co_ban(dx.size)
    _gan_diem(kps, {
        0: (0.5, 0.02), 1: (0.48, 0.0), 2: (0.52, 0.0), 3: (0.47, 0.02), 4: (0.53, 0.02),
        5: (0.45, 0.15), 6: (0.55, 0.15), 7: (0.44, 0.28), 8: (0.56, 0.28),
        9: (0.43, 0.40), 10: (0.57, 0.40), 11: (0.47, 0.20), 12: (0.53, 0.20),
    })
    kps[:, 13, 0] = 0.5 - dx
    kps[:, 14, 0] = 0.5 + dx
    kps[:, 13, 1] = 0.40
    kps[:, 14, 1] = 0.40
    _gan_diem(kps, {15: (0.48, 0.60), 16: (0.52, 0.60)})
    return kps


def _kps_pushup(dx: np.ndarray) -> np.ndarray:
    """Cổ tay lệch ngang ``dx`` mỗi bên (vai (0.45/0.55, 0.20), khuỷu (0.45/0.55, 0.40),
    cổ tay (0.45∓dx / 0.55±dx, 0.60)). dx=0.04 → khuỷu ~168.7°, dx=0.5 → ~112°."""
    kps = _kps_co_ban(dx.size)
    _gan_diem(kps, {
        0: (0.5, 0.02), 1: (0.48, 0.0), 2: (0.52, 0.0), 3: (0.47, 0.02), 4: (0.53, 0.02),
        5: (0.45, 0.20), 6: (0.55, 0.20), 11: (0.47, 0.55), 12: (0.53, 0.55),
        13: (0.47, 0.75), 14: (0.53, 0.75), 15: (0.47, 0.95), 16: (0.53, 0.95),
    })
    kps[:, 7, 0] = 0.45
    kps[:, 8, 0] = 0.55
    kps[:, 7, 1] = 0.40
    kps[:, 8, 1] = 0.40
    kps[:, 9, 0] = 0.45 - dx
    kps[:, 10, 0] = 0.55 + dx
    kps[:, 9, 1] = 0.60
    kps[:, 10, 1] = 0.60
    return kps


def _kps_jack(ti_le: np.ndarray) -> np.ndarray:
    """Cổ chân cách nhau ``ti_le · rộng vai`` (vai (0.45/0.55, 0.25) → rộng 0.1,
    cổ chân y 0.9). ti_le 0.2 = khép, 4.0 = dang rộng."""
    kps = _kps_co_ban(ti_le.size)
    _gan_diem(kps, {
        0: (0.5, 0.02), 1: (0.48, 0.0), 2: (0.52, 0.0), 3: (0.47, 0.02), 4: (0.53, 0.02),
        5: (0.45, 0.25), 6: (0.55, 0.25), 7: (0.44, 0.38), 8: (0.56, 0.38),
        9: (0.43, 0.50), 10: (0.57, 0.50), 11: (0.47, 0.55), 12: (0.53, 0.55),
        13: (0.48, 0.72), 14: (0.52, 0.72),
    })
    d = ti_le * 0.1
    kps[:, 15, 0] = 0.5 - d / 2
    kps[:, 16, 0] = 0.5 + d / 2
    kps[:, 15, 1] = 0.90
    kps[:, 16, 1] = 0.90
    return kps


def _kps_doan(so_khung: int, tu_the: str, rng: np.random.Generator | None = None,
              drift: float = 0.0, conf_hip: float = 1.0) -> np.ndarray:
    """Đoạn keypoint tư thế đứng thẳng ("dung") hoặc plank ("plank").

    - plank: thân nằm ngang (trung điểm vai (0.15, 0.60), hông (0.50, 0.60) →
      trunk_inclination 90°), toàn thân thẳng (góc hông 180°), chiều dài thân 0.35.
    - dung: thân thẳng đứng (trung điểm vai (0.5, 0.20), hông (0.5, 0.60) → 0°).
    - ``rng``: nhiễu vị trí uniform ±0.0002 (vận tốc ≤ ~0.06 thân/giây — ổn định);
      ``drift``: dịch cả thân theo x mỗi khung (vận tốc lớn); ``conf_hip``: độ
      tin cậy hai hông.
    """
    if tu_the == "plank":
        diem = {
            0: (0.10, 0.56), 1: (0.08, 0.55), 2: (0.12, 0.55), 3: (0.06, 0.57), 4: (0.14, 0.57),
            5: (0.15, 0.58), 6: (0.15, 0.62), 7: (0.32, 0.57), 8: (0.32, 0.63),
            9: (0.48, 0.56), 10: (0.48, 0.64), 11: (0.50, 0.58), 12: (0.50, 0.62),
            13: (0.85, 0.58), 14: (0.85, 0.62), 15: (1.20, 0.58), 16: (1.20, 0.62),
        }
    elif tu_the == "dung":
        diem = {
            0: (0.5, 0.05), 1: (0.48, 0.03), 2: (0.52, 0.03), 3: (0.47, 0.05), 4: (0.53, 0.05),
            5: (0.48, 0.20), 6: (0.52, 0.20), 7: (0.47, 0.35), 8: (0.53, 0.35),
            9: (0.46, 0.50), 10: (0.54, 0.50), 11: (0.48, 0.60), 12: (0.52, 0.60),
            13: (0.48, 1.00), 14: (0.52, 1.00), 15: (0.48, 1.40), 16: (0.52, 1.40),
        }
    else:
        raise ValueError(tu_the)
    kps = _kps_co_ban(so_khung)
    _gan_diem(kps, diem)
    if drift:
        kps[:, :, 0] += drift * np.arange(so_khung).reshape(-1, 1)
    if rng is not None:
        kps[:, :, :2] += rng.uniform(-0.0002, 0.0002, (so_khung, 17, 2))
    kps[:, 11, 2] = conf_hip
    kps[:, 12, 2] = conf_hip
    return kps


# ---------------------------------------------------------------------------
# smooth
# ---------------------------------------------------------------------------


def test_smooth_giu_do_dai_va_giam_nhieu() -> None:
    """Độ dài giữ nguyên; nhiễu giảm rõ; NaN khe ngắn được nội suy."""
    rng = np.random.default_rng(0)
    sach = _tin_cos(130.0, 45.0, 4)
    nhieu = sach + rng.normal(0.0, 2.0, sach.size)
    phang = smooth(nhieu, FPS)
    assert phang.shape == nhieu.shape
    rms_truoc = float(np.sqrt(np.mean((nhieu - sach) ** 2)))
    rms_sau = float(np.sqrt(np.mean((phang - sach) ** 2)))
    assert rms_sau < rms_truoc * 0.7  # ĐO: tỉ số ~0.52 với cửa sổ 11/bậc 2
    co_nan = nhieu.copy()
    co_nan[10:13] = np.nan  # khe 3 khung ≤ 5 → nội suy
    phang_nan = smooth(co_nan, FPS)
    assert np.isfinite(phang_nan).all()
    print(f"[ĐO] smooth: RMS nhiễu {rms_truoc:.3f} → {rms_sau:.3f} (giảm "
          f"{100 * (1 - rms_sau / rms_truoc):.1f}%); khe NaN 3 khung nội suy hữu hạn")


def test_smooth_giu_nan_khe_dai() -> None:
    """Khe NaN > 5 khung GIỮ NaN (không bịa dữ liệu); khe ≤ 5 được vá."""
    sach = _tin_cos(130.0, 45.0, 3)
    khe_dai = sach.copy()
    khe_dai[20:30] = np.nan  # 10 khung > 5
    phang = smooth(khe_dai, FPS)
    assert np.isnan(phang[20:30]).all()
    assert np.isfinite(np.delete(phang, np.s_[20:30])).all()
    khe_ngan = sach.copy()
    khe_ngan[20:23] = np.nan  # 3 khung ≤ 5
    phang_ngan = smooth(khe_ngan, FPS)
    assert np.isfinite(phang_ngan).all()
    print(f"[ĐO] khe 10 khung giữ NaN ({int(np.isnan(phang).sum())} khung); "
          f"khe 3 khung nội suy hết (0 NaN)")


def test_smooth_truong_hop_rieng() -> None:
    """Toàn NaN → nguyên bản; chuỗi quá ngắn không lọc; sai tham số → lỗi."""
    toan_nan = np.full(10, np.nan)
    assert np.isnan(smooth(toan_nan, FPS)).all()
    ngan = np.array([1.0, np.nan])
    ket_qua = smooth(ngan, FPS)
    assert ket_qua.shape == (2,) and np.isfinite(ket_qua).all()
    with pytest.raises(ValueError):
        smooth(np.array([1.0, 2.0, 3.0]), 0.0)
    with pytest.raises(ValueError):
        smooth(np.zeros((3, 2)), FPS)


# ---------------------------------------------------------------------------
# count_reps — tín hiệu tổng hợp
# ---------------------------------------------------------------------------


def test_count_reps_cosine_3_bai_co_nghi() -> None:
    """10 chu kỳ cosine có nhiễu → đủ 10 rep cho cả 3 bài dù đoạn nghỉ (giữa miền
    hay tại đỉnh): rep cuối đã QUAY LẠI NGHỈ được chốt theo phần ngoài-nghỉ đã
    thấy (cận bảo thủ 0.5·min_rep_s)."""
    so_chu_ky = 10
    khoi_luong = {"squat": (130.0, 45.0, 2.0, True), "pushup": (135.0, 40.0, 2.0, True),
                  "jumpingjack": (2.1, 1.9, 0.03, False)}
    for kind, (base, amp, noise, bat_dau_cao) in khoi_luong.items():
        tin = _tin_cos(base, amp, so_chu_ky, seed=1, noise=noise, bat_dau_cao=bat_dau_cao)
        tin_nghi = _nghi(tin, 2.5, base)  # nghỉ giữa miền (không vào vùng nghỉ/làm)
        reps = count_reps(tin_nghi, FPS, kind)
        assert len(reps) == so_chu_ky, (kind, reps)
        dai = [(b - a) / FPS for a, b in reps]
        assert all(0.7 <= d <= 1.3 for d in dai), (kind, dai)  # ngoài-nghỉ 0.58–0.74 chu kỳ
        assert all(reps[i][1] < reps[i + 1][0] for i in range(len(reps) - 1))
        print(f"[ĐO] {kind}: {len(reps)} rep; ngoài-nghỉ {min(dai):.2f}–{max(dai):.2f} s")
    # squat: nghỉ ở ĐỈNH 2 s (kết thúc TRONG vùng nghỉ) → đủ 10
    tin_dinh = _nghi(_tin_cos(130.0, 45.0, so_chu_ky, seed=2, noise=2.0), 2.0, 175.0)
    reps_dinh = count_reps(tin_dinh, FPS, "squat")
    assert len(reps_dinh) == so_chu_ky, reps_dinh
    print(f"[ĐO] squat nghỉ tại đỉnh: {len(reps_dinh)} rep")


def test_count_reps_cung_nhip_25_30_fps() -> None:
    """REG-checker L2 [năng] 2: cùng nhịp 1.5 Hz (chu kỳ 0.667 s) → CÙNG số rep
    (15) ở 25 và 30 fps."""
    tin25 = 2.1 - 1.9 * np.cos(2 * np.pi * 1.5 * np.arange(250) / 25.0)
    tin30 = 2.1 - 1.9 * np.cos(2 * np.pi * 1.5 * np.arange(300) / 30.0)
    reps25 = count_reps(tin25, 25.0, "jumpingjack")
    reps30 = count_reps(tin30, 30.0, "jumpingjack")
    assert len(reps25) == len(reps30) == 15, (reps25, reps30)
    dai25 = [(b - a) / 25.0 for a, b in reps25]
    print(f"[ĐO] jack 1.5 Hz 10 s: fps 25 → {len(reps25)} rep, fps 30 → {len(reps30)} rep "
          f"(ngoài-nghỉ {min(dai25):.2f}–{max(dai25):.2f} s)")


def test_count_reps_nua_dong_tac() -> None:
    """REG-checker L1 [năng] 1: clip cắt giữa động tác → 0 rep (chu kỳ hoàn chỉnh)."""
    xuong = np.concatenate([np.full(50, 170.0),
                            np.linspace(170.0, 90.0, 20), np.full(30, 90.0)])
    assert count_reps(xuong, FPS, "squat") == []
    len_len = np.concatenate([np.full(50, 90.0),
                              np.linspace(90.0, 170.0, 20), np.full(30, 170.0)])
    assert count_reps(len_len, FPS, "squat") == []
    dang = np.concatenate([np.full(50, 0.2),
                           np.linspace(0.2, 4.0, 20), np.full(30, 4.0)])
    assert count_reps(dang, FPS, "jumpingjack") == []
    t = np.arange(int(round(2 * CHU_KY_S * FPS))) / FPS
    tin = 2.1 - 1.9 * np.cos(2 * np.pi * t / CHU_KY_S)  # khép→dang→khép→dang→khép
    reps = count_reps(tin, FPS, "jumpingjack")
    assert len(reps) == 2, reps
    print(f"[ĐO] nửa động tác: xuống/đứng lên/dang rồi dừng đều 0 rep; "
          f"jack 2 chu kỳ hoàn chỉnh → {len(reps)} rep {reps}")


def test_count_reps_nghi_dai_khong_lan_at() -> None:
    """REG-checker L1 [năng] 2 + L2 [vua]: 1 chu kỳ squat 38 khung giữa HAI đoạn
    đứng — giữ nguyên chu kỳ, giữ CẢ HAI độ dài nghỉ 250 và 1500 khung → 1 rep."""
    mot_chu_ky = 170.0 - 40.0 * (1 - np.cos(2 * np.pi * np.arange(38) / 38))  # 170→90→170
    for nghi in (250, 1500):
        tin = np.concatenate([np.full(nghi, 170.0), mot_chu_ky, np.full(nghi, 170.0)])
        reps = count_reps(tin, FPS, "squat")
        assert len(reps) == 1, (nghi, reps)
        dai = (reps[0][1] - reps[0][0]) / FPS
        assert 0.8 <= dai <= 1.4, (nghi, dai)  # ngoài-nghỉ của chu kỳ 38 khung ~1.2 s
        print(f"[ĐO] 1 squat giữa 2 đoạn nghỉ 2×{nghi} khung: {len(reps)} rep {reps} "
              f"({dai:.2f} s)")


def test_count_reps_nhieu_thuan_reg_checker() -> None:
    """REG-checker L1 [năng] 3 + L2 [năng] 1: nhiễu trắng thuần → 0 rep ở NHIỀU FPS."""
    # phản ví dụ L1: seed 3, σ0.25, 250 khung, fps 25
    assert count_reps(2.1 + np.random.default_rng(3).normal(0, 0.25, 250),
                      25.0, "jumpingjack") == []
    # phản ví dụ L2: seed 10, σ0.25, 100 khung, fps 10
    assert count_reps(2.1 + np.random.default_rng(10).normal(0, 0.25, 100),
                      10.0, "jumpingjack") == []
    # độ bền nhiều fps × seed × σ (guard Laplacian độc lập fps)
    for fps in (10.0, 25.0, 30.0):
        T = int(fps * 10)
        for seed, sig_n, kind, base in ((3, 0.25, "jumpingjack", 2.1),
                                        (7, 0.5, "jumpingjack", 2.1),
                                        (17, 2.0, "squat", 130.0),
                                        (23, 3.0, "pushup", 145.0)):
            tin = base + np.random.default_rng(seed).normal(0, sig_n, T)
            assert count_reps(tin, fps, kind) == [], (fps, seed, sig_n, kind)
    print("[ĐO] nhiễu trắng: 2 phản ví dụ checker (L1 seed3 fps25, L2 seed10 fps10) "
          "+ 12 mẫu 10/25/30 fps × σ 0.25–3.0 → đều 0 rep")


def test_count_reps_phang_va_nhieu_thuan() -> None:
    """Tín hiệu phẳng / nhiễu thuần → 0 rep cho cả 3 bài (tiêu chí nghiệm thu phiếu)."""
    assert count_reps(np.full(200, 130.0), FPS, "squat") == []
    assert count_reps(np.full(200, 2.1), FPS, "jumpingjack") == []
    rng = np.random.default_rng(3)
    for kind, base, noise in (("squat", 130.0, 2.0), ("pushup", 145.0, 2.0),
                              ("jumpingjack", 2.1, 0.03)):
        nhieu = base + rng.normal(0.0, noise, 200)
        reps = count_reps(nhieu, FPS, kind)
        assert reps == [], (kind, reps)
    print("[ĐO] phẳng 200 khung → 0 rep (squat, jumpingjack); nhiễu thuần σ2°/σ0.03 "
          "→ 0 rep cho cả 3 bài")


def test_dem_chu_ky_loc_thoi_luong() -> None:
    """Bộ lọc thời lượng trong `_dem_chu_ky`: blip LÀM 2 khung → NGHỈ 2 khung
    (0.08 s) bị loại ở min_rep_s 0.3; nới 0.05 thì được đếm."""
    tin = _tin_cos(130.0, 45.0, 3)  # 3 rep cosine sạch, kết thúc ở vùng nghỉ
    tin_blip = np.concatenate([tin, [86.0, 86.0, 175.0, 175.0]])
    nghi, lam = NGUONG["squat"]
    reps = _dem_chu_ky(tin_blip, FPS, nghi, lam, True, 0.3, 8.0)
    assert len(reps) == 3, reps
    reps_noi = _dem_chu_ky(tin_blip, FPS, nghi, lam, True, 0.05, 8.0)
    assert len(reps_noi) == 4, reps_noi
    print(f"[ĐO] _dem_chu_ky blip 0.08 s: min_rep_s 0.3 → {len(reps)} rep; "
          f"0.05 → {len(reps_noi)} rep (ngưỡng nghỉ {nghi}/làm {lam})")


def test_count_reps_loai_blip_nhan_bang_loc_phang() -> None:
    """Blip 4 khung (2 khung làm + 2 khung nghỉ = 0.08 s < 0.3 s) không thành rep;
    3 rep thật giữ nguyên biên (ngưỡng tuyệt đối không phụ thuộc phần còn lại)."""
    tin = _tin_cos(130.0, 45.0, 3)
    blip = np.array([130.0 - 0.95 * 45.0, 130.0 - 0.95 * 45.0,
                     130.0 + 0.95 * 45.0, 130.0 + 0.95 * 45.0])
    tin_blip = np.concatenate([tin, blip, np.full(62, 130.0)])
    reps = count_reps(tin_blip, FPS, "squat")
    reps_sach = count_reps(tin, FPS, "squat")
    assert len(reps) == len(reps_sach) == 3, (reps, reps_sach)
    assert reps == reps_sach, (reps, reps_sach)
    print(f"[ĐO] blip 4 khung qua count_reps: {len(reps)} rep {reps} = bản không blip")


def test_count_reps_bien_do_toi_thieu_va_nan() -> None:
    """min_amplitude chặn tuỳ ý; NaN khe ngắn (≤ 5) giữa chuỗi không làm mất rep."""
    tin = _tin_cos(130.0, 45.0, 3)
    assert count_reps(tin, FPS, "squat", min_amplitude=1e9) == []
    co_nan = tin.copy()
    co_nan[50:54] = np.nan  # 4 khung giữa chu kỳ 2 (0.16 s ≤ 5 → nội suy)
    reps_nan = count_reps(co_nan, FPS, "squat")
    reps_sach = count_reps(tin, FPS, "squat")
    assert len(reps_nan) == len(reps_sach) == 3, (reps_nan, reps_sach)
    assert count_reps(np.array([np.nan, np.nan, 130.0, np.nan]), FPS, "squat") == []
    print(f"[ĐO] NaN 4 khung giữa chuỗi: {len(reps_nan)} rep = bản sạch; "
          f"biên 1e9 → 0 rep")


def test_count_reps_gap_nan_dai_dat_lai() -> None:
    """REG-checker L1 [năng] 4 + L2 [vua]: chuỗi đi qua vùng nghỉ → vùng làm việc
    → mất quan sát 50 khung → vùng nghỉ: máy đếm KHÔNG đếm xuyên khe; đối chứng
    chuỗi đầy đủ cùng hình dạng → có rep."""
    # đứng 20 (nghỉ) → ngồi đáy 20 (làm việc) → MẤT 50 khung → đứng 20 (nghỉ)
    dx_mat = np.concatenate([np.full(20, 0.03), np.full(20, 0.2),
                             np.full(50, 0.2), np.full(20, 0.03)])
    kps_mat = _kps_squat(dx_mat)
    kps_mat[40:90, :, 2] = 0.0  # mất quan sát đúng 50 khung (fill_gaps không vá)
    reps_mat = count_from_keypoints(kps_mat, FPS, "squat")
    assert reps_mat == [], reps_mat
    # đối chứng: cùng hình dạng KHÔNG mất quan sát → rep được đếm
    kps_du = _kps_squat(np.concatenate([np.full(20, 0.03), np.full(20, 0.2),
                                        np.full(50, 0.2), np.full(20, 0.03)]))
    so_du = len(count_from_keypoints(kps_du, FPS, "squat"))
    assert so_du == 1, so_du
    print(f"[ĐO] đứng→ngồi→mất 50 khung→đứng: {len(reps_mat)} rep (không đếm xuyên khe); "
          f"đầy đủ quan sát cùng hình dạng: {so_du} rep")


def test_count_reps_dau_vao_sai() -> None:
    with pytest.raises(ValueError):
        count_reps(np.zeros(50), FPS, "plank")
    with pytest.raises(ValueError):
        count_reps(np.zeros((50, 2)), FPS, "squat")
    with pytest.raises(ValueError):
        count_reps(np.zeros(50), 0.0, "squat")


# ---------------------------------------------------------------------------
# count_from_keypoints — khung xương giả hình học
# ---------------------------------------------------------------------------


def test_count_from_keypoints_squat() -> None:
    """3 chu kỳ gập/duỗi gối (cosine dx 0.03→0.2, bắt đầu đứng) → đúng 3 rep."""
    t = np.arange(int(round(3 * CHU_KY_S * FPS))) / FPS
    dx = 0.115 - 0.085 * np.cos(2 * np.pi * t / CHU_KY_S)
    reps = count_from_keypoints(_kps_squat(dx), FPS, "squat")
    assert len(reps) == 3, reps
    dai = [(b - a) / FPS for a, b in reps]
    assert all(0.8 <= d <= 1.6 for d in dai), dai
    print(f"[ĐO] squat kps: {len(reps)} rep, thời lượng {[round(x, 2) for x in dai]} s")


def test_count_from_keypoints_pushup() -> None:
    """3 chu kỳ hạ/nâng thân (cosine dx 0.04→1.3, khuỷu ~168.7°→~98.7°, bắt đầu
    tay thẳng) → đúng 3 rep."""
    t = np.arange(int(round(3 * CHU_KY_S * FPS))) / FPS
    dx = 0.67 - 0.63 * np.cos(2 * np.pi * t / CHU_KY_S)
    reps = count_from_keypoints(_kps_pushup(dx), FPS, "pushup")
    assert len(reps) == 3, reps
    dai = [(b - a) / FPS for a, b in reps]
    assert all(0.8 <= d <= 1.6 for d in dai), dai
    print(f"[ĐO] pushup kps: {len(reps)} rep, thời lượng {[round(x, 2) for x in dai]} s")


def test_count_from_keypoints_jumpingjack() -> None:
    """4 chu kỳ khép/dang chân (cosine tỉ lệ 0.2→4.0, bắt đầu khép) → đúng 4 rep."""
    t = np.arange(int(round(4 * CHU_KY_S * FPS))) / FPS
    ti_le = 2.1 - 1.9 * np.cos(2 * np.pi * t / CHU_KY_S)
    reps = count_from_keypoints(_kps_jack(ti_le), FPS, "jumpingjack")
    assert len(reps) == 4, reps
    dai = [(b - a) / FPS for a, b in reps]
    assert all(0.8 <= d <= 1.6 for d in dai), dai
    print(f"[ĐO] jumpingjack kps: {len(reps)} rep, thời lượng {[round(x, 2) for x in dai]} s")


def test_count_reps_lunge_nguong_rieng() -> None:
    """S7: lunge dùng ngưỡng (155, 125) — chu kỳ gối 175°↔122° (lunge nông hơn squat)
    → lunge đủ 6 rep, squat (làm ≤ 120°) 0 rep; dưới 125° mà không về ≥ 155° → 0 rep."""
    assert NGUONG["lunge"] == (155.0, 125.0)
    tin = _tin_cos(148.5, 26.5, 6, seed=3, noise=1.0)  # 122° ↔ 175°
    reps_lunge = count_reps(tin, FPS, "lunge")
    assert len(reps_lunge) == 6, reps_lunge
    assert count_reps(tin, FPS, "squat") == []
    # không bao giờ đứng thẳng lại (gối ≤ 150°) → không có chu kỳ đầy đủ
    assert count_reps(_tin_cos(125.0, 25.0, 6), FPS, "lunge") == []
    print(f"[ĐO] lunge 175↔122°: lunge {len(reps_lunge)} rep, squat 0 rep")


def test_count_from_keypoints_lunge() -> None:
    """3 chu kỳ lunge bằng khung xương giả: gối trái (chân trước) gập sâu, gối phải
    (chân sau) gập ít hơn → trung bình hai gối vẫn qua 125° → đúng 3 rep."""
    t = np.arange(int(round(3 * CHU_KY_S * FPS))) / FPS
    dx = 0.115 - 0.085 * np.cos(2 * np.pi * t / CHU_KY_S)
    kps = _kps_squat(dx)
    kps[:, 14, 0] = 0.5 + 0.03 + 0.5 * (dx - 0.03)  # gối phải chỉ lệch nửa biên độ
    reps = count_from_keypoints(kps, FPS, "lunge")
    assert len(reps) == 3, reps
    dai = [(b - a) / FPS for a, b in reps]
    assert all(0.6 <= d <= 1.6 for d in dai), dai
    print(f"[ĐO] lunge kps: {len(reps)} rep, thời lượng {[round(x, 2) for x in dai]} s")


def test_count_from_keypoints_dau_vao_sai() -> None:
    with pytest.raises(ValueError):
        count_from_keypoints(np.zeros((10, 17, 3)), FPS, "plank")
    with pytest.raises(ValueError):
        count_from_keypoints(np.zeros((10, 16, 3)), FPS, "squat")
    with pytest.raises(ValueError):
        count_from_keypoints(np.zeros((10, 17, 3)), -1.0, "squat")


# ---------------------------------------------------------------------------
# plank_hold
# ---------------------------------------------------------------------------


# Ngưỡng A05 cũ (khung liền khung, ±25°): các test logic vá khe dưới đây dùng tư thế
# "nhảy tức thời" giữa đứng và plank; với cửa sổ tốc độ 1 s (mặc định S6) cú nhảy làm
# ~1 s đầu đoạn sau bị coi là chuyển động — hành vi đó có test riêng.
_A05 = dict(toc_do_max=0.10, lech_ngang_max=25.0, goc_hong_min=150.0, cua_so_toc_do_s=0.0)


def test_plank_hold_doan_dung() -> None:
    """plank 5 s + đứng 3 s + plank 2 s → đúng 2 đoạn, thời lượng sai số ≤ 0.2 s."""
    rng = np.random.default_rng(4)
    kps = np.concatenate([
        _kps_doan(125, "plank", rng=rng),   # 0..124  (5.0 s)
        _kps_doan(75, "dung"),              # 125..199 — đủ dữ liệu, sai tư thế
        _kps_doan(50, "plank", rng=rng),    # 200..249 (2.0 s)
    ])
    holds = plank_hold(kps, FPS, **_A05)
    assert len(holds) == 2, holds
    (a0, b0, d0), (a1, b1, d1) = holds
    assert abs(d0 - 5.0) <= 0.2 and abs(d1 - 2.0) <= 0.2
    assert a0 == 0 and b0 == 124
    assert 199 <= a1 <= 201 and b1 == 249
    print(f"[ĐO] plank_hold: {[(a, b, round(d, 2)) for a, b, d in holds]}")


def test_plank_hold_chi_va_khe_mat_quan_sat() -> None:
    """REG-checker L1 [năng] 5 + L2 [năng] 3: khe khung ĐỨNG (đủ dữ liệu) tách đoạn
    kể cả khi hạ conf GỐI TRÁI (khớp không dùng cho thân/vận tốc); khe MẤT THÂN
    mới được vá."""
    rng = np.random.default_rng(5)
    # 15 plank + 3 ĐỨNG + 15 plank → 2 đoạn 0.6 s < 1 s → 0 đoạn giữ
    kps_dung = np.concatenate([_kps_doan(15, "plank", rng=rng),
                               _kps_doan(3, "dung"),
                               _kps_doan(15, "plank", rng=rng)])
    holds_dung = plank_hold(kps_dung, FPS, **_A05)
    assert holds_dung == [], holds_dung
    # PHẢN VÍ DỤ L2: hạ conf GỐI TRÁI (khớp 13) trong 3 khung đứng — thân vẫn đo
    # được (trunk 0°) → KHÔNG được vá → 0 đoạn (bản 2 vá sai thành 1.32 s)
    kps_goi = np.concatenate([_kps_doan(15, "plank", rng=rng),
                              _kps_doan(3, "dung"),
                              _kps_doan(15, "plank", rng=rng)])
    kps_goi[15:18, 13, 2] = 0.1
    holds_goi = plank_hold(kps_goi, FPS, **_A05)
    assert holds_goi == [], holds_goi
    # khe MẤT THÂN (2 vai + 2 hông) 3 khung giữa 2 đoạn plank 1.2 s → vá → 1 đoạn
    kps_mat = np.concatenate([_kps_doan(30, "plank", rng=rng),
                              _kps_doan(3, "dung"),
                              _kps_doan(30, "plank", rng=rng)])
    kps_mat[30:33, 5, 2] = 0.05
    kps_mat[30:33, 6, 2] = 0.05
    kps_mat[30:33, 11, 2] = 0.05
    kps_mat[30:33, 12, 2] = 0.05
    holds_mat = plank_hold(kps_mat, FPS, **_A05)
    assert len(holds_mat) == 1, holds_mat
    assert abs(holds_mat[0][2] - 2.52) <= 0.2, holds_mat
    # khe trộn (mất thân + khung đứng đủ dữ liệu) → KHÔNG vá → 2 đoạn
    kps_tron = np.concatenate([_kps_doan(30, "plank", rng=rng),
                               _kps_doan(3, "dung"),
                               _kps_doan(30, "plank", rng=rng)])
    kps_tron[30, :, 2] = 0.05
    kps_tron[32, :, 2] = 0.05
    holds_tron = plank_hold(kps_tron, FPS, **_A05)
    assert len(holds_tron) == 2, holds_tron
    print(f"[ĐO] khe đứng đủ dữ liệu: {len(holds_dung)} đoạn; khe đứng + gối trái "
          f"conf 0.1 (phản ví dụ L2): {len(holds_goi)} đoạn; khe mất thân sạch: "
          f"{len(holds_mat)} đoạn {holds_mat}; khe trộn: {len(holds_tron)} đoạn")


def test_plank_hold_va_khe() -> None:
    """Mất tin cậy 3 khung (0.12 s ≤ 0.2 s) → vá thành 1 đoạn; mất 0.6 s → tách 2 đoạn."""
    rng = np.random.default_rng(6)
    kps_ngan = _kps_doan(125, "plank", rng=rng)
    kps_ngan[60:63, :, 2] = 0.05
    holds_ngan = plank_hold(kps_ngan, FPS)
    assert len(holds_ngan) == 1, holds_ngan
    assert abs(holds_ngan[0][2] - 5.0) <= 0.2, holds_ngan
    kps_dai = _kps_doan(125, "plank", rng=rng)
    kps_dai[60:75, :, 2] = 0.05
    holds_dai = plank_hold(kps_dai, FPS)
    assert len(holds_dai) == 2, holds_dai
    assert abs(holds_dai[0][2] - 2.4) <= 0.2 and abs(holds_dai[1][2] - 2.0) <= 0.2
    print(f"[ĐO] khe 0.12 s → {[(a, b, round(d, 2)) for a, b, d in holds_ngan]}; "
          f"khe 0.6 s → {[(a, b, round(d, 2)) for a, b, d in holds_dai]}")


def test_plank_hold_loai_bo_sai_dieu_kien() -> None:
    """Hông/vai thiếu tin cậy → không giữ; thân trôi nhanh → không giữ; đứng → không giữ."""
    kps_conf = _kps_doan(125, "plank", conf_hip=0.1)
    assert plank_hold(kps_conf, FPS) == []
    kps_vai = _kps_doan(125, "plank")
    kps_vai[:, 5, 2] = 0.1
    kps_vai[:, 6, 2] = 0.1
    assert plank_hold(kps_vai, FPS) == []
    kps_troi = _kps_doan(125, "plank", drift=0.05)
    assert plank_hold(kps_troi, FPS) == []
    assert plank_hold(_kps_doan(125, "dung"), FPS) == []
    print("[ĐO] plank_hold loại bỏ: hông conf 0.1 → 0; vai conf 0.1 → 0; "
          "trôi 0.05/khung → 0; đứng thẳng → 0 (tất cả 0 đoạn giữ)")


def test_plank_hold_cua_so_toc_do_chong_rung() -> None:
    """S6: khớp rung giữa các khung (giống N1) làm hỏng ngưỡng tốc độ khung-liền-khung;
    đo tốc độ qua cửa sổ 1 s thì rung triệt tiêu, còn thân trôi thật vẫn bị loại."""
    rng = np.random.default_rng(6)
    kps = _kps_doan(125, "plank")
    kps[:, :, :2] += rng.uniform(-0.01, 0.01, (125, 17, 2))  # rung ±0,01 ≈ ±3% thân
    assert plank_hold(kps, FPS, **_A05) == []                 # A05: rung bị coi là chuyển động
    holds = plank_hold(kps, FPS)                              # mặc định S6: cửa sổ 1 s
    assert len(holds) == 1 and holds[0][2] >= 4.0
    troi = _kps_doan(125, "plank", drift=0.05)
    assert plank_hold(troi, FPS) == []
    # cửa sổ 0 = so với lần quan sát liền trước (hành vi A05)
    sach = _kps_doan(125, "plank", rng=rng)
    assert plank_hold(sach, FPS, **{**_A05, "cua_so_toc_do_s": 0.0}) == plank_hold(sach, FPS, **_A05)


def test_plank_hold_cua_so_tre_bat_dau_toi_da_1s() -> None:
    """Hệ quả cửa sổ 1 s: sau cú chuyển tư thế, đoạn giữ được nhận trễ tối đa ~1 s
    (tốc độ còn so với vị trí trước khi vào thế); điểm kết thúc không trễ."""
    rng = np.random.default_rng(7)
    kps = np.concatenate([_kps_doan(75, "dung"), _kps_doan(125, "plank", rng=rng)])  # plank từ khung 75
    holds = plank_hold(kps, FPS)
    assert len(holds) == 1, holds
    a, b, _ = holds[0]
    assert 75 <= a <= 75 + round(1.0 * FPS) and b == 199


def test_plank_hold_nguong_nghieng_va_hong_tham_so() -> None:
    """Thân nghiêng ~60° so với phương đứng (plank thẳng tay nhìn chéo): loại ở ±25°, nhận ở ±35°;
    góc hông chỉ ~145° bị loại ở 150°, nhận ở 140°."""
    kps = _kps_doan(125, "plank")
    kps[:, [5, 6], 1] -= 0.20  # nâng vai: vec vai–hông (−0.35, −0.20) → nghiêng ≈ 60°
    assert plank_hold(kps, FPS, **_A05) == []
    assert len(plank_hold(kps, FPS, **{**_A05, "lech_ngang_max": 35.0, "goc_hong_min": 140.0})) == 1


def test_plank_hold_dau_vao_sai() -> None:
    with pytest.raises(ValueError):
        plank_hold(np.zeros((10, 17, 3)), 0.0)
    with pytest.raises(ValueError):
        plank_hold(np.zeros((10, 16, 3)), FPS)
    with pytest.raises(ValueError):
        plank_hold(np.zeros((0, 17, 3)), FPS)


# ---------------------------------------------------------------------------
# Hồi quy phản ví dụ checker lần 3 (REG-checker L3) + tiêu chí chỉ đạo leader
# ---------------------------------------------------------------------------


def _chu_ky_codex(n: int = 38) -> np.ndarray:
    """Một chu kỳ squat của checker: 130 + 40·cos(2πn/38) (170 → 90 → 170)."""
    return 130.0 + 40.0 * np.cos(2 * np.pi * np.arange(n) / n)


def test_reg_l3_nhieu_trang_moi_fps_do_dai() -> None:
    """REG-checker L3 [nặng] 1: nhiễu trắng clip ngắn (seed 74, 20 khung, 10 fps)
    → 0 rep; lưới seed {3, 10, 74} × T {20, 100, 250} × fps {10, 25, 30} → 0."""
    assert count_reps(2.1 + np.random.default_rng(74).normal(0, 0.25, 20), 10,
                      "jumpingjack") == []
    so_mau = 0
    for seed in (3, 10, 74):
        for T in (20, 100, 250):
            for fps in (10.0, 25.0, 30.0):
                rng = np.random.default_rng(seed)
                assert count_reps(2.1 + rng.normal(0, 0.25, T), fps, "jumpingjack") == []
                assert count_reps(130.0 + rng.normal(0, 3.0, T), fps, "squat") == []
                assert count_reps(130.0 + rng.normal(0, 3.0, T), fps, "pushup") == []
                so_mau += 3
    print(f"[ĐO] nhiễu trắng: phản ví dụ L3 + {so_mau} mẫu (3 seed × 3 T × 3 fps × 3 bài) → 0 rep")


def test_reg_l3_nghi_dai_va_khe_khong_mat_rep() -> None:
    """REG-checker L3 [nặng] 2: rep đã hoàn tất không bị mất bởi nghỉ dài hay khe NaN
    phía sau."""
    c = _chu_ky_codex()
    hai = np.concatenate([c, np.full(500, 170.0), c])
    assert len(count_reps(hai, 25.0, "squat")) == 2
    khe = np.concatenate([c, np.full(10, np.nan), np.full(25, 170.0)])
    assert len(count_reps(khe, 25.0, "squat")) == 1
    for nghi in (250, 1500):
        tin = np.concatenate([np.full(nghi, 170.0), c, np.full(nghi, 170.0)])
        reps = count_reps(tin, 25.0, "squat")
        assert len(reps) == 1, (nghi, reps)
        assert (reps[0][1] - reps[0][0]) / 25.0 < 1.52  # nghỉ không tính vào thời lượng
    print("[ĐO] [c, nghỉ 500, c] → 2; [c, 10 NaN, nghỉ 25] → 1; c giữa 2×250 / 2×1500 nghỉ → 1")


def test_reg_l3_giu_130_dao_dong_nho() -> None:
    """REG-checker L3 [nặng] 3: giữ 130° dao động nhỏ (±8°) giữa hai đoạn đứng →
    không vào vùng làm việc → 0 rep (không còn ngưỡng phân vị để đảo chiều)."""
    t = np.arange(250) / 25.0
    giu = 130.0 + 8.0 * np.sin(2 * np.pi * 1.0 * t)
    tin = np.concatenate([np.full(100, 170.0), giu, np.full(100, 170.0)])
    assert count_reps(tin, 25.0, "squat") == []
    assert count_reps(giu, 25.0, "squat") == []
    print("[ĐO] giữ 130° ± 8° (có/không đoạn đứng hai đầu) → 0 rep")


def test_count_reps_nua_chu_ky_va_khe_dai() -> None:
    """Bắt đầu ở đáy rồi đứng lên → 0; dang chân rồi dừng → 0; khe NaN dài giữa
    pha làm việc → không đếm xuyên khe; khe NaN ngắn (≤ 0.2 s) → vẫn đếm."""
    day_len = np.concatenate([np.full(30, 90.0), np.linspace(90, 170, 15), np.full(30, 170.0)])
    assert count_reps(day_len, 25.0, "squat") == []
    dang = np.concatenate([np.full(30, 0.3), np.linspace(0.3, 3.0, 10), np.full(30, 3.0)])
    assert count_reps(dang, 25.0, "jumpingjack") == []
    c = _chu_ky_codex()
    xuyen = np.concatenate([np.full(30, 170.0), c[:19], np.full(20, np.nan), c[19:],
                            np.full(30, 170.0)])
    assert count_reps(xuyen, 25.0, "squat") == []
    ngan = np.concatenate([np.full(30, 170.0), c[:19], np.full(4, np.nan), c[19:],
                           np.full(30, 170.0)])
    assert len(count_reps(ngan, 25.0, "squat")) == 1
    print("[ĐO] đáy→đứng 0; dang rồi dừng 0; khe 20 NaN giữa rep 0; khe 4 NaN giữa rep 1")


def test_count_reps_nguong_ghi_de_va_kiem_tra() -> None:
    """``nguong`` ghi đè ngưỡng (biên độ nhỏ vẫn đếm được khi hiệu chỉnh); cặp
    ngưỡng không tách hai vùng → ValueError."""
    t = np.arange(int(round(3 * CHU_KY_S * FPS))) / FPS
    nho = 150.0 + 15.0 * np.cos(2 * np.pi * t / CHU_KY_S)  # 135..165: không chạm ≤ 120
    assert count_reps(nho, FPS, "squat") == []
    assert len(count_reps(nho, FPS, "squat", nguong=(160.0, 140.0))) == 3
    with pytest.raises(ValueError):
        count_reps(nho, FPS, "squat", nguong=(120.0, 155.0))
    with pytest.raises(ValueError):
        count_reps(nho, FPS, "jumpingjack", nguong=(1.6, 0.8))


def test_reg_l3_plank_mot_vai_bi_che() -> None:
    """REG-checker L3 [nặng] 4: 15 plank + 3 ĐỨNG (vai TRÁI conf 0.1) + 15 plank —
    cặp vai–hông phải vẫn đo được thân thẳng đứng → KHÔNG PLANK → không vá → 0
    đoạn ≥ 1 s (bản GLM vá thành (0, 32, 1.32))."""
    rng = np.random.default_rng(5)
    kps = np.concatenate([_kps_doan(15, "plank", rng=rng), _kps_doan(3, "dung"),
                          _kps_doan(15, "plank", rng=rng)])
    kps[15:18, 5, 2] = 0.1
    assert plank_hold(kps, FPS, **_A05) == []
    # cùng cấu hình nhưng plank dài 30 khung mỗi phía → 2 đoạn tách rời
    kps2 = np.concatenate([_kps_doan(30, "plank", rng=rng), _kps_doan(3, "dung"),
                           _kps_doan(30, "plank", rng=rng)])
    kps2[30:33, 5, 2] = 0.1
    holds = plank_hold(kps2, FPS, **_A05)
    assert len(holds) == 2, holds
    # một vai bị che SUỐT clip plank → vẫn đo được thân bằng cặp bên kia → 1 đoạn
    kps3 = _kps_doan(125, "plank", rng=rng)
    kps3[:, 5, 2] = 0.1
    holds3 = plank_hold(kps3, FPS, **_A05)
    assert len(holds3) == 1 and abs(holds3[0][2] - 5.0) <= 0.2, holds3
    print(f"[ĐO] plank một vai che: khe đứng 3 khung → 0 / {len(holds)} đoạn; "
          f"che suốt 5 s → {[(a, b, round(d, 2)) for a, b, d in holds3]}")
