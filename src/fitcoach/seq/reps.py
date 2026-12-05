"""Đếm rep (squat / pushup / lunge / jumpingjack) và đo thời gian giữ plank từ keypoint.

Đầu vào chuẩn: ``kps`` hình (T, 17, 3) = (x, y, độ tin cậy) theo thứ tự
``fitcoach.pose.keypoints.COCO17``, toạ độ pixel ảnh gốc; ``fps`` của clip.
API theo phiếu A05: ``smooth`` · ``count_reps`` · ``plank_hold`` ·
``count_from_keypoints``.

Bản leader (19/11, sau BLOCKED lần 3). Ba bản GLM dùng ngưỡng TƯƠNG ĐỐI (phân vị,
rolling range, chặn Laplacian) và lần nào checker cũng tìm được phản ví dụ:
nhiễu trắng sinh rep, ngưỡng đảo chiều, mất rep sau nghỉ dài. Bản này đổi
thuật toán, không vá thêm:

- **Ngưỡng TUYỆT ĐỐI theo bài** (``NGUONG``: vùng nghỉ / vùng làm việc). Chọn
  từ phân bố ĐO trên 223 clip UCF101 có cache MediaPipe (p5/p95 từng clip, xem
  ``reports/tasks/A05.md`` mục leader): squat gối nghỉ ≥ 155°, làm ≤ 120°;
  pushup khuỷu nghỉ ≥ 145°, làm ≤ 110°; jumpingjack độ dang chân / rộng vai
  nghỉ ≤ 0.8, làm ≥ 1.6; lunge (thêm 29/11, S7) gối trung bình hai bên nghỉ ≥ 155°,
  làm ≤ 125° (p10 của p95 / p90 của p5 trên 84 clip Lunges, cache MediaPipe). Nhiễu quanh một tư thế không thể vừa vào vùng nghỉ
  vừa vào vùng làm việc → không sinh rep. Ghi đè qua tham số ``nguong``.
- **Máy trạng thái chu kỳ đầy đủ** NGHỈ → LÀM → NGHỈ. Một vùng chỉ được xác
  nhận khi có ≥ ``k = max(1, round(0.08·fps))`` khung liên tiếp trong vùng.
  ``start`` = khung đầu tiên sau khung nghỉ cuối, ``end`` = khung đầu tiên quay
  lại vùng nghỉ. Thời lượng ``(end − start)/fps`` phải trong
  [``min_rep_s``, ``max_rep_s``] = [0.3, 8] s mặc định. Thời gian nghỉ không
  tính vào thời lượng rep. Rep đã hoàn tất không bị bỏ bởi khe/nghỉ phía sau.
- **Thiếu dữ liệu**: khe NaN ≤ ``round(0.2·fps)`` khung có láng giềng hai bên
  được nội suy tuyến tính; khe dài hơn (hoặc ở mép) → trạng thái KHÔNG RÕ, rep
  dang dở bị bỏ, phải thấy lại vùng nghỉ mới đếm tiếp.
- **Lọc**: trung vị 3 khung (bỏ gai một khung), không Savitzky–Golay trong
  đường đếm. ``smooth`` (Savitzky–Golay) giữ cho hiển thị/tương thích.
- **``plank_hold``**: mỗi khung một trong 3 trạng thái — PLANK / KHÔNG PLANK /
  KHÔNG RÕ. Thân đo bằng MỌI cặp vai–hông cùng bên còn tin cậy (một vai bị che
  vẫn đo được thân bằng cặp bên kia). KHÔNG PLANK khi thân đo được mà không
  ngang, hông gập, hoặc chuyển động nhanh. KHÔNG RÕ khi không cặp nào đo được
  hoặc không bên nào đo được góc hông. Chỉ vá khe toàn KHÔNG RÕ ≤ ``gap_s``
  giữa hai đoạn PLANK. Vận tốc so với lần quan sát gần nhất của CÙNG cặp
  (chia cho khoảng thời gian thật) — không có miễn trừ sau khe.
- ``count_from_keypoints``: ``fill_gaps`` (A01) → tín hiệu → ``count_reps``.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from fitcoach.pose.keypoints import joint_angles
from fitcoach.seq.features import fill_gaps

__all__ = [
    "NGUONG",
    "smooth",
    "count_reps",
    "plank_hold",
    "count_from_keypoints",
]

CAC_KIND = ("squat", "pushup", "lunge", "jumpingjack")

# (ngưỡng vùng nghỉ, ngưỡng vùng làm việc) và hướng: squat/pushup/lunge nghỉ CAO
# (góc duỗi), jumpingjack nghỉ THẤP (chân khép). Nguồn số: reports/tasks/A05.md, lunge: S7.md.
NGUONG: dict[str, tuple[float, float]] = {
    "squat": (155.0, 120.0),       # góc gối (độ): nghỉ ≥ 155, làm ≤ 120
    "pushup": (145.0, 110.0),      # góc khuỷu (độ): nghỉ ≥ 145, làm ≤ 110
    "lunge": (155.0, 125.0),       # góc gối TB hai bên (độ): nghỉ ≥ 155, làm ≤ 125
    "jumpingjack": (0.8, 1.6),     # cổ chân / rộng vai: nghỉ ≤ 0.8, làm ≥ 1.6
}
_NGHI_CAO = {"squat": True, "pushup": True, "lunge": True, "jumpingjack": False}

_MIN_REP_S = 0.3
_MAX_REP_S = 8.0
_GIU_PHA_S = 0.08    # mỗi pha phải giữ ≥ max(1, round(0.08·fps)) khung
_KHE_NOI_S = 0.2     # khe NaN ≤ 0.2 s được nội suy trong đường đếm

# smooth (Savitzky–Golay) — giữ cho hiển thị; khe NaN tối đa được nội suy
_GAP_TOI_DA = 5

_CONF_TOI_THIEU = 0.3

# cặp (vai, hông, gối) cùng bên — COCO17
_CAP_THAN = ((5, 11, 13), (6, 12, 14))


def _kiem_tra_kps(kps: np.ndarray) -> np.ndarray:
    """Kiểm tra hình (T, 17, 3), T ≥ 1; trả về mảng float64 mới."""
    kps = np.asarray(kps, dtype=np.float64)
    if kps.ndim != 3 or kps.shape[1:] != (17, 3):
        raise ValueError(f"kps phải có hình (T, 17, 3), nhận được {kps.shape}")
    if kps.shape[0] < 1:
        raise ValueError("chuỗi keypoint rỗng (T = 0)")
    return kps


def _kiem_tra_fps(fps: float) -> float:
    """fps phải hữu hạn > 0; trả về float."""
    fps = float(fps)
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    return fps


def _doan_run(mask: np.ndarray, gia_tri: bool) -> list[tuple[int, int]]:
    """Các đoạn liên tục mà ``mask == gia_tri`` → list (a, b) gồm cả hai đầu."""
    m = np.asarray(mask, dtype=bool)
    if not gia_tri:
        m = ~m
    day = np.concatenate(([False], m, [False])).astype(np.int8)
    chuyen = np.diff(day)
    bat_dau = np.flatnonzero(chuyen == 1)
    ket_thuc = np.flatnonzero(chuyen == -1) - 1
    return [(int(a), int(b)) for a, b in zip(bat_dau, ket_thuc)]


def _noi_suy_khe_ngan(s: np.ndarray, max_gap: int) -> np.ndarray:
    """Nội suy tuyến tính các khe NaN dài ≤ ``max_gap`` có láng giềng hai bên;
    khe dài hơn và khe chạm mép giữ NaN."""
    s = s.copy()
    T = s.size
    hop_le = np.isfinite(s)
    if hop_le.all() or not hop_le.any():
        return s
    idx = np.flatnonzero(hop_le)
    for a, b in _doan_run(hop_le, False):
        if a < 1 or b > T - 2 or (b - a + 1) > max_gap:
            continue
        s[a : b + 1] = np.interp(np.arange(a, b + 1), idx, s[idx])
    return s


def smooth(signal: np.ndarray, fps: float) -> np.ndarray:
    """Làm mượt tín hiệu 1D bằng Savitzky–Golay (dùng cho HIỂN THỊ — đường đếm
    rep không dùng hàm này); trả về float64 cùng độ dài.

    - NaN: khe ≤ 5 khung có láng giềng hai bên được nội suy; khe dài hơn GIỮ
      NaN; khe chạm mép điền biên gần nhất (chỉ để lọc chạy được).
    - Cửa sổ = làm tròn(0.4·fps), ép lẻ, ≤ độ dài chuỗi; cửa sổ < 3 → chỉ nội
      suy. Bậc 2 khi cửa sổ ≥ 5, ngược lại 1; ``mode="interp"``.
    """
    s = np.asarray(signal, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"signal phải là mảng 1 chiều, nhận được hình {s.shape}")
    fps = _kiem_tra_fps(fps)
    if not np.isfinite(s).any():
        return s.copy()
    T = s.size
    hop_le = np.isfinite(s)
    khe_dai = np.zeros(T, dtype=bool)
    for a, b in _doan_run(hop_le, False):
        if (b - a + 1) > _GAP_TOI_DA and a >= 1 and b <= T - 2:
            khe_dai[a : b + 1] = True
    idx = np.flatnonzero(hop_le)
    ban_loc = np.interp(np.arange(T), idx, s[idx]) if idx.size < T else s.copy()
    cua_so = int(round(0.4 * fps))
    if cua_so % 2 == 0:
        cua_so += 1
    cua_so = min(cua_so, T if T % 2 == 1 else T - 1)
    if cua_so >= 3:
        bac = 2 if cua_so >= 5 else 1
        ban_loc = savgol_filter(ban_loc, window_length=cua_so, polyorder=bac, mode="interp")
    ban_loc[khe_dai] = np.nan
    return ban_loc


def _loc_trung_vi_3(s: np.ndarray) -> np.ndarray:
    """Trung vị 3 khung trên từng đoạn hữu hạn (NaN không lan sang láng giềng)."""
    ra = s.copy()
    for a, b in _doan_run(np.isfinite(s), True):
        if b - a + 1 >= 3:
            ra[a : b + 1] = median_filter(s[a : b + 1], size=3, mode="nearest")
    return ra


def _dem_chu_ky(
    s: np.ndarray,
    fps: float,
    nguong_nghi: float,
    nguong_lam: float,
    nghi_cao: bool,
    min_rep_s: float = _MIN_REP_S,
    max_rep_s: float = _MAX_REP_S,
) -> list[tuple[int, int]]:
    """Máy trạng thái NGHỈ → LÀM → NGHỈ trên tín hiệu đã lọc.

    Trạng thái: ``None`` (không rõ — đầu chuỗi hoặc sau khe NaN), ``"nghi"``,
    ``"lam"``. Một vùng được xác nhận khi có ≥ k khung liên tiếp trong vùng
    (k = max(1, round(0.08·fps))). Rep chốt NGAY khi xác nhận quay lại nghỉ
    (không chờ sự kiện sau → khe/nghỉ phía sau không xoá rep đã xong).
    """
    T = s.size
    k = max(1, int(round(_GIU_PHA_S * fps)))
    if nghi_cao:
        vung_nghi = s >= nguong_nghi
        vung_lam = s <= nguong_lam
    else:
        vung_nghi = s <= nguong_nghi
        vung_lam = s >= nguong_lam
    hop_le = np.isfinite(s)
    vung_nghi &= hop_le
    vung_lam &= hop_le

    reps: list[tuple[int, int]] = []
    trang_thai: str | None = None
    nghi_cuoi = -1       # khung nghỉ cuối cùng trước khi rời nghỉ
    bat_dau = -1         # khung rời nghỉ của rep đang làm
    dem_nghi = 0         # số khung nghỉ liên tiếp hiện tại
    dem_lam = 0          # số khung làm việc liên tiếp hiện tại
    for t in range(T):
        if not hop_le[t]:
            trang_thai = None
            dem_nghi = dem_lam = 0
            continue
        dem_nghi = dem_nghi + 1 if vung_nghi[t] else 0
        dem_lam = dem_lam + 1 if vung_lam[t] else 0
        if trang_thai is None:
            if dem_nghi >= k:
                trang_thai = "nghi"
                nghi_cuoi = t
        elif trang_thai == "nghi":
            if vung_nghi[t]:
                nghi_cuoi = t
            elif dem_lam >= k:
                trang_thai = "lam"
                bat_dau = nghi_cuoi + 1
        else:  # "lam"
            if dem_nghi >= k:
                ve_nghi = t - k + 1  # khung đầu tiên của lượt nghỉ đã xác nhận
                dai_s = (ve_nghi - bat_dau) / fps
                if min_rep_s <= dai_s <= max_rep_s:
                    reps.append((int(bat_dau), int(ve_nghi)))
                trang_thai = "nghi"
                nghi_cuoi = t
    return reps


def count_reps(
    signal: np.ndarray,
    fps: float,
    kind: str,
    min_amplitude: float | None = None,
    min_rep_s: float = _MIN_REP_S,
    max_rep_s: float = _MAX_REP_S,
    nguong: tuple[float, float] | None = None,
) -> list[tuple[int, int]]:
    """Đếm rep từ tín hiệu đã trích (độ góc hoặc tỉ lệ) → list (start, end) khung.

    - ``kind`` ∈ {"squat", "pushup", "lunge", "jumpingjack"} chọn ngưỡng tuyệt đối
      ``NGUONG[kind]`` = (vùng nghỉ, vùng làm việc) và hướng nghỉ; ``nguong``
      ghi đè cặp ngưỡng (vd hiệu chỉnh theo người/góc quay).
    - ``min_amplitude`` (tuỳ chọn): biên độ (max − min trên khung hữu hạn) nhỏ
      hơn → ``[]``. Mặc định không chặn — ngưỡng tuyệt đối đã loại nhiễu.
    - Tiền xử lý: nội suy khe NaN ≤ round(0.2·fps) khung, trung vị 3 khung.
    - ``start`` = khung rời nghỉ, ``end`` = khung quay lại nghỉ (start < end).
    """
    if kind not in CAC_KIND:
        raise ValueError(f"kind phải thuộc {list(CAC_KIND)}, nhận {kind!r}")
    s = np.asarray(signal, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"signal phải là mảng 1 chiều, nhận được hình {s.shape}")
    fps = _kiem_tra_fps(fps)
    hop_le = np.isfinite(s)
    if int(hop_le.sum()) < 3:
        return []
    if min_amplitude is not None and float(s[hop_le].max() - s[hop_le].min()) < min_amplitude:
        return []
    nghi, lam = NGUONG[kind] if nguong is None else (float(nguong[0]), float(nguong[1]))
    nghi_cao = _NGHI_CAO[kind]
    if (nghi_cao and not nghi > lam) or (not nghi_cao and not nghi < lam):
        raise ValueError(f"ngưỡng {kind} phải tách hai vùng (nghỉ {nghi}, làm {lam})")
    s = _noi_suy_khe_ngan(s, max(1, int(round(_KHE_NOI_S * fps))))
    s = _loc_trung_vi_3(s)
    return _dem_chu_ky(s, fps, nghi, lam, nghi_cao, float(min_rep_s), float(max_rep_s))


def _trung_binh_bo_nan(m: np.ndarray) -> np.ndarray:
    """Trung bình theo trục 0 bỏ qua NaN; cột toàn NaN → NaN (không warning)."""
    hop_le = np.isfinite(m)
    dem = hop_le.sum(axis=0)
    tong = np.where(hop_le, m, 0.0).sum(axis=0)
    return np.where(dem > 0, tong / np.maximum(dem, 1), np.nan)


def _tin_hieu_squat(kps: np.ndarray) -> np.ndarray:
    """Trung bình góc gối hai bên (độ) — NaN khi cả hai bên thiếu tin cậy."""
    goc = joint_angles(kps)
    return _trung_binh_bo_nan(np.stack([goc["l_knee"], goc["r_knee"]], axis=0))


def _tin_hieu_pushup(kps: np.ndarray) -> np.ndarray:
    """Trung bình góc khuỷu hai bên (độ) — NaN khi cả hai bên thiếu tin cậy."""
    goc = joint_angles(kps)
    return _trung_binh_bo_nan(np.stack([goc["l_elbow"], goc["r_elbow"]], axis=0))


def _tin_hieu_jumpingjack(kps: np.ndarray) -> np.ndarray:
    """Độ dang chân = khoảng cách hai cổ chân / chiều rộng vai (mỗi khung).

    NaN khi một trong 4 khớp (2 cổ chân, 2 vai) thiếu tin cậy hoặc rộng vai
    bằng 0 (khung xương suy biến).
    """
    hop_le = (
        (kps[:, 15, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 16, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 5, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 6, 2] >= _CONF_TOI_THIEU)
    )
    d_chan = np.linalg.norm(kps[:, 15, :2] - kps[:, 16, :2], axis=1)
    rong_vai = np.linalg.norm(kps[:, 5, :2] - kps[:, 6, :2], axis=1)
    hop_le &= rong_vai > 0
    mau = np.where(rong_vai > 0, rong_vai, 1.0)
    return np.where(hop_le, d_chan / mau, np.nan)


_TIN_HIEU = {
    "squat": _tin_hieu_squat,
    "pushup": _tin_hieu_pushup,
    # lunge: hai gối cùng gập (gối trước + gối sau) → dùng chung tín hiệu squat, chỉ khác ngưỡng.
    "lunge": _tin_hieu_squat,
    "jumpingjack": _tin_hieu_jumpingjack,
}


def count_from_keypoints(kps: np.ndarray, fps: float, kind: str) -> list[tuple[int, int]]:
    """Tiện dụng: ``kps`` → ``fill_gaps`` → tín hiệu theo ``kind`` → ``count_reps``.

    Khe conf thấp không được ``fill_gaps`` vá → tín hiệu NaN → máy đếm về
    trạng thái không rõ (rep đã xong vẫn giữ).
    """
    kps = _kiem_tra_kps(kps)
    fps = _kiem_tra_fps(fps)
    if kind not in CAC_KIND:
        raise ValueError(f"kind phải thuộc {list(CAC_KIND)}, nhận {kind!r}")
    tin = _TIN_HIEU[kind](fill_gaps(kps))
    return count_reps(tin, fps, kind)


# Trạng thái khung plank
_KHONG_RO, _KHONG_PLANK, _PLANK = 0, 1, 2


def _trang_thai_plank(
    kps: np.ndarray,
    fps: float,
    toc_do_max: float,
    lech_ngang_max: float = 25.0,
    goc_hong_min: float = 150.0,
    cua_so_toc_do_s: float = 0.0,
) -> np.ndarray:
    """Trạng thái từng khung: _PLANK / _KHONG_PLANK / _KHONG_RO (xem docstring module).

    - Thân: mỗi cặp vai–hông cùng bên có cả hai khớp conf ≥ 0.3 cho một độ
      nghiêng (0° = đứng, 90° = nằm ngang); lấy trung bình các cặp đo được.
    - Góc hông: vai–hông–gối mỗi bên (``joint_angles`` tự trả NaN khi conf
      thấp); trung bình các bên đo được.
    - Vận tốc mỗi cặp: max(dịch vai, dịch hông) giữa khung này và lần quan sát
      gần nhất của CÙNG cặp cách ít nhất ``k = max(1, round(cua_so_toc_do_s·fps))``
      khung, chia khoảng thời gian thật và chiều dài thân cặp. ``k = 1`` (mặc
      định) là so với lần quan sát liền trước; cửa sổ dài hơn làm rung khớp
      giữa các khung (S6: N1 rung 0,2–0,5 thân/giây khi đứng yên) triệt tiêu
      bớt, còn chuyển động thật vẫn giữ.
    """
    T = kps.shape[0]
    goc = joint_angles(kps, min_conf=_CONF_TOI_THIEU)
    goc_hong = _trung_binh_bo_nan(np.stack([goc["l_hip"], goc["r_hip"]], axis=0))

    k_cach = max(1, int(round(cua_so_toc_do_s * fps)))
    nghieng = np.full((2, T), np.nan)
    toc_do = np.zeros((2, T))
    for c, (v, h, _g) in enumerate(_CAP_THAN):
        co = (kps[:, v, 2] >= _CONF_TOI_THIEU) & (kps[:, h, 2] >= _CONF_TOI_THIEU)
        vec = kps[:, v, :2] - kps[:, h, :2]
        dai = np.linalg.norm(vec, axis=1)
        co &= dai > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            cos_dung = np.abs(vec[:, 1]) / dai
        nghieng[c] = np.where(co, np.degrees(np.arccos(np.clip(cos_dung, 0.0, 1.0))), np.nan)
        cac_co = np.flatnonzero(co)
        for i, t in enumerate(cac_co):
            # lần quan sát gần nhất của cùng cặp ở chỉ số ≤ t − k_cach; nếu chưa có
            # (đầu clip / sau khe) thì so với lần quan sát SỚM NHẤT còn trước t —
            # không để cả cửa sổ đầu có tốc độ 0 (thân trôi vẫn bị bắt).
            j = int(np.searchsorted(cac_co, t - k_cach, side="right")) - 1
            if j < 0:
                if i == 0:
                    continue
                j = 0
            truoc = int(cac_co[j])
            dt = (t - truoc) / fps
            dich = max(np.linalg.norm(kps[t, v, :2] - kps[truoc, v, :2]),
                       np.linalg.norm(kps[t, h, :2] - kps[truoc, h, :2]))
            toc_do[c, t] = dich / dt / dai[t]

    co_than = np.isfinite(nghieng).any(axis=0)
    nghieng_tb = _trung_binh_bo_nan(nghieng)
    toc_max = np.where(np.isfinite(nghieng), toc_do, 0.0).max(axis=0)

    trang_thai = np.full(T, _KHONG_RO, dtype=np.int8)
    sai = co_than & ((np.abs(nghieng_tb - 90.0) > lech_ngang_max) | (toc_max > toc_do_max))
    sai |= co_than & np.isfinite(goc_hong) & (goc_hong <= goc_hong_min)
    dung = co_than & ~sai & np.isfinite(goc_hong)
    trang_thai[sai] = _KHONG_PLANK
    trang_thai[dung] = _PLANK
    return trang_thai


def plank_hold(
    kps: np.ndarray,
    fps: float,
    min_hold_s: float = 1.0,
    gap_s: float = 0.5,
    toc_do_max: float = 0.20,
    lech_ngang_max: float = 40.0,
    goc_hong_min: float = 150.0,
    cua_so_toc_do_s: float = 1.0,
) -> list[tuple[int, int, float]]:
    """Các đoạn giữ plank → list ``(start, end, giây)`` (gồm cả hai đầu khung).

    Khung PLANK: thân 90° ± ``lech_ngang_max``, góc hông > ``goc_hong_min``,
    tốc độ ≤ ``toc_do_max`` chiều dài thân/giây (đo qua cửa sổ
    ``cua_so_toc_do_s``, xem ``_trang_thai_plank``). Khe ≤ ``gap_s`` gồm TOÀN
    khung KHÔNG RÕ (không đo được thân hoặc góc hông) nằm giữa hai đoạn PLANK
    được vá; một khung KHÔNG PLANK đo được trong khe là chặn vá. Đoạn
    ≥ ``min_hold_s`` mới nhận; ``giây = (end − start + 1) / fps``.

    Mặc định = bộ ngưỡng chọn cho khớp N1 ở S6 (``scripts/seq/danh_gia_plank.py``,
    ``reports/results/S6_plank_luat.json``): 40°, 150°, 0,20 thân/giây qua cửa sổ
    1 s — được chọn ở 9/13 lượt kiểm tra chéo để riêng từng người. Ngưỡng A05 cũ
    (25°, 150°, 0,10, khung liền khung) đặt trên dữ liệu giả, trên 12 video plank
    thật không bắt được giây nào. Với khớp MediaPipe, S6 chọn 35°, 130°, 0,30, 1 s.
    """
    kps = _kiem_tra_kps(kps)
    fps = _kiem_tra_fps(fps)
    trang_thai = _trang_thai_plank(
        kps, fps, float(toc_do_max), float(lech_ngang_max), float(goc_hong_min), float(cua_so_toc_do_s),
    )
    T = trang_thai.size
    mask = trang_thai == _PLANK
    k_va = int(round(gap_s * fps))
    if k_va > 0:
        for a, b in _doan_run(mask, False):
            if a < 1 or b > T - 2 or (b - a + 1) > k_va:
                continue
            if bool((trang_thai[a : b + 1] == _KHONG_RO).all()):
                mask[a : b + 1] = True
    ket_qua: list[tuple[int, int, float]] = []
    for a, b in _doan_run(mask, True):
        dai_s = (b - a + 1) / fps
        if dai_s >= min_hold_s:
            ket_qua.append((a, b, dai_s))
    return ket_qua
