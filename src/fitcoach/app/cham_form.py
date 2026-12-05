"""Chấm form từng rep (phiếu APP1_T03) — điểm 0–100 theo thang trừ điểm.

Khác app cũ (``Xu_li_anh/form_analysis.py``): app cũ chấm trên góc 3D MediaPipe
với ngưỡng ROM cố định; app mới chỉ có 17 khớp 2D của pose N1 → ngưỡng đo lại từ
chính cache N1 mà app dùng (``scripts/app/do_nguong_form.py`` →
``reports/results/APP_nguong_form.json``), giả định "người trong UCF101 đa số tập
đúng": tiêu chí "≤ ngưỡng" lấy p80, tiêu chí "≥ ngưỡng" lấy p20, biên độ trừ điểm
= |p80 − p20| của chính số đo đó (giống tinh thần ``rep_score`` của app cũ:
mỗi 100% biên độ thiếu trừ 40 điểm, trần 40 mỗi tiêu chí).

Mỗi rep = đoạn khung ``[bat_dau, ket_thuc]`` do ``count_from_keypoints`` trả
(sau ``fill_gaps``). Khớp có độ tin cậy < ``_CONF_TOI_THIEU`` của ``reps.py`` coi
là thiếu (NaN); tiêu chí có > 50% khung NaN:
- thuộc ROM (``sau``/``duoi``/``dang``/``khep``) → không chấm được rep (điểm None);
- không thuộc ROM (``than_thang``/``tay_cao``/``chan_rong``) → bỏ qua, không phạt.

Tiêu chí ``squat.chan_rong`` (người dùng thêm 2026-12-01): hai chân rộng bằng hoặc
hơn vai. Số đo = trung vị qua các khung của (khoảng cách 2 cổ chân / khoảng cách 2 vai)
trên ảnh. Tỉ lệ này gần như không đổi khi camera xoay quanh người (cả hai đoạn đều
nằm ngang, cùng co theo góc xoay), nhưng khi quay **ngang** thì hai vai/hai chân chồng
lên nhau → không đo được: khung có bề ngang vai / chiều dài thân < ``_VAI_THAN_TOI_THIEU``
bị coi là NaN → tiêu chí bị bỏ qua, không phạt oan. Ngưỡng 1,0 là **quy ước của người
dùng**, không đo từ dữ liệu (``NGUONG_FORM[...]["nguon"] = "quy_uoc"``).
"""

from __future__ import annotations

import warnings

import numpy as np

from fitcoach.app.bo_nhan_dang import chieu_dai_than
from fitcoach.seq.features import fill_gaps
from fitcoach.seq.reps import _CONF_TOI_THIEU, _TIN_HIEU

__all__ = [
    "CAC_BAI", "TIEU_CHI", "TIEU_CHI_ROM", "NGUONG_FORM", "so_do_rep", "cham_rep", "cham_rep_day_du",
]

CAC_BAI = ("squat", "pushup", "lunge", "jumpingjack")

# Bảng tiêu chí cố định của phiếu (không tự thêm bớt): mỗi dòng =
# (mã tiêu chí, khoá trong chi_so, đạt_khi_cao, nhận xét khi không đạt).
# đạt_khi_cao=True → đạt khi số đo ≥ ngưỡng; False → đạt khi số đo ≤ ngưỡng.
# Nhận xét là câu nhắc ngắn kiểu huấn luyện viên — vừa hiện trên màn hình vừa được đọc
# thành tiếng (web app ghép tối đa 2 câu: "Lần 4. Xuống chưa đủ sâu, hai chân rộng bằng vai").
TIEU_CHI: dict[str, tuple[tuple[str, str, bool, str], ...]] = {
    "squat": (
        ("sau", "goc_goi_min", False, "Xuống chưa đủ sâu"),
        ("duoi", "goc_goi_max", True, "Đứng lên chưa thẳng hẳn"),
        ("chan_rong", "ti_le_chan_vai", True, "Hai chân rộng bằng vai"),
    ),
    # lunge dùng cùng tín hiệu góc gối trung bình hai bên như squat (reps.py _TIN_HIEU)
    "lunge": (
        ("sau", "goc_goi_min", False, "Hạ gối sau xuống sâu hơn"),
        ("duoi", "goc_goi_max", True, "Đứng lên chưa thẳng hẳn"),
    ),
    "pushup": (
        ("sau", "goc_khuyu_min", False, "Hạ ngực xuống thấp hơn"),
        ("duoi", "goc_khuyu_max", True, "Đẩy lên duỗi thẳng tay"),
        ("than_thang", "than_thang", True, "Giữ thân thẳng, không võng hông"),
    ),
    "jumpingjack": (
        ("dang", "dang_max", True, "Dang chân rộng hơn"),
        ("khep", "dang_min", False, "Khép chân lại hết"),
        ("tay_cao", "tay_cao_max", True, "Đưa tay cao qua đầu"),
    ),
}

# Tiêu chí ROM: thiếu > 50% khung → không chấm được cả rep (điểm None).
TIEU_CHI_ROM = {"sau", "duoi", "dang", "khep"}

# Hằng số chép từ reports/results/APP_nguong_form.json (đo trên train g08–g25,
# cache kps_fitcoach_n1, commit a59fee7+APP1_T03; chạy lại bằng
# `python -X utf8 scripts/app/do_nguong_form.py`) — làm tròn 0,1.
# KHÔNG đọc file json lúc chạy (app chạy thật không phụ thuộc file ngoài repo).
# Cấu trúc: bài → mã tiêu chí → {nguong, bien_do, p5, p20, p50, p80, p95, so_rep, so_clip, it_du_lieu}.
NGUONG_FORM: dict[str, dict[str, dict]] = {
    "squat": {
        "sau": {'nguong': 79.9, 'bien_do': 47.3, 'p5': 3.0, 'p20': 32.6, 'p50': 63.6, 'p80': 79.9, 'p95': 95.3, 'so_rep': 124, 'so_clip': 49, 'it_du_lieu': False},
        "duoi": {'nguong': 156.8, 'bien_do': 8.4, 'p5': 155.4, 'p20': 156.8, 'p50': 160.4, 'p80': 165.3, 'p95': 172.9, 'so_rep': 124, 'so_clip': 49, 'it_du_lieu': False},
        # Quy ước người dùng (không đo): chân ≥ vai, người dùng chọn giữ đúng 1,0 (2026-12-01).
        # bien_do 0,4 → tỉ lệ 0,6 (chân hẹp hơn vai 40 %) mới trừ tối đa 40 điểm. [SUY LUẬN]
        # Đối chiếu (đo, train g08–g25, cache N1): 48/124 rep đo được (còn lại quay gần ngang
        # hoặc thiếu khớp), p20 0,67 · p50 0,81 · p80 1,32 → khoảng 60 % rep UCF101 bị nhắc.
        # Một phần do khớp vai COCO nằm trong mép vai thật, còn cổ chân là tâm cổ chân.
        "chan_rong": {'nguong': 1.0, 'bien_do': 0.4, 'nguon': 'quy_uoc'},
    },
    "pushup": {
        "sau": {'nguong': 87.5, 'bien_do': 37.4, 'p5': 25.7, 'p20': 50.1, 'p50': 68.8, 'p80': 87.5, 'p95': 97.7, 'so_rep': 33, 'so_clip': 17, 'it_du_lieu': False},
        "duoi": {'nguong': 147.1, 'bien_do': 6.5, 'p5': 144.9, 'p20': 147.1, 'p50': 149.3, 'p80': 153.6, 'p95': 158.7, 'so_rep': 33, 'so_clip': 17, 'it_du_lieu': False},
        "than_thang": {'nguong': 155.2, 'bien_do': 16.6, 'p5': 141.0, 'p20': 155.2, 'p50': 165.2, 'p80': 171.8, 'p95': 175.3, 'so_rep': 30, 'so_clip': 16, 'it_du_lieu': False},
    },
    "lunge": {
        "sau": {'nguong': 111.7, 'bien_do': 39.8, 'p5': 53.4, 'p20': 71.9, 'p50': 97.1, 'p80': 111.7, 'p95': 116.6, 'so_rep': 56, 'so_clip': 26, 'it_du_lieu': False},
        "duoi": {'nguong': 157.5, 'bien_do': 10.7, 'p5': 155.7, 'p20': 157.5, 'p50': 160.6, 'p80': 168.2, 'p95': 173.8, 'so_rep': 56, 'so_clip': 26, 'it_du_lieu': False},
    },
    "jumpingjack": {
        "dang": {'nguong': 2.2, 'bien_do': 0.8, 'p5': 2.0, 'p20': 2.2, 'p50': 2.4, 'p80': 3.0, 'p95': 3.9, 'so_rep': 112, 'so_clip': 45, 'it_du_lieu': False},
        "khep": {'nguong': 0.8, 'bien_do': 0.2, 'p5': 0.4, 'p20': 0.6, 'p50': 0.7, 'p80': 0.8, 'p95': 0.8, 'so_rep': 112, 'so_clip': 45, 'it_du_lieu': False},
        "tay_cao": {'nguong': 0.3, 'bien_do': 0.3, 'p5': 0.2, 'p20': 0.3, 'p50': 0.4, 'p80': 0.6, 'p95': 0.6, 'so_rep': 111, 'so_clip': 45, 'it_du_lieu': False},
    },
}


def _tb_nan(m: np.ndarray, axis: int = 0) -> np.ndarray:
    """Trung bình bỏ NaN theo ``axis``; cột/hàng toàn NaN → NaN (không warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.asarray(m, dtype=np.float64), axis=axis)


def _goc_vai_hong_co_chan(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Góc vai–hông–cổ chân từng khung (độ, TB hai bên bỏ NaN) → (chuỗi, tỉ lệ NaN).

    Góc tại hông giữa hai vector hông→vai và hông→cổ chân; ~180° khi thân thẳng,
    nhỏ hơn khi hông võng/nhô. Không có trong ``ANGLE_DEFS`` (bộ đó dùng gối) nên
    tính trực tiếp bằng arccos — cùng kiểu với ``joint_angles`` (NaN khi conf
    < ``_CONF_TOI_THIEU`` hoặc vector suy biến).
    """
    T = kps.shape[0]
    goc_hai_ben = np.full((2, T), np.nan)
    for c, (v, h, a) in enumerate(((5, 11, 15), (6, 12, 16))):
        co = (
            (kps[:, v, 2] >= _CONF_TOI_THIEU)
            & (kps[:, h, 2] >= _CONF_TOI_THIEU)
            & (kps[:, a, 2] >= _CONF_TOI_THIEU)
        )
        vec_vai = kps[:, v, :2] - kps[:, h, :2]
        vec_chan = kps[:, a, :2] - kps[:, h, :2]
        dai_vai = np.linalg.norm(vec_vai, axis=1)
        dai_chan = np.linalg.norm(vec_chan, axis=1)
        co &= (dai_vai > 0) & (dai_chan > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_goc = (vec_vai * vec_chan).sum(axis=1) / np.where(
                dai_vai * dai_chan > 0, dai_vai * dai_chan, 1.0
            )
        goc_hai_ben[c] = np.where(
            co, np.degrees(np.arccos(np.clip(cos_goc, -1.0, 1.0))), np.nan
        )
    goc = _tb_nan(goc_hai_ben, axis=0)
    ty_le_nan = float(np.mean(~np.isfinite(goc))) if T else 1.0
    return goc, ty_le_nan


def _tay_cao(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Tỉ lệ (y_mũi − y_cổ_tay_TB) / chiều dài thân từng khung → (chuỗi, tỉ lệ NaN).

    y trục ảnh hướng xuống → tay CÀNG CAO so với đầu thì giá trị CÀNG LỚN.
    Chiều dài thân dùng lại ``chieu_dai_than`` của ``bo_nhan_dang`` nhưng khung
    có một khớp vai/hông thiếu tin cậy → NaN (luật conf của phiếu).
    """
    co_than = (
        (kps[:, 5, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 6, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 11, 2] >= _CONF_TOI_THIEU)
        & (kps[:, 12, 2] >= _CONF_TOI_THIEU)
    )
    dai = np.asarray(chieu_dai_than(kps), dtype=np.float64)
    dai = np.where(co_than & (dai > 0), dai, np.nan)
    y_nho = np.where(kps[:, 0, 2] >= _CONF_TOI_THIEU, kps[:, 0, 1], np.nan)
    y_tay = _tb_nan(
        np.stack([
            np.where(kps[:, 9, 2] >= _CONF_TOI_THIEU, kps[:, 9, 1], np.nan),
            np.where(kps[:, 10, 2] >= _CONF_TOI_THIEU, kps[:, 10, 1], np.nan),
        ], axis=0),
        axis=0,
    )
    with np.errstate(invalid="ignore"):
        ti_le = (y_nho - y_tay) / dai
    ty_le_nan = float(np.mean(~np.isfinite(ti_le))) if kps.shape[0] else 1.0
    return ti_le, ty_le_nan


_VAI_THAN_TOI_THIEU = 0.40  # bề ngang vai / thân < 0,40 → quay gần ngang, không đo độ rộng chân


def _ti_le_chan_vai(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Khoảng cách 2 cổ chân / khoảng cách 2 vai từng khung → (chuỗi, tỉ lệ NaN).

    NaN khi một trong 4 khớp (vai, cổ chân hai bên) thiếu tin cậy, hoặc khi góc nhìn
    gần ngang (bề ngang vai < ``_VAI_THAN_TOI_THIEU`` × chiều dài thân giữa vai → giữa hông).
    """
    co = np.ones(kps.shape[0], dtype=bool)
    for j in (5, 6, 11, 12, 15, 16):
        co &= kps[:, j, 2] >= _CONF_TOI_THIEU
    vai = np.linalg.norm(kps[:, 5, :2] - kps[:, 6, :2], axis=1)
    chan = np.linalg.norm(kps[:, 15, :2] - kps[:, 16, :2], axis=1)
    than = np.linalg.norm(
        (kps[:, 5, :2] + kps[:, 6, :2]) / 2 - (kps[:, 11, :2] + kps[:, 12, :2]) / 2, axis=1
    )
    co &= (vai > 0) & (than > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        co &= vai / np.where(than > 0, than, 1.0) >= _VAI_THAN_TOI_THIEU
        ti_le = np.where(co, chan / np.where(vai > 0, vai, 1.0), np.nan)
    ty_le_nan = float(np.mean(~np.isfinite(ti_le))) if kps.shape[0] else 1.0
    return ti_le, ty_le_nan


def _min_max(tin: np.ndarray) -> tuple[float, float]:
    """(min, max) bỏ qua NaN; toàn NaN → (NaN, NaN)."""
    hop_le = tin[np.isfinite(tin)]
    if hop_le.size == 0:
        return float("nan"), float("nan")
    return float(hop_le.min()), float(hop_le.max())


def so_do_rep(kps_doan, bai_tap: str) -> tuple[dict[str, float], dict[str, float]]:
    """Số đo form của MỘT rep → ``(so_do, ty_le_nan)``.

    - ``kps_doan``: (N, 17, 3) khớp thô của đúng đoạn rep (khung không người =
      khớp 0, như bộ đệm của ``BoDemTrucTuyen``); bên trong tự ``fill_gaps``
      (rep là đoạn sau ``fill_gaps`` — khe ở mép đoạn giữ nguyên như lúc đếm).
    - ``so_do``: giá trị số đo theo khoá của ``TIEU_CHI[bai_tap]`` (NaN khi không
      đo được); ``ty_le_nan``: tỉ lệ khung NaN của từng số đo.
    - Bài không thuộc 4 bài → ``ValueError``.
    """
    if bai_tap not in CAC_BAI:
        raise ValueError(f"bai_tap phải thuộc {list(CAC_BAI)}, nhận {bai_tap!r}")
    kps = np.asarray(kps_doan, dtype=np.float64)
    if kps.ndim != 3 or kps.shape[1:] != (17, 3) or kps.shape[0] < 1:
        raise ValueError(f"kps_doan phải hình (N, 17, 3) với N ≥ 1, nhận {kps.shape}")
    kps = fill_gaps(kps)
    so_do: dict[str, float] = {}
    ty_le: dict[str, float] = {}
    if bai_tap in ("squat", "lunge"):
        tin = _TIN_HIEU["squat"](kps)
        so_do["goc_goi_min"], so_do["goc_goi_max"] = _min_max(tin)
        ty_le_nan = float(np.mean(~np.isfinite(tin)))
        ty_le["goc_goi_min"] = ty_le["goc_goi_max"] = ty_le_nan
        if bai_tap == "squat":
            ti_le, ty = _ti_le_chan_vai(kps)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                so_do["ti_le_chan_vai"] = float(np.nanmedian(ti_le))
            ty_le["ti_le_chan_vai"] = ty
    elif bai_tap == "pushup":
        tin = _TIN_HIEU["pushup"](kps)
        so_do["goc_khuyu_min"], so_do["goc_khuyu_max"] = _min_max(tin)
        ty_le_nan = float(np.mean(~np.isfinite(tin)))
        ty_le["goc_khuyu_min"] = ty_le["goc_khuyu_max"] = ty_le_nan
        goc, ty = _goc_vai_hong_co_chan(kps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            so_do["than_thang"] = float(np.nanmedian(goc))
        ty_le["than_thang"] = ty
    else:  # jumpingjack
        tin = _TIN_HIEU["jumpingjack"](kps)
        so_do["dang_min"], so_do["dang_max"] = _min_max(tin)
        ty_le_nan = float(np.mean(~np.isfinite(tin)))
        ty_le["dang_max"] = ty_le["dang_min"] = ty_le_nan
        ti_le, ty = _tay_cao(kps)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            so_do["tay_cao_max"] = float(np.nanmax(ti_le))
        ty_le["tay_cao_max"] = ty
    return so_do, ty_le


def cham_rep(kps_doan, bai_tap: str) -> tuple[int | None, list[str], dict[str, float]]:
    """Như ``cham_rep_day_du`` nhưng không trả độ bao phủ (giữ giao kèo cũ)."""
    diem, nhan_xet, chi_so, _ = cham_rep_day_du(kps_doan, bai_tap)
    return diem, nhan_xet, chi_so


def _bao_phu(bai_tap: str, so_do: dict[str, float], ty_le: dict[str, float]) -> float:
    """Độ bao phủ 0–1: TB qua tiêu chí của (1 − tỉ lệ khung NaN); tiêu chí bị bỏ qua = 0.

    Bỏ qua = số đo NaN hoặc > 50% khung NaN (cùng luật chấm). Ví dụ squat quay ngang:
    độ rộng chân không đo được → tối đa ≈ 2/3 dù hai tiêu chí góc gối đủ khung.
    """
    phan: list[float] = []
    for _, khoa, _, _ in TIEU_CHI[bai_tap]:
        cham_duoc = bool(np.isfinite(so_do[khoa])) and ty_le[khoa] <= 0.5
        phan.append(1.0 - float(ty_le[khoa]) if cham_duoc else 0.0)
    return float(np.mean(phan))


def cham_rep_day_du(
    kps_doan, bai_tap: str,
) -> tuple[int | None, list[str], dict[str, float], float]:
    """Chấm một rep → ``(diem 0–100 | None, nhan_xet, chi_so)``.

    - Thiếu dữ liệu ROM (một tiêu chí ``sau``/``duoi``/``dang``/``khep`` có
      > 50% khung NaN) → ``(None, ["Không đủ khớp để chấm"], chi_so)``.
    - Điểm = 100 − Σ phạt; tiêu chí không đạt phạt ``min(40, 40 × thiếu /
      bien_do)`` với thiếu = khoảng cách tới ngưỡng (cùng đơn vị số đo); kẹp
      [0, 100], làm tròn int. Tiêu chí không ROM thiếu dữ liệu → bỏ qua.
    - ``chi_so``: các số đo tính được (bỏ số đo NaN — dict[str, float]).
    - ``bao_phu``: độ bao phủ dữ liệu 0–1 (xem ``_bao_phu``) — trả cả khi điểm None.
    - Bài không thuộc 4 bài hoặc chưa đo ngưỡng → ``ValueError``.
    """
    if bai_tap not in CAC_BAI:
        raise ValueError(f"bai_tap phải thuộc {list(CAC_BAI)}, nhận {bai_tap!r}")
    if bai_tap not in NGUONG_FORM:
        raise ValueError(
            f"NGUONG_FORM chưa có ngưỡng cho bài {bai_tap!r} — chạy scripts/app/do_nguong_form.py"
        )
    so_do, ty_le = so_do_rep(kps_doan, bai_tap)
    chi_so = {k: float(v) for k, v in so_do.items() if np.isfinite(v)}
    bao_phu = _bao_phu(bai_tap, so_do, ty_le)
    # ROM thiếu > 50% khung → không chấm được cả rep (trước cả tính điểm)
    for ma, khoa, _, _ in TIEU_CHI[bai_tap]:
        if ma in TIEU_CHI_ROM and ty_le[khoa] > 0.5:
            return None, ["Không đủ khớp để chấm"], chi_so, bao_phu
    phat: list[float] = []
    nhan_xet: list[str] = []
    for ma, khoa, cao, loi in TIEU_CHI[bai_tap]:
        gia_tri = so_do[khoa]
        if not np.isfinite(gia_tri) or ty_le[khoa] > 0.5:
            # tiêu chí không ROM (than_thang, tay_cao) thiếu dữ liệu → bỏ qua, không phạt
            continue
        q = NGUONG_FORM[bai_tap][ma]
        nguong, bien_do = float(q["nguong"]), float(q["bien_do"])
        thieu = (nguong - gia_tri) if cao else (gia_tri - nguong)
        if thieu <= 0:
            continue
        phat.append(min(40.0, 40.0 * thieu / bien_do) if bien_do > 0 else 40.0)
        nhan_xet.append(loi)
    diem = int(round(max(0.0, min(100.0, 100.0 - sum(phat)))))
    return diem, nhan_xet, chi_so, bao_phu
