"""Test APP1_T01: bộ nhận dạng bài tập trực tuyến (``fitcoach.app.bo_nhan_dang``).

Dữ liệu giả (khung xương COCO-17 tự sinh, xoay + tịnh tiến + co giãn nhẹ mỗi
khung, độ tin cậy 0.9, không cần file mô hình thật): tự fit một RF nhỏ trên cửa
sổ ngoại tuyến rồi lưu joblib vào ``tmp_path`` cho lớp ``BoNhanDangTrucTuyen``.
"""

from __future__ import annotations

import joblib
import math

import numpy as np
import pytest

from fitcoach.app.bo_nhan_dang import (
    BoNhanDangTrucTuyen,
    chieu_dai_than,
    dac_trung_cua_so,
    ten_dac_trung,
)
from fitcoach.app.giao_tiep import NHAN_CHUA_RO
from fitcoach.seq.baselines import RFBaseline, window_stats
from fitcoach.seq.features import build_features, sliding_windows
from fitcoach.seq.lam_muot import trung_binh_truot

FPS = 25.0
WIN_S, HOP_S = 2.0, 0.5
W, HOP = 50, 12  # = int(round(2.0*25)), int(round(0.5*25)) — cùng sliding_windows

# Khung xương COCO-17 gốc (pixel): chiều dài thân = giữa-vai (0,60) → giữa-hông (0,100) = 40 px
_KHOP_GOC = np.array(
    [
        [0.0, 50.0],   # mũi
        [-3.0, 48.0], [3.0, 48.0],      # mắt
        [-6.0, 50.0], [6.0, 50.0],      # tai
        [-15.0, 60.0], [15.0, 60.0],    # vai
        [-20.0, 80.0], [20.0, 80.0],    # khuỷu
        [-22.0, 100.0], [22.0, 100.0],  # cổ tay
        [-10.0, 100.0], [10.0, 100.0],  # hông
        [-10.0, 140.0], [10.0, 140.0],  # gối
        [-10.0, 178.0], [10.0, 178.0],  # cổ chân
    ]
)


def _clip_gia(so_khung: int, ty_le: float = 1.0, bien_dang: float = 0.0, seed: int = 0) -> np.ndarray:
    """Kps (T, 17, 3) giả: khung xương gốc xoay + tịnh tiến nhẹ mỗi khung.

    ``bien_dang`` > 0 làm chiều dài thân ĐỔI theo khung (co giãn hình sin) —
    phục vụ kiểm tính tương đương NHÂN QUẢ (thước trực tuyến theo bộ đệm khác
    trung vị cả clip). Mọi khung đều có người, độ tin cậy 0.9.
    """
    rng = np.random.default_rng(seed)
    T = so_khung
    ra = np.zeros((T, 17, 3))
    for t in range(T):
        z = ty_le * (1.0 + bien_dang * math.sin(2 * math.pi * t / max(T - 1, 1)))
        theta = 0.1 * math.sin(2 * math.pi * t / max(T - 1, 1) + seed)
        R = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
        )
        ra[t, :, :2] = z * (_KHOP_GOC @ R.T) + rng.uniform(-5.0, 5.0, size=2)
        ra[t, :, 2] = 0.9
    return ra


@pytest.fixture(scope="module")
def bo_gia(tmp_path_factory):
    """RF nhỏ fit trên cửa sổ ngoại tuyến của 2 clip giả → file joblib tạm.

    Chất lượng model không quan trọng — test so trực tuyến với NGOẠI TUYẾN tính
    trên cùng dữ liệu, chỉ cần proba xác định được (cột theo ``classes_``).
    """
    T = 100
    cac_X, cac_y = [], []
    for kps, nhan in (
        (_clip_gia(T, ty_le=1.0, seed=0), "squat"),
        (_clip_gia(T, ty_le=1.5, seed=1), "pushup"),
    ):
        feat, _ = build_features(kps, FPS, "coords+angles")
        cua_so, _ = sliding_windows(feat, FPS, WIN_S, HOP_S)
        cac_X.append(cua_so)
        cac_y += [nhan] * len(cua_so)
    rf = RFBaseline(random_state=0, n_estimators=10)
    rf.fit(np.concatenate(cac_X), np.asarray(cac_y))
    duong = tmp_path_factory.mktemp("mo_hinh") / "rf_gia.joblib"
    joblib.dump(
        {
            "mo_hinh": rf,
            "lop": [str(c) for c in rf.classes_],
            "kind": "coords+angles",
            "win_s": WIN_S,
            "hop_s": HOP_S,
            "fps_muc_tieu": FPS,
            "ten_dac_trung": ten_dac_trung(),
        },
        duong,
    )
    return str(duong), [str(c) for c in rf.classes_]


def _mong_stats(raw: np.ndarray) -> np.ndarray:
    """Thống kê ngoại tuyến của một cửa sổ: NaN góc → 0 TRƯỚC window_stats (giống train)."""
    return window_stats(np.where(np.isnan(raw), 0.0, raw)[None])[0]


def test_dac_trung_cua_so_khop_build_features():
    """dac_trung_cua_so dùng đúng công thức/cột của build_features (scale cho trước)."""
    kps = _clip_gia(50, seed=7)  # chiều dài thân không đổi → scale = trung vị clip
    scale = float(np.median(chieu_dai_than(kps)))
    dt = dac_trung_cua_so(kps, scale)
    feat, ten = build_features(kps, FPS, "coords+angles")
    assert ten == ten_dac_trung()
    assert dt.shape == (4 * len(ten),)
    assert np.allclose(dt, _mong_stats(feat), atol=1e-6)
    with pytest.raises(ValueError):
        dac_trung_cua_so(kps, 0.0)
    with pytest.raises(ValueError):
        dac_trung_cua_so(np.zeros((4, 18, 3)), scale)


def test_tuong_duong_toan_clip_trunk_khong_doi(bo_gia):
    """Tương đương 25 fps: trực tuyến trùng NGOẠI TUYẾN cả clip (build_features +
    sliding_windows + window_stats) khi chiều dài thân không đổi (trung vị bộ đệm
    = trung vị clip ở mọi cửa sổ)."""
    duong, lop = bo_gia
    T = 100
    kps = _clip_gia(T, ty_le=1.0, bien_dang=0.0, seed=3)
    feat, _ = build_features(kps, FPS, "coords+angles")
    cua_so, bat_dau = sliding_windows(feat, FPS, WIN_S, HOP_S)
    bo = BoNhanDangTrucTuyen(duong, k_lam_muot=5, cua_so_chuan_hoa_s=1e9)
    phat, proba_stream = 0, []
    for i in range(T):
        ra = bo.them_khung(kps[i], i / FPS)
        if ra is None:
            continue
        assert bat_dau[phat] == HOP * phat  # cùng lưới cửa sổ (mỗi 12 khung)
        mong = _mong_stats(cua_so[phat])
        assert np.allclose(bo._dac_trung_cuoi, mong, atol=1e-6)
        proba_stream.append(bo._mo_hinh.predict_proba(mong[None])[0])
        day = np.stack(proba_stream)
        vi = int(trung_binh_truot(day, 5)[-1])
        trung_binh = day.mean(axis=0)
        assert ra["bai_tap"] == lop[vi]
        assert set(ra["xac_suat"]) == set(lop)
        for k, lop_i in enumerate(lop):
            assert abs(ra["xac_suat"][lop_i] - trung_binh[k]) <= 1e-6
        assert abs(sum(ra["xac_suat"].values()) - 1.0) < 1e-9
        phat += 1
    assert phat == len(cua_so) == 1 + (T - W) // HOP


def test_tuong_duong_ngoai_tuyen_nhan_qua(bo_gia):
    """Chiều dài thân ĐỔI theo khung → thước trực tuyến (bộ đệm) khác trung vị cả
    clip; mỗi cửa sổ vẫn phải trùng đường ngoại tuyến tính trên ĐÚNG các khung đã
    nhận lúc cửa sổ phát (build_features + sliding_windows trên tiền tố)."""
    duong, lop = bo_gia
    T = 100
    kps = _clip_gia(T, ty_le=1.2, bien_dang=0.15, seed=2)
    assert float(np.median(chieu_dai_than(kps[:W]))) != float(np.median(chieu_dai_than(kps)))
    bo = BoNhanDangTrucTuyen(duong, k_lam_muot=5, cua_so_chuan_hoa_s=1e9)
    phat, proba_stream = 0, []
    for i in range(T):
        ra = bo.them_khung(kps[i], i / FPS)
        if ra is None:
            continue
        s = HOP * phat
        feat, _ = build_features(kps[: s + W], FPS, "coords+angles")
        cua_so, _ = sliding_windows(feat, FPS, WIN_S, HOP_S)
        mong = _mong_stats(cua_so[-1])
        assert np.allclose(bo._dac_trung_cuoi, mong, atol=1e-6)
        proba_stream.append(bo._mo_hinh.predict_proba(mong[None])[0])
        day = np.stack(proba_stream)
        vi = int(trung_binh_truot(day, 5)[-1])
        trung_binh = day.mean(axis=0)
        assert ra["bai_tap"] == lop[vi]
        for k, lop_i in enumerate(lop):
            assert abs(ra["xac_suat"][lop_i] - trung_binh[k]) <= 1e-6
        phat += 1
    assert phat == 1 + (T - W) // HOP


@pytest.mark.parametrize("fps_nguon,so_khung", [(30.0, 90), (50.0, 150)])
def test_fps_khac_dung_so_cua_so(bo_gia, fps_nguon, so_khung):
    """Nguồn 30/50 fps vẫn ra đúng số cửa sổ THEO THỜI GIAN (cùng thời lượng → cùng số)."""
    duong, _lop = bo_gia
    kps = _clip_gia(so_khung, seed=4)
    bo = BoNhanDangTrucTuyen(duong, cua_so_chuan_hoa_s=1e9)
    dem = sum(
        1 for i in range(so_khung) if bo.them_khung(kps[i], i / fps_nguon) is not None
    )
    o_luoi = int(math.floor((so_khung - 1) / fps_nguon * FPS + 1e-6)) + 1
    mong = 1 + (o_luoi - W) // HOP if o_luoi >= W else 0
    assert mong == 3  # ~3 s dữ liệu → 75 ô lưới 25 fps → 3 cửa sổ dù 30 hay 50 fps
    assert dem == mong


def test_cua_so_toan_none(bo_gia):
    """Cửa sổ toàn khung không người → NHAN_CHUA_RO, xac_suat rỗng."""
    duong, _lop = bo_gia
    bo = BoNhanDangTrucTuyen(duong, cua_so_chuan_hoa_s=1e9)
    ket_qua = []
    for i in range(60):
        ra = bo.them_khung(None, i / FPS)
        if ra is not None:
            ket_qua.append(ra)
    assert len(ket_qua) == 1  # 60 ô lưới → chỉ cửa sổ đầu (ô 0..49) phát
    assert ket_qua[0]["bai_tap"] == NHAN_CHUA_RO
    assert ket_qua[0]["xac_suat"] == {}


def test_khung_none_mot_phan_van_chay_model(bo_gia):
    """40% khung không người → tỉ lệ có người 0,6 ≥ 0,5 → vẫn chạy model như lúc train
    (khớp 0 + góc NaN → 0, giống cache keypoint)."""
    duong, _lop = bo_gia
    T = 62
    kps = _clip_gia(T, seed=5)
    bo = BoNhanDangTrucTuyen(duong, cua_so_chuan_hoa_s=1e9)
    ket_qua = []
    for i in range(T):
        khop = None if 20 <= i < 40 else kps[i]
        ra = bo.them_khung(khop, i / FPS)
        if ra is not None:
            ket_qua.append((ra, bo._dac_trung_cuoi))
    assert len(ket_qua) == 2
    for ra, dt in ket_qua:
        assert ra["bai_tap"] != NHAN_CHUA_RO
        assert dt is not None and dt.shape == (4 * len(ten_dac_trung()),)


def test_dat_lai_xoa_trang_thai(bo_gia):
    """dat_lai() xoá hết trạng thái: chạy lại cùng clip cho kết quả y hệt."""
    duong, lop = bo_gia
    T = 100
    kps = _clip_gia(T, seed=6)
    bo = BoNhanDangTrucTuyen(duong, cua_so_chuan_hoa_s=1e9)

    def chay():
        stats, xac = [], []
        for i in range(T):
            ra = bo.them_khung(kps[i], i / FPS)
            if ra is not None:
                stats.append(bo._dac_trung_cuoi.copy())
                xac.append(ra)
        return stats, xac

    lan_1 = chay()
    assert len(lan_1[0]) == 5
    bo.dat_lai()
    assert bo.them_khung(kps[0], 0.0) is None  # 1 khung → chưa đủ cửa sổ
    lan_2 = chay()
    for (s1, x1), (s2, x2) in zip(zip(*lan_1), zip(*lan_2)):
        assert np.array_equal(s1, s2)
        assert x1["bai_tap"] == x2["bai_tap"]
        assert x1["xac_suat"] == x2["xac_suat"]


def test_dau_vao_loi(bo_gia):
    """Kích thước khớp sai, t giảm, thiếu file mô hình → lỗi rõ ràng."""
    duong, _lop = bo_gia
    bo = BoNhanDangTrucTuyen(duong)
    ok = np.zeros((17, 3))
    ok[:, 2] = 0.9
    with pytest.raises(ValueError):
        bo.them_khung(np.zeros((17, 2)), 0.0)
    with pytest.raises(ValueError):
        bo.them_khung(np.zeros((18, 3)), 0.0)
    bo.them_khung(ok, 1.0)
    with pytest.raises(ValueError):
        bo.them_khung(ok, 0.5)  # t phải tăng dần
    with pytest.raises(FileNotFoundError):
        BoNhanDangTrucTuyen("khong_co_file_joblib.joblib")
