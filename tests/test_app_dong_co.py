"""Test lõi app ``DongCoApp`` / ``BoDemTrucTuyen`` (APP1_T02) — pipeline và bộ nhận dạng giả."""

from __future__ import annotations

import numpy as np
import pytest

from fitcoach.app.dong_co import BoDemTrucTuyen, DongCoApp
from fitcoach.app.giao_tiep import NHAN_CHUA_RO, KetQuaKhung

FPS = 25.0


def _khung_squat(goc_goi_do: float) -> np.ndarray:
    """Khung xương đứng thẳng, góc gối (hai bên) = ``goc_goi_do``; conf 0,9."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0] = 100.0
    k[0, :2] = (100, 20)
    k[5, :2], k[6, :2] = (90, 50), (110, 50)        # vai
    k[11, :2], k[12, :2] = (92, 120), (108, 120)    # hông
    k[13, :2], k[14, :2] = (92, 170), (108, 170)    # gối
    a = np.deg2rad(180.0 - goc_goi_do)              # cẳng chân lệch khỏi đường thẳng đùi
    for goi, co_chan in ((13, 15), (14, 16)):
        k[co_chan, 0] = k[goi, 0] + 50 * np.sin(a)
        k[co_chan, 1] = k[goi, 1] + 50 * np.cos(a)
    for i in (7, 8, 9, 10, 1, 2, 3, 4):
        k[i, :2] = (100, 60)
    return k


def _chuoi_squat(so_rep: int, chu_ky_s: float = 2.0, nghi_s: float = 1.0) -> list[np.ndarray]:
    """Nghỉ (đứng thẳng) → ``so_rep`` chu kỳ gối 175° → 80° → 175° → nghỉ."""
    n_nghi, n_ky = int(nghi_s * FPS), int(chu_ky_s * FPS)
    goc = [175.0] * n_nghi
    for _ in range(so_rep):
        pha = np.linspace(0, 2 * np.pi, n_ky, endpoint=False)
        goc += list(127.5 + 47.5 * np.cos(pha))
    goc += [175.0] * n_nghi
    return [_khung_squat(g) for g in goc]


class _PipelineGia:
    def __init__(self, cac_khop):
        self.cac_khop = cac_khop
        self.i = 0
        self.so_lan_reset = 0

    def process(self, frame, t):
        k = self.cac_khop[self.i] if self.i < len(self.cac_khop) else None
        self.i += 1
        if k is None:
            return {"box": None, "keypoints": None}
        return {"box": np.array([80.0, 10.0, 120.0, 230.0]), "keypoints": k}

    def reset(self):
        self.so_lan_reset += 1


class _NhanDangGia:
    """Trả nhãn theo lịch ``[(t_tu, nhãn), ...]`` mỗi 0,5 s (như bước tầng 3)."""

    def __init__(self, lich):
        self.lich = lich
        self._t_cuoi = -1.0

    def them_khung(self, kps, t):
        if t - self._t_cuoi < 0.5:
            return None
        self._t_cuoi = t
        nhan = NHAN_CHUA_RO
        for t_tu, n in self.lich:
            if t >= t_tu:
                nhan = n
        return {"bai_tap": nhan, "xac_suat": {nhan: 1.0}}

    def dat_lai(self):
        self._t_cuoi = -1.0


def _chay(dong_co, n):
    anh = np.zeros((240, 200, 3), np.uint8)
    return [dong_co.xu_ly(anh, i / FPS) for i in range(n)]


def test_dem_5_rep_squat_tong_hop_nhan_tre():
    khop = _chuoi_squat(5)
    # Nhãn "squat" đến trễ 1,5 s (độ trễ tầng 3) — lùi đoạn 3 s phải giữ rep đầu.
    dc = DongCoApp(pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia([(1.5, "squat")]))
    kq = _chay(dc, len(khop))
    su_kien = [s for k in kq for s in k.rep_moi]
    assert kq[-1].so_rep["squat"] == 5
    assert [s.so_thu_tu for s in su_kien] == [1, 2, 3, 4, 5]
    assert all(s.bai_tap == "squat" and s.t_bat_dau < s.t_ket_thuc for s in su_kien)
    assert isinstance(kq[-1], KetQuaKhung)
    assert set(kq[-1].thoi_gian_ms) == {"tang12", "tang3", "dem", "tong"}


def test_doi_nhan_giua_chung_khong_dem_trung():
    khop = _chuoi_squat(3) + _chuoi_squat(2)
    n1 = len(_chuoi_squat(3))
    t_doi = n1 / FPS
    # squat → khong_tap ngắn → squat lại: tổng phải là 5, không đếm lại rep cũ.
    lich = [(0.5, "squat"), (t_doi - 0.5, "khong_tap"), (t_doi + 0.5, "squat")]
    dc = DongCoApp(pipeline=_PipelineGia(khop), bo_nhan_dang=_NhanDangGia(lich))
    kq = _chay(dc, len(khop))
    so_su_kien = sum(len(k.rep_moi) for k in kq)
    assert kq[-1].so_rep["squat"] == so_su_kien
    assert kq[-1].so_rep["squat"] == 5


def test_khong_thay_nguoi_va_dat_lai():
    pl = _PipelineGia([None] * 30)
    dc = DongCoApp(pipeline=pl, bo_nhan_dang=_NhanDangGia([(0.0, "squat")]))
    kq = _chay(dc, 30)
    assert kq[-1].box is None and kq[-1].keypoints is None
    assert kq[-1].so_rep["squat"] == 0
    dc.dat_lai()
    assert pl.so_lan_reset == 1 and dc._bai == NHAN_CHUA_RO


def test_bo_dem_chi_dem_4_bai():
    b = BoDemTrucTuyen()
    for i, k in enumerate(_chuoi_squat(2)):
        assert b.them(k, i / FPS, "khong_tap") == []
    assert sum(b.so_rep.values()) == 0



# --- APP_T07: chống đếm trùng / mất rep ở bộ đếm trực tuyến ---------------------


def _chuoi_lien_tuc(so_rep: int) -> list[np.ndarray]:
    """Nghỉ 1 s → ``so_rep`` chu kỳ 2 s nối liền (không nghỉ giữa) → nghỉ 1 s."""
    return _chuoi_squat(so_rep, chu_ky_s=2.0, nghi_s=1.0)


def _dem_bo_dem(khop, ham_nhan, **kw):
    b = BoDemTrucTuyen(**kw)
    su_kien = []
    for i, k in enumerate(khop):
        t = i / FPS
        su_kien += b.them(k, t, ham_nhan(t))
    return b, su_kien


def test_nhan_nhay_khong_tap_giua_rep_khong_dem_trung():
    # Nhãn nháy khong_tap 0,5 s ngay giữa lúc đang tập (không phải lúc nghỉ):
    # đoạn squat mở lại lùi 3 s — trước đây đếm lại rep vừa phát (11/10).
    b, su_kien = _dem_bo_dem(
        _chuoi_lien_tuc(10), lambda t: "khong_tap" if 9.0 <= t < 9.5 else "squat"
    )
    assert b.so_rep["squat"] == 10
    assert len(su_kien) == 10
    t_kt = [s.t_ket_thuc for s in su_kien]
    assert t_kt == sorted(t_kt) and len(set(t_kt)) == 10


def test_doi_nhan_squat_sang_lunge_khong_dem_lai_rep_cu():
    # Tầng 3 đổi nhãn giữa chừng: rep squat đã phát không được tính lại làm lunge.
    b, su_kien = _dem_bo_dem(_chuoi_lien_tuc(10), lambda t: "squat" if t < 9.0 else "lunge")
    assert b.so_rep["squat"] + b.so_rep["lunge"] == 10
    assert b.so_rep["squat"] >= 1 and b.so_rep["lunge"] >= 1
    # Rep lunge đầu tiên phải bắt đầu sau khi rep squat cuối đã kết thúc.
    t_squat_cuoi = max(s.t_ket_thuc for s in su_kien if s.bai_tap == "squat")
    assert min(s.t_bat_dau for s in su_kien if s.bai_tap == "lunge") >= t_squat_cuoi


def test_tap_lien_tuc_qua_bo_dem_khong_mat_rep():
    # 70 rep liền (~142 s) > bộ đệm 120 s: trước đây đếm theo số lượng nên ra 60.
    # Dùng bộ đệm 30 s cho test nhanh — cùng cơ chế cắt khung cũ.
    b, su_kien = _dem_bo_dem(_chuoi_lien_tuc(25), lambda t: "squat", gioi_han_s=30.0)
    assert b.so_rep["squat"] == 25
    assert [s.so_thu_tu for s in su_kien] == list(range(1, 26))


def test_cua_so_quet_gioi_han_cho_cung_ket_qua(monkeypatch):
    # APP_T09: quét 15 s gần nhất phải cho đúng các rep (số thứ tự, thời điểm) như quét cả đoạn.
    import fitcoach.app.dong_co as dc_mod

    khop = _chuoi_lien_tuc(30)
    _, sk_han = _dem_bo_dem(khop, lambda t: "squat")
    # Bản đối chiếu: tắt cả hai giới hạn → quét cả đoạn như trước APP_T09.
    monkeypatch.setattr(dc_mod, "_LUI_TRUOC_REP_CUOI_S", float("inf"))
    _, sk_du = _dem_bo_dem(khop, lambda t: "squat", cua_so_quet_s=float("inf"))
    assert len(sk_han) == 30
    assert [(s.so_thu_tu, s.t_bat_dau, s.t_ket_thuc) for s in sk_han] == [
        (s.so_thu_tu, s.t_bat_dau, s.t_ket_thuc) for s in sk_du
    ]
    assert [s.diem for s in sk_han] == [s.diem for s in sk_du]


def test_cua_so_quet_khong_lam_lai_loi_nhan_nhay():
    # Cửa sổ hẹp + nhãn nháy giữa rep: vẫn 10/10, không đếm trùng.
    b, _ = _dem_bo_dem(
        _chuoi_lien_tuc(10), lambda t: "khong_tap" if 9.0 <= t < 9.5 else "squat", cua_so_quet_s=10.0
    )
    assert b.so_rep["squat"] == 10


def test_khoa_bai_lui_0_van_dung_moc_rep_cuoi():
    # Lùi 0 (chế độ khoá) + đổi bài: đầu đoạn mới = max(t, mốc) = t, vẫn đếm đủ.
    b = BoDemTrucTuyen()
    khop = _chuoi_lien_tuc(6)
    tong = 0
    for i, k in enumerate(khop):
        t = i / FPS
        tong += len(b.them(k, t, "squat" if t < 7.0 else "lunge", lui_doan_s=0.0))
    assert tong == b.so_rep["squat"] + b.so_rep["lunge"]
    assert tong <= 6


@pytest.mark.data
def test_truc_tuyen_trung_ngoai_tuyen_tren_cache_that():
    from pathlib import Path

    from fitcoach.seq.reps import count_from_keypoints

    duong = Path("E:/fitcoach_data/cache/kps_fitcoach_n1/ucf101_v_BodyWeightSquats_g01_c01.npz")
    if not duong.exists():
        pytest.skip("thiếu cache")
    z = np.load(duong)
    k = z["kps17"].copy()
    k[~z["detected"].astype(bool)] = 0
    fps = float(z["fps"])
    b = BoDemTrucTuyen()
    n = sum(len(b.them(k[i], i / fps, "squat" if i / fps >= 1.5 else NHAN_CHUA_RO)) for i in range(len(k)))
    assert n == len(count_from_keypoints(k, fps, "squat"))
