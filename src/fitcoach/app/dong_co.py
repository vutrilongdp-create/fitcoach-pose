"""Lõi app FitCoach: tầng 1+2 (detector + pose N1) → tầng 3 (nhận dạng bài trực tuyến) → đếm rep.

``DongCoApp`` thoả giao thức ``DongCo`` trong ``giao_tiep``: mỗi khung gọi
``xu_ly(frame_bgr, t)`` và nhận một ``KetQuaKhung``.

Khối đếm (APP1_T02):
- Nhãn tầng 3 chỉ đổi mỗi bước 0,5 s và đã làm mượt nên trễ khoảng 1–2 s so với
  thực tế. Vì vậy lõi luôn giữ một bộ đệm khớp của mọi khung gần đây (tối đa
  ``GIOI_HAN_DEM_S`` giây); khi nhãn đổi sang một bài, "đoạn bài" bắt đầu từ
  ``LUI_DOAN_S`` = 3 s TRƯỚC thời điểm đổi nhãn để không mất rep đầu — nhưng
  không lùi qua thời điểm kết thúc của rep cuối đã phát (APP_T07: nhãn nháy
  ``khong_tap`` hoặc đổi squat → lunge từng làm rep cuối bị đếm lại).
- Mỗi khung trong đoạn: chạy lại ``count_from_keypoints`` trên toàn đoạn (fps
  nguồn ước từ dấu thời gian); rep có ``t_ket_thuc`` sau rep cuối đã phát → phát
  ``SuKienRep``. Nhớ theo THỜI ĐIỂM, không theo số lượng: khi bộ đệm cắt khung
  cũ, số rep đếm lại trong đoạn tụt xuống, đếm theo số lượng từng nuốt rep mới
  (70 rep liên tục chỉ ra 60 — APP_T07). Rep đã phát không bao giờ bị rút lại.
- Nhãn đổi sang bài khác / ``khong_tap`` / ``chua_ro`` → đóng đoạn; ``so_rep``
  cộng dồn qua các đoạn.

Chế độ khoá bài (APP1_T04, lai "tự nhận dạng + người dùng khoá"):
- ``DongCoApp.khoa_bai(bai_tap)`` khoá một trong 4 bài; ``None`` = mở khoá, tự
  nhận dạng như trước. Khi khoá: ``KetQuaKhung.bai_tap = bai_khoa`` và bộ đếm
  nhận ``bai_khoa`` (kể cả khi tầng 3 đang ``chua_ro``/``khong_tap`` — người dùng
  đã khẳng định bài); tầng 3 VẪN chạy, nhãn của nó giữ ở ``bai_mo_hinh`` để giao
  diện cảnh báo lệch; ``xac_suat`` giữ nguyên.
- Đổi khoá giữa chừng (A → B, khoá/mở) coi như ĐỔI NHÃN: bộ đếm đóng đoạn cũ,
  mở đoạn mới — rep đã chốt giữ nguyên, ``so_rep`` không mất. Ở ranh giới không
  chốt rep ma vì máy trạng thái phải thấy NGHỈ → LÀM → NGHỈ trong ĐOẠN MỚI.
- Khi khoá, đầu đoạn KHÔNG lùi ``LUI_DOAN_S`` (lùi 0): bài đã biết chắc ngay tại
  thời điểm khoá nên không có độ trễ tầng 3 cần bù; lùi lại đòi khung TRƯỚC lúc
  khoá — có thể chứa động tác bài khác → rep ma ở ranh giới.
- ``dat_lai()`` KHÔNG mở khoá (khoá là lựa chọn của người dùng, giữ qua phiên).
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from fitcoach import LOP_BAI_TAP
from fitcoach.app.cham_form import cham_rep_day_du
from fitcoach.app.giao_tiep import NHAN_CHUA_RO, KetQuaKhung, SuKienRep
from fitcoach.seq.reps import count_from_keypoints

__all__ = [
    "DongCoApp", "BoDemTrucTuyen", "MO_HINH_TANG3_MAC_DINH",
    "LUI_DOAN_S", "GIOI_HAN_DEM_S", "CUA_SO_QUET_S",
]

MO_HINH_TANG3_MAC_DINH = "E:/fitcoach_data/models/app/rf_tang3_v1.joblib"  # tạo bởi scripts/app/train_bo_nhan_dang.py (APP1_T01)
LUI_DOAN_S = 3.0        # lùi đầu đoạn bài về trước thời điểm đổi nhãn (bù độ trễ nhãn)
GIOI_HAN_DEM_S = 120.0  # bộ đệm khớp tối đa (giây) — chặn tràn bộ nhớ
# APP_T09 (ý tưởng từ THU_GOC_7): mỗi khung chỉ chạy lại máy trạng thái trên tối đa 15 s gần
# nhất (> độ dài rep tối đa 8 s của reps.py) và từ 0,6 s trước rep cuối đã phát, thay vì cả
# đoạn tới 120 s — chi phí đếm mỗi khung không còn tăng theo độ dài phiên.
CUA_SO_QUET_S = 15.0
_LUI_TRUOC_REP_CUOI_S = 0.6  # chừa vài khung trước điểm kết thúc rep cuối cho lọc trung vị / fill_gaps
_BAI_DEM = tuple(b for b in LOP_BAI_TAP if b != "plank")  # app v1: 4 bài có đếm rep


class BoDemTrucTuyen:
    """Đếm rep theo luồng từ khớp từng khung + nhãn bài hiện tại."""

    def __init__(self, lui_doan_s: float = LUI_DOAN_S, gioi_han_s: float = GIOI_HAN_DEM_S,
                 cua_so_quet_s: float = CUA_SO_QUET_S):
        self.lui_doan_s = lui_doan_s
        self.gioi_han_s = gioi_han_s
        self.cua_so_quet_s = cua_so_quet_s
        self.dat_lai()

    def dat_lai(self) -> None:
        self._dem: deque[tuple[float, np.ndarray]] = deque()  # (t, kps 17×3)
        self.so_rep: dict[str, int] = {b: 0 for b in _BAI_DEM}
        self._bai_doan: str | None = None   # bài của đoạn đang mở
        self._t_dau_doan = 0.0
        # Thời điểm kết thúc của rep cuối đã phát (mọi bài). Dùng làm mốc chống
        # đếm trùng: (1) đoạn mới không lùi qua mốc này; (2) chỉ phát rep có
        # t_ket_thuc > mốc. Theo THỜI ĐIỂM chứ không theo SỐ LƯỢNG, vì khi bộ đệm
        # 120 s cắt khung cũ thì số rep đếm lại trong đoạn bị tụt (APP_T07).
        self._t_rep_cuoi = float("-inf")

    @staticmethod
    def _khop_hoac_rong(keypoints) -> np.ndarray:
        if keypoints is None:
            return np.zeros((17, 3), dtype=np.float64)  # không thấy người: conf 0 → fill_gaps xử lý
        return np.asarray(keypoints, dtype=np.float64).reshape(17, 3)

    def them(self, keypoints, t: float, bai_tap: str,
             lui_doan_s: float | None = None) -> list[SuKienRep]:
        """Thêm một khung; trả các rep MỚI chốt ở khung này.

        ``lui_doan_s`` ghi đè ``self.lui_doan_s`` cho lần mở đoạn mới này (mặc
        định None = dùng ``self.lui_doan_s``): khi bài bị khoá, lõi truyền 0 để
        đoạn bắt đầu đúng tại thời điểm khoá (xem docstring module — lùi 3 s chỉ
        để bù trễ tầng 3, và phần lùi có thể chứa bài khác → rep ma).
        """
        self._dem.append((float(t), self._khop_hoac_rong(keypoints)))
        while self._dem and t - self._dem[0][0] > self.gioi_han_s:
            self._dem.popleft()

        if bai_tap != self._bai_doan:
            # Đóng đoạn cũ (rep đã phát giữ nguyên), mở đoạn mới nếu là bài có đếm.
            self._bai_doan = bai_tap if bai_tap in self.so_rep else None
            lui = self.lui_doan_s if lui_doan_s is None else float(lui_doan_s)
            # Lùi để bù trễ nhãn, nhưng không lùi qua rep đã phát: phần đó đã đếm
            # (nhãn nháy hoặc đổi bài sẽ đếm lại rep cũ nếu lùi qua — APP_T07).
            self._t_dau_doan = max(t - lui, self._t_rep_cuoi)
        if self._bai_doan is None:
            return []

        # Rep đã phát nằm trước mốc nên không cần quét lại; rep chưa xong dài tối đa 8 s
        # nằm trọn trong cửa sổ 15 s. Lọc theo t_ket_thuc bên dưới vẫn chống phát trùng.
        moc_quet = max(
            self._t_dau_doan,
            self._t_rep_cuoi - _LUI_TRUOC_REP_CUOI_S,
            t - self.cua_so_quet_s,
        )
        doan = [(tt, k) for tt, k in self._dem if tt >= moc_quet]
        if len(doan) < 3:
            return []
        cac_t = np.array([tt for tt, _ in doan])
        khoang = cac_t[-1] - cac_t[0]
        if khoang <= 0:
            return []
        fps = (len(cac_t) - 1) / khoang
        reps = count_from_keypoints(np.stack([k for _, k in doan]), fps, self._bai_doan)

        moi: list[SuKienRep] = []
        for bat_dau, ket_thuc in reps:
            t_ket_thuc = float(cac_t[min(ket_thuc, len(cac_t) - 1)])
            if t_ket_thuc <= self._t_rep_cuoi:
                continue  # đã phát ở lần gọi trước
            self.so_rep[self._bai_doan] += 1
            self._t_rep_cuoi = t_ket_thuc
            # Chấm form (APP1_T03) trên khớp thô của đúng đoạn rep — thời gian nằm
            # trong khoá "dem" như cũ (chấm chạy trong them() của khối đếm).
            i_d, i_c = min(bat_dau, len(doan) - 1), min(ket_thuc, len(doan) - 1)
            diem, nhan_xet, chi_so, bao_phu = cham_rep_day_du(
                np.stack([k for _, k in doan[i_d : i_c + 1]]), self._bai_doan
            )
            moi.append(SuKienRep(
                bai_tap=self._bai_doan,
                so_thu_tu=self.so_rep[self._bai_doan],
                t_bat_dau=float(cac_t[min(bat_dau, len(cac_t) - 1)]),
                t_ket_thuc=t_ket_thuc,
                diem=diem,
                nhan_xet=nhan_xet,
                chi_so=chi_so,
                bao_phu=bao_phu,
            ))
        return moi


class DongCoApp:
    """Lõi thật của app (thoả ``DongCo``).

    Chế độ khoá bài (APP1_T04): ``bai_khoa`` khác None → đếm/chấm luôn theo bài
    đã khoá bất kể tầng 3; ``bai_mo_hinh`` giữ nhãn tầng 3 để cảnh báo lệch.
    """

    def __init__(self, pipeline=None, bo_nhan_dang=None, duong_mo_hinh: str | None = None,
                 device: str = "auto", bai_khoa: str | None = None):
        if pipeline is None:
            from fitcoach.pose.app import tao_pipeline_app
            pipeline, self.thong_tin = tao_pipeline_app(device)
        else:
            self.thong_tin = {}
        if bo_nhan_dang is None:
            from fitcoach.app.bo_nhan_dang import BoNhanDangTrucTuyen
            bo_nhan_dang = BoNhanDangTrucTuyen(duong_mo_hinh or MO_HINH_TANG3_MAC_DINH)
        self.pipeline = pipeline
        self.bo_nhan_dang = bo_nhan_dang
        self.bo_dem = BoDemTrucTuyen()
        self._bai = NHAN_CHUA_RO
        self._bai_mo_hinh: str | None = None  # nhãn tầng 3 gần nhất (None = chưa có cửa sổ)
        self._xac_suat: dict[str, float] = {}
        self.bai_khoa: str | None = None
        if bai_khoa is not None:
            self.khoa_bai(bai_khoa)  # kiểm tra bài hợp lệ ở một chỗ duy nhất

    def khoa_bai(self, bai_tap: str | None) -> None:
        """Khoá một trong 4 bài để đếm/chấm theo bài này bất kể tầng 3; None = mở khoá.

        Đổi khoá giữa chừng coi như đổi nhãn cho bộ đếm (đóng đoạn cũ, mở đoạn
        mới — rep đã chốt giữ nguyên, không mất ``so_rep``). ``dat_lai()`` không
        mở khoá. Bài lạ (không thuộc 4 bài) → ``ValueError``.
        """
        if bai_tap is not None and bai_tap not in _BAI_DEM:
            raise ValueError(f"bai_tap phải thuộc {_BAI_DEM} hoặc None, nhận {bai_tap!r}")
        self.bai_khoa = bai_tap

    def dat_lai(self) -> None:
        self.pipeline.reset()
        self.bo_nhan_dang.dat_lai()
        self.bo_dem.dat_lai()
        self._bai = NHAN_CHUA_RO
        self._bai_mo_hinh = None
        self._xac_suat = {}
        # KHÔNG mở khoá: khoá là lựa chọn của người dùng, giữ qua các phiên.

    def xu_ly(self, frame_bgr, t: float) -> KetQuaKhung:
        t0 = time.perf_counter()
        ra = self.pipeline.process(frame_bgr, t)
        t1 = time.perf_counter()
        nhan = self.bo_nhan_dang.them_khung(ra["keypoints"], t)
        if nhan is not None:
            self._bai = nhan["bai_tap"]           # nhãn tầng 3 đã làm mượt
            self._bai_mo_hinh = self._bai
            self._xac_suat = dict(nhan["xac_suat"])
        t2 = time.perf_counter()
        bai_hien = self.bai_khoa or self._bai
        # Khi khoá: bộ đếm nhận bai_khoa (kể cả tầng 3 đang chua_ro/khong_tap) và
        # KHÔNG lùi đầu đoạn (lý do ở docstring module); không khoá: như cũ.
        rep_moi = self.bo_dem.them(
            ra["keypoints"], t, bai_hien,
            lui_doan_s=None if self.bai_khoa is None else 0.0,
        )
        t3 = time.perf_counter()
        thoi_gian_ms = {
            "tang12": (t1 - t0) * 1e3,
            "tang3": (t2 - t1) * 1e3,
            "dem": (t3 - t2) * 1e3,
            "tong": (t3 - t0) * 1e3,
        }
        # APP_T08: pipeline thật báo riêng tầng 1 / tầng 2 (pipeline giả không có → bỏ qua).
        tach = getattr(self.pipeline, "thoi_gian_ms_cuoi", None)
        if isinstance(tach, dict):
            thoi_gian_ms.update({k: float(tach[k]) for k in ("tang1", "tang2") if k in tach})
        return KetQuaKhung(
            t=t,
            box=None if ra["box"] is None else np.asarray(ra["box"], dtype=np.float64),
            keypoints=ra["keypoints"],
            bai_tap=bai_hien,
            xac_suat=self._xac_suat,
            so_rep=dict(self.bo_dem.so_rep),
            rep_moi=rep_moi,
            thoi_gian_ms=thoi_gian_ms,
            bai_khoa=self.bai_khoa,
            bai_mo_hinh=self._bai_mo_hinh,
        )
