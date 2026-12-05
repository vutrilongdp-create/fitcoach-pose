"""Bộ nhận dạng bài tập chạy THEO LUỒNG, từng khung một (phiếu APP1_T01).

Tầng 3 của app: nhận keypoint COCO-17 của MỖI khung (do tầng 1+2
``fitcoach.pose.app.tao_pipeline_app`` trả về) → khi đủ một cửa sổ 2 s thì trả
nhãn bài tập đã làm mượt. Thay cho đường ngoại tuyến ``fitcoach.seq.experiment``
(chạy trên cả clip) khi app chạy thật. Model + cấu hình nạp từ file joblib do
``scripts/app/train_bo_nhan_dang.py`` tạo (bước 1 của APP1_T01).

Quy ước để chạy thật GIỐNG HỆT lúc train (luật 5, AGENTS):

- Lấy mẫu lại về ``fps_muc_tieu`` (25) khung/giây theo thời gian: mỗi ô lưới
  k/25 lấy khung ĐÃ NHẬN gần nhất có thời điểm ≤ k/25 ("khung gần nhất"). Vì
  chạy trực tuyến không biết trước tổng số khung nên khác ``resample_indices``
  (ngoại tuyến trải đều trên cả clip) ở chỗ: ô lưới trước khung đầu nhận được
  giữ khung đầu, và nguồn < 25 fps được giữ khung (đều đặn 25 ô/giây) thay vì
  giữ nguyên khung thưa. Trùng khớp hoàn toàn với nguồn đúng 25 fps.
- Khung không có người (``keypoints=None``): ghi khớp = 0 như cache keypoint
  (``scripts/seq/extract_keypoints.py`` ghi khớp 0 + ``detected=False``) →
  toạ độ chuẩn hoá = 0, góc NaN → 0 — giống đúng đường ``nap_windows`` lúc train.
- Chuẩn hoá trực tuyến: thay trung vị chiều dài thân của CẢ clip
  (``normalize_skeleton``) bằng trung vị trên các khung đã nhận trong
  ``cua_so_chuan_hoa_s`` giây gần nhất (bộ đệm trượt, mặc định 10 s).
- Cửa sổ có người ở < 0,5 khung → nhãn ``NHAN_CHUA_RO`` (tỉ lệ tương tự
  ``ty_le_nguoi_toi_thieu`` lúc nạp clip); không gọi model và KHÔNG vào luồng
  làm mượt. Cửa sổ không chuẩn hoá được (trung vị chiều dài thân ≤ 0 — nhiều
  khung không người) → cũng ``NHAN_CHUA_RO`` (ngoại tuyến clip đó bị bỏ với lý
  do ``khong_chuan_hoa``).
- Làm mượt nhân quả ``trung_binh_truot`` k = 5 (``fitcoach.seq.lam_muot``) trên
  luồng xác suất của các cửa sổ CÓ model; ``xac_suat`` trả về là trung bình k
  xác suất gần nhất — đúng đại lượng mà ``trung_binh_truot`` lấy argmax.

File joblib là dict gồm: ``mo_hinh`` (``RFBaseline`` — ``predict_proba`` nhận
cửa sổ (N, W, F), tự chuyển ``window_stats``), ``lop`` (danh sách lớp theo đúng
thứ tự cột ``predict_proba`` = ``classes_`` lúc train), ``kind`` ("coords+angles"),
``win_s``, ``hop_s``, ``fps_muc_tieu`` và ``ten_dac_trung`` (43 tên cột của
``build_features``).
"""

from __future__ import annotations

import joblib
import math
from collections import deque
from pathlib import Path

import numpy as np

from fitcoach.app.giao_tiep import NHAN_CHUA_RO
from fitcoach.pose.keypoints import ANGLE_DEFS, COCO17, joint_angles, trunk_inclination
from fitcoach.seq.baselines import window_stats
from fitcoach.seq.features import build_features, normalize_skeleton
from fitcoach.seq.lam_muot import trung_binh_truot

__all__ = [
    "BoNhanDangTrucTuyen",
    "TY_LE_NGUOI_TOI_THIEU",
    "chieu_dai_than",
    "dac_trung_cua_so",
    "ten_dac_trung",
]

# Cửa sổ có người ở ít hơn tỉ lệ khung này → NHAN_CHUA_RO (giống
# ``ty_le_nguoi_toi_thieu`` của config S1e khi nạp clip ngoại tuyến).
TY_LE_NGUOI_TOI_THIEU = 0.5

# Sai số cho phép khi so sánh thời điểm (giây): bù biểu diễn float của
# t = i/fps (0.04 không viết đúng trong nhị phân) — nhỏ hơn mọi khoảng khung thật.
_EPS_LUOI = 1e-6


def _kiem_so_nguyen(ten: str, gia_tri: int, nho_nhat: int = 1) -> int:
    gia_tri = int(gia_tri)
    if gia_tri < nho_nhat:
        raise ValueError(f"{ten} phải ≥ {nho_nhat}, nhận {gia_tri}")
    return gia_tri


def chieu_dai_than(kps17: np.ndarray) -> np.ndarray:
    """Chiều dài thân từng khung: khoảng cách giữa-vai → giữa-hông.

    Cùng định nghĩa với ``normalize_skeleton`` (COCO17: vai 5, 6; hông 11, 12).
    ``kps17``: (..., 17, 3) → trả về (...,). Khung không người (khớp 0) → 0.
    """
    kps17 = np.asarray(kps17, dtype=np.float64)
    giua_vai = 0.5 * (kps17[..., 5, :2] + kps17[..., 6, :2])
    giua_hong = 0.5 * (kps17[..., 11, :2] + kps17[..., 12, :2])
    return np.linalg.norm(giua_vai - giua_hong, axis=-1)


def ten_dac_trung() -> list[str]:
    """Tên cột đặc trưng — trùng ``build_features(kind="coords+angles")`` (43 cột).

    Gọi ``build_features`` trên một khung xương giả hợp lệ (chiều dài thân > 0)
    để lấy tên cột — không liệt kê tay, tránh lệch thứ tự khi ``features.py`` đổi.
    """
    kps = np.zeros((1, 17, 3), dtype=np.float64)
    kps[0, 5, :2] = (0.0, 0.0)   # vai trái
    kps[0, 6, :2] = (2.0, 0.0)   # vai phải
    kps[0, 11, :2] = (0.0, 2.0)  # hông trái
    kps[0, 12, :2] = (2.0, 2.0)  # hông phải
    kps[0, :, 2] = 0.9
    _, ten = build_features(kps, 25.0, "coords+angles")
    return ten


def dac_trung_cua_so(kps_cua_so, scale) -> np.ndarray:
    """Thống kê đặc trưng của MỘT cửa sổ với thước chuẩn hoá cho trước.

    - ``kps_cua_so``: (W, 17, 3) COCO-17, pixel ảnh gốc (khung không người =
      khớp 0, như cache keypoint).
    - ``scale``: thước chuẩn hoá hữu hạn > 0 — trung vị chiều dài thân trên bộ
      đệm trực tuyến (thay trung vị CẢ clip của ``normalize_skeleton``).
    - Trả về vector (4F,) float32 = ``window_stats`` của ma trận đặc trưng (W, F)
      có thứ tự cột trùng ``build_features(kind="coords+angles")``: toạ độ chuẩn
      hoá 17 khớp (34 cột ``{khớp}_x/_y``) rồi 9 góc (``ANGLE_DEFS`` +
      ``angle_trunk``, mỗi giá trị = số độ / 180).
    - Chuẩn hoá dùng lại ``normalize_skeleton`` (thước riêng của cửa sổ) rồi đổi
      thước: (xy − giữa hông)/s_own × (s_own/scale) = (xy − giữa hông)/scale —
      không chép lại công thức tâm/thước.
    - Góc NaN (khớp độ tin cậy < 0.3) → 0 TRƯỚC ``window_stats`` — giống
      ``nap_windows`` thay NaN bằng 0 lúc train (các số 0 có mặt trong
      mean/std/min/max), không dùng nanmean bỏ qua.
    """
    kps = np.asarray(kps_cua_so, dtype=np.float64)
    if kps.ndim != 3 or kps.shape[1:] != (17, 3):
        raise ValueError(f"kps_cua_so phải hình (W, 17, 3), nhận được {kps.shape}")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale phải hữu hạn > 0, nhận {scale}")
    s_own = float(np.median(chieu_dai_than(kps)))
    if not (math.isfinite(s_own) and s_own > 0):
        raise ValueError(f"chiều dài thân trung vị của cửa sổ không hợp lệ ({s_own})")
    chuan = normalize_skeleton(kps)
    chuan[:, :, :2] *= s_own / scale

    cot = [chuan[:, i, j] for i in range(len(COCO17)) for j in (0, 1)]
    goc = joint_angles(chuan)
    for ten_goc in ANGLE_DEFS:
        cot.append(np.asarray(goc[ten_goc], dtype=np.float64) / 180.0)
    cot.append(np.asarray(trunk_inclination(chuan), dtype=np.float64) / 180.0)
    feat = np.stack(cot, axis=1).astype(np.float32)
    feat = np.where(np.isnan(feat), np.float32(0.0), feat)
    return window_stats(feat[None])[0]


class BoNhanDangTrucTuyen:
    """Nhận dạng bài tập trực tuyến: ``them_khung`` từng khung, ``dat_lai`` từng phiên.

    - ``__init__(duong_mo_hinh, k_lam_muot=5, cua_so_chuan_hoa_s=10.0)``: nạp file
      joblib (dict do ``scripts/app/train_bo_nhan_dang.py`` tạo — xem docstring
      module cho các khoá).
    - ``them_khung(keypoints | None, t) -> dict | None``: nhận khớp (17, 3) hoặc
      ``None`` (không thấy người) tại thời điểm ``t`` giây (tăng dần, fps nguồn
      bất kỳ). Trả ``None`` với các khung không làm cửa sổ mới phát; khi một cửa
      sổ phát thì trả ``{"bai_tap": nhãn, "xac_suat": {lớp: p}}`` (cửa sổ thiếu
      người → ``NHAN_CHUA_RO`` + ``xac_suat`` rỗng). Nếu MỘT khung làm nhiều cửa
      sổ phát cùng lúc (nguồn fps rất thấp) → trả kết quả cửa sổ CUỐI.
    - ``dat_lai()``: xoá toàn bộ trạng thái (bộ đệm, luồng làm mượt) → phiên mới.
    """

    def __init__(self, duong_mo_hinh, k_lam_muot: int = 5, cua_so_chuan_hoa_s: float = 10.0):
        duong = Path(duong_mo_hinh)
        if not duong.is_file():
            raise FileNotFoundError(f"Không có file mô hình: {duong}")
        with open(duong, "rb") as f:
            ban_goi = joblib.load(f)
        for khoa in ("mo_hinh", "lop", "kind", "win_s", "hop_s", "fps_muc_tieu", "ten_dac_trung"):
            if khoa not in ban_goi:
                raise KeyError(f"file joblib thiếu khoá {khoa!r}: {duong}")
        self._mo_hinh = ban_goi["mo_hinh"]
        self._lop = [str(t) for t in ban_goi["lop"]]
        self._kind = str(ban_goi["kind"])
        if self._kind != "coords+angles":
            raise ValueError(f"kind phải 'coords+angles', nhận {self._kind!r}")
        self._win_s = float(ban_goi["win_s"])
        self._hop_s = float(ban_goi["hop_s"])
        self._fps = float(ban_goi["fps_muc_tieu"])
        self._ten_dac_trung = [str(t) for t in ban_goi["ten_dac_trung"]]
        if not (math.isfinite(self._fps) and self._fps > 0):
            raise ValueError(f"fps_muc_tieu phải hữu hạn > 0, nhận {self._fps}")
        # cùng công thức cắt cửa sổ với sliding_windows (int(round(...)))
        self._W = int(round(self._win_s * self._fps))
        self._hop = int(round(self._hop_s * self._fps))
        if self._W <= 0 or self._hop <= 0:
            raise ValueError(f"win_s/hop_s quá nhỏ cho fps={self._fps} (W={self._W}, bước={self._hop})")
        self._k_lam_muot = _kiem_so_nguyen("k_lam_muot", k_lam_muot)
        self._cua_so_chuan_hoa_s = float(cua_so_chuan_hoa_s)
        if not (math.isfinite(self._cua_so_chuan_hoa_s) and self._cua_so_chuan_hoa_s > 0):
            raise ValueError(f"cua_so_chuan_hoa_s phải hữu hạn > 0, nhận {cua_so_chuan_hoa_s}")
        self.dat_lai()

    # ------------------------------------------------------------ phiên ----

    def dat_lai(self) -> None:
        """Bắt đầu phiên mới: xoá bộ đệm lấy mẫu lại, bộ đệm chuẩn hoá, luồng làm mượt."""
        self._t_truoc: float | None = None   # thời điểm khung đã nhận gần nhất (giây)
        self._kps_truoc: np.ndarray | None = None  # khớp khung đã nhận gần nhất
        self._k_tiep = 0          # chỉ số ô lưới kế tiếp chưa lấp
        self._bo_nho: list[tuple[np.ndarray, bool]] = []  # khung đã lấy mẫu lại (ô lưới)
        self._slot_dau = 0        # chỉ số ô lưới của _bo_nho[0] (phần đã cắt bỏ)
        self._n_phat = 0          # số cửa sổ đã phát từ đầu phiên
        self._proba_gan: deque = deque(maxlen=self._k_lam_muot)  # luồng xác suất làm mượt
        self._dac_trung_cuoi: np.ndarray | None = None  # thống kê cửa sổ cuối (kiểm tra/test)

    def them_khung(self, keypoints, t) -> dict | None:
        """Nhận MỘT khung tại thời điểm ``t`` giây → kết quả của cửa sổ mới phát, hoặc None."""
        t = float(t)
        if not math.isfinite(t):
            raise ValueError(f"t phải hữu hạn, nhận {t}")
        if self._t_truoc is not None and t < self._t_truoc - _EPS_LUOI:
            raise ValueError(f"t phải tăng dần trong một phiên: {self._t_truoc:.6f} → {t:.6f}")
        kps = None
        if keypoints is not None:
            kps = np.asarray(keypoints, dtype=np.float64)
            if kps.shape != (17, 3):
                raise ValueError(f"keypoints phải hình (17, 3) hoặc None, nhận {kps.shape}")
        self._lap_o_luoi(kps, t)
        ket_qua = None
        while self._du_cua_so_ke():
            ket_qua = self._tinh_cua_so_ke()
        self._cat_bo_nho()
        return ket_qua

    # ------------------------------------------- lấy mẫu lại về 25 fps ----

    def _lap_o_luoi(self, kps: np.ndarray | None, t: float) -> None:
        """Lấp các ô lưới 25 fps mới bằng khung đã nhận GẦN NHẤT (≤ thời điểm ô).

        Ô k có thời điểm k/fps. Sau khi nhận khung tại ``t``, mọi ô k với
        k/fps ≤ t (+ sai số) được lấp: ô trùng thời điểm khung hiện tại lấy
        khung hiện tại, ô trước đó lấy khung trước (khung đã nhận gần nhất);
        trước khung đầu nhận được, các ô đã qua giữ khung đầu.
        """
        fps = self._fps
        k_max = int(math.floor((t + _EPS_LUOI) * fps))
        for k in range(self._k_tiep, k_max + 1):
            if self._kps_truoc is None or abs(k / fps - t) <= _EPS_LUOI:
                gia_tri, co_nguoi = kps, kps is not None
            else:
                gia_tri, co_nguoi = self._kps_truoc, self._kps_truoc is not None
            khop = np.zeros((17, 3), dtype=np.float64) if gia_tri is None else gia_tri.copy()
            self._bo_nho.append((khop, co_nguoi))
        if k_max >= self._k_tiep:
            self._k_tiep = k_max + 1
        self._kps_truoc = kps
        self._t_truoc = t

    def _du_cua_so_ke(self) -> bool:
        """Cửa sổ kế (mỗi ``hop`` ô một cửa sổ, phủ ``W`` ô) đã đủ khung chưa."""
        bat = self._hop * self._n_phat
        return self._slot_dau <= bat and bat + self._W <= self._slot_dau + len(self._bo_nho)

    def _cat_bo_nho(self) -> None:
        """Bỏ các ô lưới cũ hơn ``cua_so_chuan_hoa_s`` giây.

        Chỉ được cắt phần cũ hơn CẢ mốc chuẩn hoá lẫn ô bắt đầu của cửa sổ kế
        chưa phát (i_giu là min của hai mốc): cắt sâu hơn làm mất lịch sử mà
        ``_scale_chuan_hoa`` cần, cắt nông hơn (qua mốc cửa sổ kế) làm cửa sổ
        kế không còn đủ khung để phát.
        """
        if self._t_truoc is None:
            return
        moc = (self._t_truoc - self._cua_so_chuan_hoa_s) * self._fps
        i_giu = min(
            max(int(math.ceil(moc - _EPS_LUOI)), self._slot_dau),
            self._hop * self._n_phat,
        )
        bo = i_giu - self._slot_dau
        if bo > 0:
            del self._bo_nho[:bo]
            self._slot_dau = i_giu

    # --------------------------------------------- tính một cửa sổ ----

    def _scale_chuan_hoa(self) -> float | None:
        """Trung vị chiều dài thân trên các khung đã nhận trong ``cua_so_chuan_hoa_s`` giây.

        Trả về None khi không chuẩn hoá được (bộ đệm rỗng hoặc trung vị ≤ 0 —
        nhiều khung không người), caller sẽ trả ``NHAN_CHUA_RO``.
        """
        moc = (self._t_truoc - self._cua_so_chuan_hoa_s) * self._fps
        i_giu = max(int(math.ceil(moc - _EPS_LUOI)), self._slot_dau)
        phan = self._bo_nho[i_giu - self._slot_dau :]
        if not phan:
            return None
        scale = float(np.median(chieu_dai_than(np.stack([q[0] for q in phan]))))
        if not (math.isfinite(scale) and scale > 0):
            return None
        return scale

    def _tinh_cua_so_ke(self) -> dict:
        """Tính cửa sổ kế: lọc người → chuẩn hoá → predict_proba → làm mượt."""
        n = self._n_phat
        self._n_phat += 1
        bat = self._hop * n - self._slot_dau
        phan = self._bo_nho[bat : bat + self._W]
        w_kps = np.stack([q[0] for q in phan])
        w_co = np.asarray([q[1] for q in phan], dtype=bool)
        # tỉ lệ khung có người trong cửa sổ — dưới ngưỡng thì không có dữ liệu tin cậy
        if float(w_co.mean()) < TY_LE_NGUOI_TOI_THIEU:
            self._dac_trung_cuoi = None
            return {"bai_tap": NHAN_CHUA_RO, "xac_suat": {}}
        scale = self._scale_chuan_hoa()
        if scale is None:
            self._dac_trung_cuoi = None
            return {"bai_tap": NHAN_CHUA_RO, "xac_suat": {}}
        dac_trung = dac_trung_cua_so(w_kps, scale)
        self._dac_trung_cuoi = dac_trung
        proba = np.asarray(self._mo_hinh.predict_proba(dac_trung[None]), dtype=np.float64)[0]
        self._proba_gan.append(proba)
        day = np.stack(tuple(self._proba_gan))
        # nhãn = trung_binh_truot trên k xác suất gần nhất (trùng đường ngoại tuyến A07);
        # trung_binh dưới đây là chính đại lượng trung_binh_truot lấy argmax → nhất quán
        vi = int(trung_binh_truot(day, self._k_lam_muot)[-1])
        trung_binh = day.mean(axis=0)
        return {
            "bai_tap": self._lop[vi],
            "xac_suat": {lop: float(p) for lop, p in zip(self._lop, trung_binh)},
        }
