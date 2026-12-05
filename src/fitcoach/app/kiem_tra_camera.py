"""Kiểm tra khung hình và góc đặt camera (giải pháp ngắn hạn cho rủi ro R1, R4 — doc 05).

App cũ (Xu_li_anh) hiện "góc máy" và ghi chú khi góc quay không hợp. App mới chỉ có pose 2D,
nên góc khớp đổi theo hướng camera (P14, quét 19 clip ngày 30/11: 5/19 clip quay xiên hoặc
từ trên xuống bị nhận nhầm thành lunge). Module này KHÔNG sửa được khớp kém — nó chỉ
**nói cho người tập biết** để họ chỉnh camera trước khi tập.

Luật đều đơn giản, đọc được, chạy trên ``KetQuaKhung`` (không cần ảnh):

- ``khong_nguoi``  : không có hộp người.
- ``qua_nho``      : cạnh lớn của hộp < ``TI_LE_NGUOI_MIN`` cạnh tương ứng của khung.
- ``mat_dau`` / ``mat_chan`` / ``sat_mep``: hộp chạm mép trên / dưới / trái-phải của khung.
- ``sai_huong``    : trục thân (giữa vai → giữa cổ chân, hoặc giữa hông) không hợp bài:
  chống đẩy mà thân dựng đứng trong khung (camera nhìn dọc người), hoặc squat/lunge/bật
  nhảy mà thân nằm ngang (thường do video/điện thoại bị xoay).
- ``goc_nhin``     : lời khuyên mềm theo góc nhìn ước lượng (xem ``uoc_luong_goc_nhin``).

Các ngưỡng là **[SUY LUẬN]** từ hình học cơ thể, chưa đo trên bộ nhãn — ghi rõ trong báo cáo.
``BoKiemTraCamera`` làm mượt theo thời gian: một cảnh báo chỉ hiện khi đúng liên tục
≥ ``GIU_HIEN_S`` giây, để không nhấp nháy theo từng khung.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fitcoach.app.giao_tiep import KetQuaKhung

__all__ = [
    "CanhBaoCamera",
    "BoKiemTraCamera",
    "danh_gia_khung",
    "uoc_luong_goc_nhin",
    "goc_truc_than",
    "TEN_GOC_NHIN_VI",
    "TI_LE_NGUOI_MIN",
    "GIU_HIEN_S",
]

TI_LE_NGUOI_MIN = 0.30      # người chiếm < 30 % cạnh khung → quá nhỏ, khớp kém tin cậy
BIEN_MEP = 0.015            # hộp cách mép < 1,5 % → coi như bị cắt
CONF_MIN = 0.3              # khớp dùng để tính trục thân / góc nhìn
GOC_DUNG_TOI_DA = 35.0      # trục thân lệch phương thẳng đứng ≤ 35° → "đứng"
GOC_NAM_TOI_THIEU = 60.0    # lệch ≥ 60° → "nằm"
GIU_HIEN_S = 1.0            # cảnh báo phải đúng liên tục ≥ 1 s mới hiện

# Tỉ lệ bề ngang vai / chiều dài thân (giữa vai → giữa hông) trên ảnh.
# Người thật: vai ≈ 0,39 m, thân ≈ 0,50 m → chính diện ≈ 0,8; nhìn ngang ≈ 0,1–0,2. [SUY LUẬN]
NGUONG_CHINH_DIEN = 0.55
NGUONG_NGANG = 0.25

TEN_GOC_NHIN_VI = {"chinh_dien": "chính diện", "cheo": "chéo", "ngang": "ngang (bên hông)"}

_TEN_BAI = {"squat": "Squat", "pushup": "Chống đẩy", "lunge": "Lunge", "jumpingjack": "Bật nhảy"}
_BAI_DUNG = ("squat", "lunge", "jumpingjack")


@dataclass(frozen=True)
class CanhBaoCamera:
    """Một cảnh báo về khung hình; ``ma`` cố định để giao diện/test so khớp, ``loi`` để hiển thị."""

    ma: str
    loi: str


def _trung_diem(kps: np.ndarray, a: int, b: int) -> np.ndarray | None:
    """Trung điểm hai khớp đủ tin cậy; chỉ một khớp đủ → lấy khớp đó; không có → None."""
    tot = [kps[i, :2] for i in (a, b) if kps[i, 2] >= CONF_MIN and np.all(np.isfinite(kps[i, :2]))]
    if not tot:
        return None
    return np.mean(tot, axis=0)


def goc_truc_than(keypoints: np.ndarray | None) -> float | None:
    """Góc (độ, 0–90) giữa trục thân và phương thẳng đứng của ảnh; None nếu thiếu khớp.

    Trục = giữa vai → giữa cổ chân (thiếu cổ chân thì giữa hông). 0° = đứng, 90° = nằm ngang.
    """
    if keypoints is None:
        return None
    kps = np.asarray(keypoints, dtype=np.float64).reshape(17, 3)
    vai = _trung_diem(kps, 5, 6)
    duoi = _trung_diem(kps, 15, 16)
    if duoi is None:
        duoi = _trung_diem(kps, 11, 12)
    if vai is None or duoi is None:
        return None
    dx, dy = duoi - vai
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def uoc_luong_goc_nhin(keypoints: np.ndarray | None) -> str | None:
    """Ước lượng camera nhìn người "chinh_dien" / "cheo" / "ngang"; None nếu thiếu khớp.

    Dựa trên tỉ lệ bề ngang vai / chiều dài thân trên ảnh: nhìn ngang thì hai vai gần chồng
    lên nhau nên tỉ lệ nhỏ. Không phụ thuộc người đứng hay nằm. **[SUY LUẬN]**, chưa đo.
    """
    if keypoints is None:
        return None
    kps = np.asarray(keypoints, dtype=np.float64).reshape(17, 3)
    if min(kps[5, 2], kps[6, 2]) < CONF_MIN:
        return None
    vai = _trung_diem(kps, 5, 6)
    hong = _trung_diem(kps, 11, 12)
    if vai is None or hong is None:
        return None
    than = float(np.linalg.norm(vai - hong))
    if than < 1e-6:
        return None
    ti_le = float(np.linalg.norm(kps[5, :2] - kps[6, :2])) / than
    if ti_le >= NGUONG_CHINH_DIEN:
        return "chinh_dien"
    if ti_le <= NGUONG_NGANG:
        return "ngang"
    return "cheo"


def danh_gia_khung(kq: KetQuaKhung, rong: int, cao: int) -> list[CanhBaoCamera]:
    """Các cảnh báo TỨC THỜI của một khung (chưa làm mượt). ``rong``/``cao`` = kích thước ảnh gốc."""
    if kq.box is None:
        return [CanhBaoCamera("khong_nguoi", "Chưa thấy người — đứng vào giữa khung, cách camera 2–3 m")]

    x1, y1, x2, y2 = (float(v) for v in np.asarray(kq.box).reshape(4))
    ket_qua: list[CanhBaoCamera] = []
    ti_le = max((y2 - y1) / max(cao, 1), (x2 - x1) / max(rong, 1))
    if ti_le < TI_LE_NGUOI_MIN:
        ket_qua.append(CanhBaoCamera("qua_nho", "Người quá nhỏ trong khung — lại gần camera hơn"))
    if y1 <= BIEN_MEP * cao:
        ket_qua.append(CanhBaoCamera("mat_dau", "Khung hình cắt mất đầu — lùi xa hoặc hạ camera xuống"))
    if y2 >= (1 - BIEN_MEP) * cao:
        ket_qua.append(CanhBaoCamera("mat_chan", "Khung hình cắt mất chân — lùi xa hoặc nâng camera lên"))
    if x1 <= BIEN_MEP * rong or x2 >= (1 - BIEN_MEP) * rong:
        ket_qua.append(CanhBaoCamera("sat_mep", "Người sát mép khung — dịch vào giữa"))

    bai = kq.bai_khoa or kq.bai_tap
    goc = goc_truc_than(kq.keypoints)
    if goc is not None:
        if bai == "pushup" and goc <= GOC_DUNG_TOI_DA:
            ket_qua.append(CanhBaoCamera(
                "sai_huong", "Chống đẩy: đặt camera ngang bên hông để thấy cả thân nằm ngang"))
        elif bai in _BAI_DUNG and goc >= GOC_NAM_TOI_THIEU:
            ket_qua.append(CanhBaoCamera(
                "sai_huong",
                f"{_TEN_BAI[bai]} cần thấy người đứng — kiểm tra camera/điện thoại có bị xoay ngang không"))

    goc_nhin = uoc_luong_goc_nhin(kq.keypoints)
    if goc_nhin == "chinh_dien" and bai in ("squat", "lunge"):
        ket_qua.append(CanhBaoCamera(
            "goc_nhin", f"{_TEN_BAI[bai]}: quay chéo 45° hoặc ngang để đo góc gối chính xác hơn"))
    return ket_qua


class BoKiemTraCamera:
    """Làm mượt cảnh báo theo thời gian: hiện khi đúng liên tục ≥ ``giu_hien_s`` giây.

    Mỗi ``ma`` có mốc bắt đầu riêng; khung nào không còn cảnh báo đó thì mốc bị xoá ngay
    (người vừa chỉnh xong camera thì cảnh báo tắt luôn, không bắt chờ).
    """

    def __init__(self, giu_hien_s: float = GIU_HIEN_S):
        self.giu_hien_s = float(giu_hien_s)
        self.dat_lai()

    def dat_lai(self) -> None:
        self._t_dau: dict[str, float] = {}
        self.goc_nhin: str | None = None

    def cap_nhat(self, kq: KetQuaKhung, rong: int, cao: int) -> list[CanhBaoCamera]:
        """Thêm một khung; trả các cảnh báo đã ổn định (thứ tự như ``danh_gia_khung``)."""
        tuc_thoi = danh_gia_khung(kq, rong, cao)
        ma_hien_tai = {cb.ma for cb in tuc_thoi}
        for ma in list(self._t_dau):
            if ma not in ma_hien_tai:
                del self._t_dau[ma]
        for ma in ma_hien_tai:
            self._t_dau.setdefault(ma, float(kq.t))
        goc_nhin = uoc_luong_goc_nhin(kq.keypoints)
        if goc_nhin is not None or kq.box is None:
            self.goc_nhin = goc_nhin
        return [cb for cb in tuc_thoi if float(kq.t) - self._t_dau[cb.ma] >= self.giu_hien_s]
