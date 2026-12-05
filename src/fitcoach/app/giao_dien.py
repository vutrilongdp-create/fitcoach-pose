"""Giao diện app FitCoach — vẽ ``KetQuaKhung`` của lõi lên khung hình (APP2_T01).

Chỉ phụ thuộc ``fitcoach.app.giao_tiep`` (giao kèo chung) nên chạy được với lõi
giả ``DongCoGia`` khi lõi thật của APP1 chưa có.

Vẽ trên mỗi khung:
- hộp người và khung xương COCO-17 (bỏ khớp có độ tin cậy < 0,3);
- bảng góc trên trái: tên bài bằng tiếng Việt có dấu, thanh xác suất của 3 lớp
  cao nhất, số rep của bài hiện tại (chữ thật to), điểm form + nhận xét của rep
  vừa chốt, dải 10 ô tròn màu điểm form của 10 rep gần nhất, rep các bài khác;
- góc dưới: fps hiển thị và thời gian xử lý theo khâu (``thoi_gian_ms``).

``cv2.putText`` không vẽ được chữ tiếng Việt có dấu → mọi chữ đi qua Pillow với
font Windows (segoeui/arial, có dự phòng). Font tạo MỘT lần và cache — không tạo
lại mỗi khung.

Hiệu ứng "vừa xong một rep" (nhấn mạnh số rep ~0,5 s) cần trạng thái giữa các
khung → nằm trong lớp :class:`BoVe`; hàm :func:`ve_khung` tự do không giữ trạng
thái (chỉ nhấn ngay tại khung chốt rep). ``chay_app.py`` dùng một ``BoVe`` cho
cả phiên.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fitcoach.app.giao_tiep import KetQuaKhung
from fitcoach.pose.keypoints import SKELETON
from fitcoach.pose.tracker import OneEuroFilter

__all__ = [
    "ve_khung", "BoVe", "LamMuotKhungXuong", "ve_tong_ket",
    "TEN_BAI_VI", "BON_BAI", "NGUONG_TIN_CAY",
    "NGUONG_DIEM_TOT", "NGUONG_DIEM_TAM", "mau_diem",
]

# Ngưỡng độ tin cậy khớp để vẽ (đồng bộ với scripts/pose/chay_video_app.py).
NGUONG_TIN_CAY = 0.3

# Ngưỡng màu điểm form — dùng chung với web dashboard (phiếu APP2_T03).
NGUONG_DIEM_TOT = 80   # ≥ 80 → tốt
NGUONG_DIEM_TAM = 50   # 50–79 → tạm, < 50 → kém, None → chưa chấm


def mau_diem(diem: int | None) -> tuple[int, int, int]:
    """Màu BGR của điểm form: ≥ 80 xanh lá (tốt) · 50–79 vàng (tạm) · < 50 đỏ (kém) · None xám."""
    if diem is None:
        return (160, 160, 160)   # xám — chưa chấm
    if diem >= NGUONG_DIEM_TOT:
        return (80, 220, 60)     # xanh lá
    if diem >= NGUONG_DIEM_TAM:
        return (0, 215, 255)     # vàng
    return (60, 60, 230)         # đỏ

# Thời gian (giây, theo đồng hồ của lõi) giữ hiệu ứng nhấn sau khi chốt rep.
_THOI_GIAN_NHAN_S = 0.5

# Khoảng thời gian (giây) nhãn tầng 3 khác bài đã khoá LIÊN TỤC trước khi hiện
# cảnh báo "Mô hình thấy giống …" (APP1_T04 — tránh nháy khi nhãn nhấp nhô).
_THOI_GIAN_LECH_S = 3.0

# Bốn bài chính của đề tài (nhãn nội bộ của lõi).
BON_BAI = ("squat", "pushup", "lunge", "jumpingjack")

# Nhãn nội bộ → tên hiển thị tiếng Việt có dấu.
TEN_BAI_VI: dict[str, str] = {
    "squat": "Squat",
    "pushup": "Chống đẩy",
    "lunge": "Lunge",
    "jumpingjack": "Bật nhảy dang tay chân",
    "khong_tap": "Không tập",
    "chua_ro": "Đang nhận dạng…",
}

# Tên khâu thời gian → nhãn hiển thị ở góc dưới.
TEN_KHAU_VI: tuple[tuple[str, str], ...] = (
    ("tang12", "tầng 1+2"),
    ("tang3", "tầng 3"),
    ("dem", "đếm"),
    ("tong", "tổng"),
)

# Màu BGR dùng chung.
_MAU_HOP = (30, 230, 255)      # vàng nhạt — hộp người
_MAU_XUONG = (100, 255, 120)   # xanh lá — cạnh xương
_MAU_KHOP = (50, 160, 255)     # cam — khớp
_MAU_CHU = (255, 255, 255)     # trắng
_MAU_VANG = (0, 255, 255)      # vàng đậm — hiệu ứng rep mới
_MAU_THANH = (100, 220, 60)    # xanh lá — thanh xác suất

# Ứng viên font Windows có dấu tiếng Việt (đậm trước, thường sau) + dự phòng.
_CAC_FONT_THUONG = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
)
_CAC_FONT_DAM = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

# Cache font Pillow: (kích cỡ, đậm) → font. Tạo một lần, dùng lại mọi khung.
_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _lay_font(kich_co: int, dam: bool = False):
    """Trả font Pillow đã cache theo ``(kích cỡ, đậm)``; có dự phòng khi thiếu font."""
    khoa = (kich_co, dam)
    if khoa in _FONT_CACHE:
        return _FONT_CACHE[khoa]
    font = None
    for duong in (_CAC_FONT_DAM if dam else _CAC_FONT_THUONG):
        try:
            font = ImageFont.truetype(duong, kich_co)
            break
        except OSError:
            continue
    if font is None:
        # Dự phòng cuối: font mặc định của Pillow (có thể thiếu dấu tiếng Việt).
        try:
            font = ImageFont.load_default(size=kich_co)
        except TypeError:
            font = ImageFont.load_default()
    _FONT_CACHE[khoa] = font
    return font


def _do_rong_chu(chu: str, kich_co: int, dam: bool = False) -> int:
    """Độ rộng (pixel) của chuỗi với font đã cache — dùng để tính bố cục."""
    return int(_lay_font(kich_co, dam).getlength(chu))


# Bố cục chữ được gom vào danh sách này rồi vẽ MỘT lượt qua Pillow
# (tránh chuyển đổi ảnh BGR↔PIL nhiều lần mỗi khung).
# Mỗi phần tử: (chuỗi, (x, y) góc trên trái, kích cỡ, màu BGR, đậm).
_DongChu = list[tuple[str, tuple[int, int], int, tuple[int, int, int], bool]]


def _ve_loat_chu(anh: np.ndarray, cac_chu: _DongChu) -> np.ndarray:
    """Vẽ mọi chuỗi của khung qua Pillow (chữ tiếng Việt có dấu)."""
    if not cac_chu:
        return anh
    hinh = Image.fromarray(cv2.cvtColor(anh, cv2.COLOR_BGR2RGB))
    bo_ve = ImageDraw.Draw(hinh)
    for chu, (x, y), kich_co, mau_bgr, dam in cac_chu:
        r, g, b = mau_bgr[2], mau_bgr[1], mau_bgr[0]
        bo_ve.text((x, y), chu, font=_lay_font(kich_co, dam), fill=(r, g, b))
    return cv2.cvtColor(np.asarray(hinh), cv2.COLOR_RGB2BGR)


def _so_thap_phan(x: float, chu_so: int = 1) -> str:
    """Định dạng số kiểu tiếng Việt: dấu phẩy là dấu thập phân."""
    chu = f"{x:.{chu_so}f}"
    return chu.replace(".", ",")


class LamMuotKhungXuong:
    """Làm mượt toạ độ khớp CHỈ ĐỂ HIỂN THỊ bằng One Euro độc lập từng khớp.

    Không đụng tới ``KetQuaKhung`` đưa vào tầng nhận dạng, đếm rep hay chấm form.
    Mỗi khớp tự đặt lại khi mất tín hiệu (``conf < nguong_tin_cay`` hoặc không
    hữu hạn), khi khe thời gian vượt ``max_gap_s``, hoặc khi ``t`` không tăng.
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        nguong_tin_cay: float = NGUONG_TIN_CAY,
        max_gap_s: float = 0.5,
        so_khop: int = 17,
    ) -> None:
        self._nguong_tin_cay = float(nguong_tin_cay)
        self._max_gap_s = float(max_gap_s)
        self._bo_loc = [
            OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
            for _ in range(so_khop)
        ]
        self._t_truoc: float | None = None

    def dat_lai(self) -> None:
        """Xoá lịch sử làm mượt của mọi khớp (khi đổi phiên hoặc mất người)."""
        self._t_truoc = None
        for bo_loc in self._bo_loc:
            bo_loc.reset()

    def cap_nhat(self, keypoints, t: float) -> np.ndarray | None:
        """Trả bản sao ``(N, 3)`` đã làm mượt phần toạ độ khớp tin cậy."""
        if keypoints is None:
            self.dat_lai()
            return None

        khop = np.array(keypoints, dtype=np.float64, copy=True)
        t_giay = float(t)
        if not math.isfinite(t_giay):
            self.dat_lai()
            return khop

        if self._t_truoc is not None:
            dt = t_giay - self._t_truoc
            if dt <= 0.0 or dt > self._max_gap_s:
                self.dat_lai()

        so_khop = min(len(khop), len(self._bo_loc))
        for i in range(so_khop):
            hop_le = (
                khop[i, 2] >= self._nguong_tin_cay
                and np.isfinite(khop[i, :2]).all()
            )
            if hop_le:
                khop[i, :2] = self._bo_loc[i](khop[i, :2], t_giay)
            else:
                self._bo_loc[i].reset()

        self._t_truoc = t_giay
        return khop


def _ve_hinh_hoc(
    anh: np.ndarray,
    kq: KetQuaKhung,
    keypoints_ve: np.ndarray | None = None,
) -> None:
    """Vẽ hộp người, cạnh xương và khớp (thao tác trực tiếp trên ``anh``)."""
    if kq.box is not None:
        x1, y1, x2, y2 = np.rint(np.asarray(kq.box)).astype(int).tolist()
        cv2.rectangle(anh, (x1, y1), (x2, y2), _MAU_HOP, 2)

    nguon_khop = keypoints_ve if keypoints_ve is not None else kq.keypoints
    if nguon_khop is None:
        return
    khop = np.asarray(nguon_khop)
    du_tin_cay = (khop[:, 2] >= NGUONG_TIN_CAY) & np.isfinite(khop[:, :2]).all(axis=1)
    diem = {
        i: tuple(np.rint(khop[i, :2]).astype(int).tolist())
        for i in np.flatnonzero(du_tin_cay)
    }
    # Nét 3 px khử răng cưa (mép mờ dần → nhìn ~2,5–2,8 px); OpenCV chỉ nhận độ dày nguyên.
    for a, b in SKELETON:
        if a in diem and b in diem:
            cv2.line(anh, diem[a], diem[b], _MAU_XUONG, 3, cv2.LINE_AA)
    for xy in diem.values():
        cv2.circle(anh, xy, 4, _MAU_KHOP, -1, cv2.LINE_AA)


def _ve_nen_mo(anh: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Tô một vùng nền tối mờ (giảm sáng còn 45%) để chữ nổi lên."""
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(anh.shape[1], x2), min(anh.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    vung = anh[y1:y2, x1:x2]
    anh[y1:y2, x1:x2] = (vung.astype(np.float32) * 0.45).astype(np.uint8)


class _KhungBang:
    """Bố cục bảng thông tin: tính kích cỡ trước (cho nền mờ), vẽ sau (chữ + thanh)."""

    def __init__(self, cao_anh: int):
        self.cao_ten = max(16, round(cao_anh * 0.045))
        self.cao_rep = max(28, round(cao_anh * 0.105))
        self.cao_nho = max(12, round(cao_anh * 0.023))
        self.cac_dong: list[tuple[str, int, bool, tuple[int, int, int], float | None]] = []
        # mỗi dòng: (chuỗi, kích cỡ, đậm, màu, xác suất vẽ thanh kèm dòng)
        self.cac_dai_o: list[tuple[int, list[tuple[int, int, int] | None]]] = []
        # mỗi dải: (đường kính ô, màu từng ô; None = ô trống chưa đủ rep)
        self.x = 8
        self.y = 8

    def them(self, chu: str, kich_co: int, dam: bool, mau: tuple[int, int, int],
             xac_suat: float | None = None) -> None:
        self.cac_dong.append((chu, kich_co, dam, mau, xac_suat))

    def them_dai_o(self, kich_co: int, mau_list: list[tuple[int, int, int] | None]) -> None:
        """Thêm một dải ô tròn (điểm form 10 rep gần nhất) ở cuối bảng."""
        self.cac_dai_o.append((kich_co, list(mau_list)))

    def rong_ten_lop(self) -> int:
        """Độ rộng tên lớp dài nhất trong các dòng có thanh — thanh bắt đầu sau đó."""
        return max((_do_rong_chu(c, k, d) for c, k, d, _, p in self.cac_dong if p is not None), default=0)

    def do_rong(self) -> int:
        # Dòng có thanh: tên lớp (dài nhất) + 8 + thanh 90 + 8 + phần trăm (~52 px).
        rong = 0
        ten_lop = self.rong_ten_lop()
        for chu, kich_co, dam, _, xac_suat in self.cac_dong:
            rong_dong = _do_rong_chu(chu, kich_co, dam)
            if xac_suat is not None:
                rong_dong = ten_lop + 8 + 90 + 8 + 52
            rong = max(rong, rong_dong)
        # Dải ô: 10 ô, mỗi ô chiếm (đường kính + 6 px) đệm.
        for kich_co, _ in self.cac_dai_o:
            rong = max(rong, 10 * (kich_co + 6))
        return rong

    def do_cao(self) -> int:
        cao = 0
        for _, kich_co, _, _, _ in self.cac_dong:
            cao += round(kich_co * 1.4)
        for kich_co, _ in self.cac_dai_o:
            cao += kich_co + round(kich_co * 0.6)
        return cao

    def ve(self, anh: np.ndarray) -> _DongChu:
        """Vẽ nền mờ + các thanh; trả danh sách chữ để vẽ lô qua Pillow."""
        rong, cao = self.do_rong(), self.do_cao()
        _ve_nen_mo(anh, self.x - 4, self.y - 4, self.x + rong + 10, self.y + cao + 8)
        cac_chu: _DongChu = []
        y = self.y
        x_thanh = self.x + self.rong_ten_lop() + 8  # thanh nằm SAU tên lớp, không đè chữ
        for chu, kich_co, dam, mau, xac_suat in self.cac_dong:
            buoc = round(kich_co * 1.4)
            if xac_suat is not None:
                # Thanh ngang 90 px + phần trăm, cùng dòng với tên lớp.
                y_thanh = y + round(kich_co * 0.45)
                dai_thanh = 90
                cv2.rectangle(
                    anh,
                    (x_thanh, y_thanh),
                    (x_thanh + dai_thanh, y_thanh + round(kich_co * 0.5)),
                    (70, 70, 70),
                    -1,
                )
                dai_day = int(round(dai_thanh * min(1.0, max(0.0, xac_suat))))
                if dai_day > 0:
                    cv2.rectangle(
                        anh,
                        (x_thanh, y_thanh),
                        (x_thanh + dai_day, y_thanh + round(kich_co * 0.5)),
                        _MAU_THANH,
                        -1,
                    )
                chu_phan_tram = f"{round(xac_suat * 100):d}%"
                cac_chu.append((chu, (self.x, y), kich_co, mau, dam))
                cac_chu.append((
                    chu_phan_tram,
                    (x_thanh + dai_thanh + 8, y + round(kich_co * 0.2)),
                    kich_co,
                    mau,
                    False,
                ))
            else:
                cac_chu.append((chu, (self.x, y), kich_co, mau, dam))
            y += buoc
        # Các dải ô tròn (điểm form) — vẽ bằng OpenCV sau phần chữ.
        for kich_co, mau_list in self.cac_dai_o:
            ban_kinh = kich_co // 2
            for i in range(10):
                tam_x = self.x + i * (kich_co + 6) + ban_kinh
                tam_y = y + ban_kinh
                if i < len(mau_list):
                    cv2.circle(anh, (tam_x, tam_y), ban_kinh, mau_list[i], -1, cv2.LINE_AA)
                else:
                    cv2.circle(anh, (tam_x, tam_y), ban_kinh, (120, 120, 120), 1, cv2.LINE_AA)
            y += kich_co + round(kich_co * 0.6)
        return cac_chu


def _bang_thong_tin(
    kq: KetQuaKhung,
    cao_anh: int,
    nhan_rep: tuple[str, int] | None,
    lich_su_rep: dict[str, list] | None = None,
    rep_gan_nhat=None,
    canh_bao: str | None = None,
) -> _KhungBang:
    """Dựng bảng góc trên trái: tên bài, xác suất, số rep (to), form rep vừa chốt, dải 10 ô, cảnh báo.

    ``lich_su_rep``: bài → danh sách ``SuKienRep`` theo thứ tự chốt (BoVe giữ);
    ``rep_gan_nhat``: ``SuKienRep`` chốt gần nhất của phiên. Khi cả hai rỗng
    (hàm ``ve_khung`` tự do), form lấy từ ``kq.rep_moi`` của khung nếu có.
    ``canh_bao`` khác None → dòng vàng "Mô hình thấy giống …" (trạng thái lệch
    được tính trong ``BoVe`` — xem :meth:`BoVe.canh_bao`).
    """
    bang = _KhungBang(cao_anh)
    ten_bai = TEN_BAI_VI.get(kq.bai_tap, kq.bai_tap)
    if kq.bai_khoa is not None:
        ten_bai += " (khoá)"  # đếm/chấm đang theo bài người dùng đã khoá
    bang.them(ten_bai, bang.cao_ten, True, _MAU_CHU)

    for lop, xac_suat in sorted(kq.xac_suat.items(), key=lambda kv: -kv[1])[:3]:
        mau = _MAU_VANG if lop == kq.bai_tap else _MAU_CHU
        bang.them(TEN_BAI_VI.get(lop, lop), bang.cao_nho, False, mau, xac_suat)

    # Số rep bài hiện tại — thật to; nhấn màu vàng trong ~0,5 s sau khi chốt rep.
    if kq.bai_tap in BON_BAI:
        so_rep = kq.so_rep.get(kq.bai_tap, 0)
        chu_rep = str(so_rep)
        manh = nhan_rep is not None and nhan_rep[0] == kq.bai_tap
        kich_co = round(bang.cao_rep * 1.3) if manh else bang.cao_rep
        bang.them(chu_rep, kich_co, True, _MAU_VANG if manh else _MAU_HOP)

        # Form của rep vừa chốt gần nhất (nếu chưa có rep / chưa chấm → "Form: –").
        rep_gan = rep_gan_nhat
        if rep_gan is None and kq.rep_moi:
            rep_gan = kq.rep_moi[-1]
        if rep_gan is not None and rep_gan.diem is not None:
            bang.them(
                f"Form rep vừa rồi: {rep_gan.diem}", bang.cao_nho, False, mau_diem(rep_gan.diem),
            )
        else:
            bang.them("Form: –", bang.cao_nho, False, mau_diem(None))
        # Tối đa 2 nhận xét lỗi của rep gần nhất — chữ nhỏ hơn nữa.
        if rep_gan is not None:
            for nhan_xet in rep_gan.nhan_xet[:2]:
                bang.them(
                    f"· {nhan_xet}",
                    max(11, round(bang.cao_nho * 0.85)),
                    False,
                    _MAU_CHU,
                )

        # Dải 10 ô tròn: điểm 10 rep gần nhất của bài hiện tại (ô trống = chưa đủ rep).
        lich_su = (lich_su_rep or {}).get(kq.bai_tap, [])
        bang.them_dai_o(max(10, round(cao_anh * 0.035)), [mau_diem(sk.diem) for sk in lich_su[-10:]])

        # Rep các bài khác — chữ nhỏ.
        for bai in BON_BAI:
            if bai == kq.bai_tap:
                continue
            so = kq.so_rep.get(bai, 0)
            if so > 0:
                bang.them(f"{TEN_BAI_VI[bai]}: {so}", bang.cao_nho, False, _MAU_CHU)
    else:
        bang.them("–", bang.cao_rep, True, _MAU_HOP)
    if canh_bao is not None:
        bang.them(canh_bao, bang.cao_nho, False, _MAU_VANG)
    return bang


def _dong_goc_duoi(kq: KetQuaKhung, fps_hien_thi: float | None, cao_anh: int) -> list[str]:
    """Các dòng chữ góc dưới trái: fps hiển thị + thời gian theo khâu."""
    cac_dong: list[str] = []
    if fps_hien_thi is not None:
        cac_dong.append(f"Fps hiển thị: {_so_thap_phan(fps_hien_thi)}")
    cac_ms = [
        f"{ten_hien} {_so_thap_phan(kq.thoi_gian_ms[ten_khau])} ms"
        for ten_khau, ten_hien in TEN_KHAU_VI
        if ten_khau in kq.thoi_gian_ms
    ]
    if cac_ms:
        cac_dong.append(" · ".join(cac_ms))
    return cac_dong


def _ve_khung_loi(
    frame_bgr: np.ndarray,
    kq: KetQuaKhung,
    fps_hien_thi: float | None,
    nhan_rep: tuple[str, int] | None,
    lich_su_rep: dict[str, list] | None = None,
    rep_gan_nhat=None,
    canh_bao: str | None = None,
    keypoints_ve: np.ndarray | None = None,
) -> np.ndarray:
    """Phần vẽ chung của :func:`ve_khung` và :meth:`BoVe.ve_khung`.

    ``nhan_rep`` khác None → đang trong hiệu ứng nhấn rep (bài, số thứ tự);
    ``lich_su_rep`` / ``rep_gan_nhat`` do ``BoVe`` giữ (hàm tự do bỏ trống);
    ``canh_bao`` khác None → dòng vàng cảnh báo lệch bài (chỉ ``BoVe`` tính).
    """
    anh = np.array(frame_bgr, copy=True)  # không bao giờ sửa ảnh đầu vào
    cao, rong = anh.shape[:2]
    _ve_hinh_hoc(anh, kq, keypoints_ve=keypoints_ve)

    cac_chu: _DongChu = _bang_thong_tin(
        kq, cao, nhan_rep, lich_su_rep, rep_gan_nhat, canh_bao,
    ).ve(anh)

    cac_dong_duoi = _dong_goc_duoi(kq, fps_hien_thi, cao)
    size_nho = _KhungBang(cao).cao_nho
    y = cao - 8 - round(size_nho * 1.4) * len(cac_dong_duoi)
    for dong in cac_dong_duoi:
        _ve_nen_mo(anh, 4, y - 2, 4 + _do_rong_chu(dong, size_nho) + 8, y + round(size_nho * 1.2))
        cac_chu.append((dong, (8, y), size_nho, _MAU_CHU, False))
        y += round(size_nho * 1.4)

    return _ve_loat_chu(anh, cac_chu)


def ve_khung(
    frame_bgr: np.ndarray,
    kq: KetQuaKhung,
    fps_hien_thi: float | None = None,
) -> np.ndarray:
    """Vẽ ``KetQuaKhung`` lên một bản sao của khung, trả ảnh MỚI cùng kích thước.

    Không trạng thái: hiệu ứng nhấn chỉ hiện đúng tại khung có ``rep_moi``.
    Muốn hiệu ứng kéo dài ~0,5 s qua các khung tiếp theo, tạo một
    :class:`BoVe` và gọi :meth:`BoVe.ve_khung` cho từng khung của phiên.

    Tham số:
        frame_bgr: khung BGR gốc (không bị sửa).
        kq: kết quả của lõi cho khung này (lõi thật hoặc ``DongCoGia``).
        fps_hien_thi: fps xử lý gần nhất để hiển thị (None → chỉ vẽ ms theo khâu).
    """
    nhan_rep = None
    if kq.rep_moi:
        sk = kq.rep_moi[-1]
        nhan_rep = (sk.bai_tap, sk.so_thu_tu)
    return _ve_khung_loi(frame_bgr, kq, fps_hien_thi, nhan_rep)


class BoVe:
    """Bộ vẽ có trạng thái giữa các khung (hiệu ứng nhấn rep, lịch sử điểm form).

    ``chay_app.py`` tạo đúng một ``BoVe`` cho cả phiên và gọi
    :meth:`ve_khung` với từng khung; ``r`` (đặt lại phiên) gọi :meth:`dat_lai`.
    Lịch sử rep (để dải 10 ô và "Form rep vừa rồi") giữ tại đây, không dùng
    biến toàn cục.

    Cảnh báo lệch (APP1_T04): khi lõi đang khoá bài (``bai_khoa`` khác None) mà
    nhãn tầng 3 (``bai_mo_hinh``) là một trong 4 bài KHÁC, liên tục ≥
    ``_THOI_GIAN_LECH_S`` giây → hiện dòng vàng "Mô hình thấy giống <bài>".
    Trạng thái lệch nằm trong ``BoVe`` (không biến toàn cục): nhãn không phải bài
    (``khong_tap``/``chua_ro``) hoặc trùng bài khoá → đặt lại; mở khoá → tắt ngay;
    đang khoá mà ``bai_mo_hinh`` chưa có (None) → giữ nguyên trạng thái cũ.
    """

    def __init__(self, lam_muot_khop: bool = True) -> None:
        self._t_rep_moi: float | None = None
        self._nhan_rep: tuple[str, int] | None = None
        self._lich_su_rep: dict[str, list] = {}   # bài → list[SuKienRep] theo thứ tự chốt
        self._rep_gan_nhat = None                 # SuKienRep chốt gần nhất của phiên
        self._t_lech: float | None = None    # thời điểm bắt đầu chuỗi lệch hiện tại
        self._bai_lech: str | None = None    # bài mà mô hình đang nhầm vào
        self._lam_muot = LamMuotKhungXuong() if lam_muot_khop else None

    def dat_lai(self) -> None:
        """Xoá trạng thái hiệu ứng, lịch sử rep và cảnh báo (bắt đầu phiên mới)."""
        self._t_rep_moi = None
        self._nhan_rep = None
        self._lich_su_rep = {}
        self._rep_gan_nhat = None
        self._t_lech = None
        self._bai_lech = None
        if self._lam_muot is not None:
            self._lam_muot.dat_lai()

    def canh_bao(self, kq: KetQuaKhung) -> str | None:
        """Cập nhật trạng thái lệch theo ``kq``; trả chuỗi cảnh báo đang hiện (hoặc None)."""
        lech = (
            kq.bai_khoa is not None
            and kq.bai_mo_hinh is not None
            and kq.bai_mo_hinh in BON_BAI
            and kq.bai_mo_hinh != kq.bai_khoa
        )
        if lech:
            if self._bai_lech != kq.bai_mo_hinh or self._t_lech is None:
                self._bai_lech = kq.bai_mo_hinh
                self._t_lech = kq.t
        elif kq.bai_khoa is None or kq.bai_mo_hinh is not None:
            # mở khoá → tắt cảnh báo ngay, kể cả khi chưa có nhãn tầng 3 mới.
            # mô hình có ý kiến và không lệch (trùng bài khoá, hoặc khong_tap/chua_ro) → đặt lại
            self._t_lech = None
            self._bai_lech = None
        if (
            self._bai_lech is not None
            and self._t_lech is not None
            and kq.t - self._t_lech >= _THOI_GIAN_LECH_S
        ):
            return f"Mô hình thấy giống {TEN_BAI_VI.get(self._bai_lech, self._bai_lech)}"
        return None

    def ve_khung(
        self,
        frame_bgr: np.ndarray,
        kq: KetQuaKhung,
        fps_hien_thi: float | None = None,
    ) -> np.ndarray:
        """Vẽ một khung; nhấn số rep khi vừa chốt (≤ 0,5 s) + cảnh báo lệch bài nếu có."""
        if kq.rep_moi:
            sk = kq.rep_moi[-1]
            self._t_rep_moi = kq.t
            self._nhan_rep = (sk.bai_tap, sk.so_thu_tu)
            self._lich_su_rep.setdefault(sk.bai_tap, []).append(sk)
            self._rep_gan_nhat = sk
        manh = (
            self._t_rep_moi is not None
            and self._nhan_rep is not None
            and (kq.t - self._t_rep_moi) <= _THOI_GIAN_NHAN_S
        )
        keypoints_ve = (
            self._lam_muot.cap_nhat(kq.keypoints, kq.t)
            if self._lam_muot is not None
            else None
        )
        return _ve_khung_loi(
            frame_bgr, kq, fps_hien_thi, self._nhan_rep if manh else None,
            self._lich_su_rep, self._rep_gan_nhat, self.canh_bao(kq), keypoints_ve=keypoints_ve,
        )


def ve_tong_ket(kich_thuoc, tong_ket: dict) -> np.ndarray:
    """Màn hình tổng kết phiên tập (tiếng Việt có dấu) — trả ảnh BGR mới.

    ``kich_thuoc`` là ``(rong, cao)`` pixel; ``tong_ket`` là dict của
    ``NhatKyPhien.tong_ket`` (``fitcoach.app.nhat_ky``). Bảng: bài, số rep,
    thời gian theo nhãn, nhịp trung bình (s/rep), điểm form trung bình theo bài;
    dòng "Lỗi hay gặp" (tối đa 2 lỗi phổ biến nhất); dòng cuối: fps xử lý và tỉ
    lệ khung mất người. Màn hẹp < 400 px rút gọn tiêu đề cột. Phiên rỗng
    (0 khung) cũng vẽ được — bảng trống, các số hiển thị "–".
    """
    rong, cao = int(kich_thuoc[0]), int(kich_thuoc[1])
    anh = np.full((cao, rong, 3), (38, 38, 38), dtype=np.uint8)
    size_tieu_de = max(20, round(cao * 0.06))
    size_bang = max(14, round(cao * 0.032))
    size_duoi = max(12, round(cao * 0.024))

    cac_chu: _DongChu = []
    y = round(cao * 0.06)
    cac_chu.append(("Tổng kết phiên tập", (round(rong * 0.06), y), size_tieu_de, _MAU_HOP, True))
    y += round(size_tieu_de * 1.5)

    thoi_gian_nhan: dict = tong_ket.get("thoi_gian_theo_nhan", {})
    tong_rep: dict = tong_ket.get("tong_rep", {})
    nhip: dict = tong_ket.get("nhip_tb_s_theo_rep", {})
    diem_tb: dict = tong_ket.get("diem_tb_theo_bai", {})
    loi_gap: dict = tong_ket.get("loi_hay_gap_theo_bai", {})
    cac_nhan = sorted(
        set(thoi_gian_nhan) | set(tong_rep),
        key=lambda nhan: -thoi_gian_nhan.get(nhan, 0.0),
    )
    cac_ten = [TEN_BAI_VI.get(nhan, nhan) for nhan in cac_nhan]

    # Màn hẹp (< 400 px): rút gọn tiêu đề cột để không tràn (APP2_T02 ghi hạn chế này).
    man_hiep = rong < 400
    cot_tg = "TG" if man_hiep else "Thời gian"
    cot_nhip = "Nhịp" if man_hiep else "Nhịp (s/rep)"

    # Toạ độ cột: tên bài (rộng theo tên dài nhất), rep, thời gian, nhịp, điểm TB.
    x1 = round(rong * 0.06)
    rong_ten = max(
        [_do_rong_chu(ten, size_bang) for ten in cac_ten]
        + [_do_rong_chu("Bài", size_bang), 0]
    )
    x2 = x1 + rong_ten + round(rong * (0.03 if man_hiep else 0.06))
    x3 = x2 + max(_do_rong_chu("999", size_bang), _do_rong_chu("Rep", size_bang)) + round(rong * 0.04)
    x4 = x3 + max(_do_rong_chu("99,9 s", size_bang), _do_rong_chu(cot_tg, size_bang)) + round(rong * 0.04)
    x5 = x4 + max(_do_rong_chu("9,99", size_bang), _do_rong_chu(cot_nhip, size_bang)) + round(rong * 0.04)

    cac_chu.append(("Bài", (x1, y), size_bang, _MAU_VANG, True))
    cac_chu.append(("Rep", (x2, y), size_bang, _MAU_VANG, True))
    cac_chu.append((cot_tg, (x3, y), size_bang, _MAU_VANG, True))
    cac_chu.append((cot_nhip, (x4, y), size_bang, _MAU_VANG, True))
    cac_chu.append(("Điểm TB", (x5, y), size_bang, _MAU_VANG, True))
    y += round(size_bang * 1.6)

    for nhan, ten in zip(cac_nhan, cac_ten):
        thoi_gian = thoi_gian_nhan.get(nhan, 0.0)
        so = tong_rep.get(nhan, 0)
        chu_nhip = _so_thap_phan(nhip[nhan], 2) if nhan in nhip else "–"
        chu_diem = _so_thap_phan(diem_tb[nhan], 1) if nhan in diem_tb else "–"
        cac_chu.append((ten, (x1, y), size_bang, _MAU_CHU, False))
        cac_chu.append((str(so), (x2, y), size_bang, _MAU_CHU, False))
        cac_chu.append((f"{_so_thap_phan(thoi_gian)} s", (x3, y), size_bang, _MAU_CHU, False))
        cac_chu.append((chu_nhip, (x4, y), size_bang, _MAU_CHU, False))
        cac_chu.append((chu_diem, (x5, y), size_bang, _MAU_CHU, False))
        y += round(size_bang * 1.5)

    # Lỗi hay gặp: gộp mọi bài, lấy tối đa 2 lỗi phổ biến nhất.
    loi_hop: dict[str, int] = {}
    for danh_sach in loi_gap.values():
        for nhan_xet, so_lan in danh_sach:
            loi_hop[nhan_xet] = loi_hop.get(nhan_xet, 0) + so_lan
    cac_loi = sorted(loi_hop.items(), key=lambda kv: -kv[1])[:2]
    if cac_loi:
        chu_loi = "Lỗi hay gặp: " + ", ".join(f"{nx} ({n})" for nx, n in cac_loi)
        cac_chu.append((
            chu_loi,
            (round(rong * 0.06), cao - round(size_duoi * 3.2) - round(cao * 0.05)),
            size_duoi,
            _MAU_CHU,
            False,
        ))

    fps = tong_ket.get("fps_xu_ly")
    chu_fps = "–" if fps is None else _so_thap_phan(float(fps), 2)
    ti_le_mat = float(tong_ket.get("ti_le_mat_nguoi", 0.0))
    dong_cuoi = (
        f"Fps xử lý: {chu_fps} · Khung mất người: {round(ti_le_mat * 100)}%"
    )
    cac_chu.append((
        dong_cuoi,
        (round(rong * 0.06), cao - round(size_duoi * 1.8) - round(cao * 0.05)),
        size_duoi,
        _MAU_CHU,
        False,
    ))

    return _ve_loat_chu(anh, cac_chu)
