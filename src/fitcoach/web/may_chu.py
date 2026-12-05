"""Máy chủ web FitCoach v2 (FastAPI + MJPEG + SSE, phiếu WEB_T01).

Mỗi thời điểm chỉ chạy một phiên trong một thread nền (``PhienChay``).
- Luồng hình ``GET /luong.mjpg``: chỉ vẽ hộp người + khung xương bằng
  ``fitcoach.app.giao_dien._ve_hinh_hoc`` trên bản sao ảnh, JPEG chất lượng 80,
  tối đa 15 khung/s, luôn ưu tiên khung mới nhất.
- Luồng dữ liệu ``GET /su_kien`` (SSE): ``trang_thai`` (≤ 10 lần/s), ``rep`` (hàng đợi
  riêng cho từng client, không bao giờ mất hoặc trùng), ``tong_ket`` và ``loi``.
- Lệnh điều khiển bằng POST JSON: ``/api/bat_dau``, ``/api/dung``, ``/api/dat_lai``,
  ``/api/khoa_bai`` (APP_T05: khoá / mở khoá bài, áp dụng ngay cả khi đang chạy).

APP_T05 (học từ app cũ): nguồn ``url`` cho camera điện thoại (IP Webcam, http/https/rtsp,
``GET /api/kiem_tra_nguon`` thử mở trước); trạng thái có thêm ``bai_khoa``, ``bai_mo_hinh``,
``canh_bao_camera`` (``fitcoach.app.kiem_tra_camera``) và ``goc_nhin``.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, closing
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

from fitcoach.app.giao_dien import LamMuotKhungXuong, TEN_BAI_VI, _ve_hinh_hoc
from fitcoach.app.giao_tiep import DongCo, KetQuaKhung, NHAN_CHUA_RO, SuKienRep
from fitcoach.app.kiem_tra_camera import TEN_GOC_NHIN_VI, BoKiemTraCamera, CanhBaoCamera
from fitcoach.app.nhat_ky import NhatKyPhien
from fitcoach.video.io import iter_frames, video_info

__all__ = [
    "BON_BAI_KHOA",
    "DUOI_VIDEO_HOP_LE",
    "kiem_tra_ten_video",
    "kiem_tra_url_luong",
    "lan_ips",
    "tao_app",
]

DUOI_VIDEO_HOP_LE = (".mp4", ".avi", ".mov")
BON_BAI_KHOA = ("squat", "pushup", "lunge", "jumpingjack")
_GIAO_THUC_URL = ("http", "https", "rtsp")
_TIMEOUT_URL_MS = 5000  # bẫy app cũ: timeout phải truyền qua params của VideoCapture, set() sau không có tác dụng

# Bài không có trong app (app v1: squat/pushup/lunge/jumpingjack): video tên dạng
# "<mã>_<bài>_<gốc>.mp4" (data_ca_nhan/da_xu_ly) chứa token bài này thì ẩn khỏi danh sách.
BAI_AN_KHOI_DANH_SACH = ("plank",)


def video_bi_an(ten: str) -> bool:
    """True nếu tên file chứa token bài không có trong app (vd ``01_plank_x.mp4``)."""
    cac_token = Path(ten).stem.lower().split("_")
    return any(b in cac_token for b in BAI_AN_KHOI_DANH_SACH)
_THU_MUC_TINH = Path(__file__).resolve().parent / "static"

_FPS_MJPEG_TOI_DA = 15.0
_KHOANG_MJPEG_MIN = 1.0 / _FPS_MJPEG_TOI_DA
_CHAT_LUONG_JPEG = 80
_KHOANG_TRANG_THAI_MIN = 0.10  # ≤ 10 lần/giây
_CHU_KY_PING_SSE_S = 15.0
_TRONG_SO_EMA_FPS = 0.1

_CAC_FONT_TIENG_VIET = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/times.ttf",
)


def kiem_tra_ten_video(ten: str, thu_muc_video: Path) -> Path:
    """Kiểm tra tên file video hợp lệ nằm trực tiếp trong ``thu_muc_video``.

    Chặn ``..``, đường dẫn tuyệt đối, ký tự phân cách thư mục, ký tự ổ đĩa và
    đuôi ngoài ``.mp4/.avi/.mov``. Ném ``ValueError`` kèm lý do tiếng Việt khi sai.
    """
    if not isinstance(ten, str) or not ten.strip():
        raise ValueError("Chưa chọn tên file video.")
    if "\x00" in ten:
        raise ValueError("Tên file video chứa ký tự không hợp lệ.")
    if "/" in ten or "\\" in ten or ":" in ten:
        raise ValueError("Chỉ chấp nhận tên file video trực tiếp, không kèm đường dẫn.")
    if ".." in ten:
        raise ValueError("Tên file video không được chứa '..'.")
    if Path(ten).is_absolute() or Path(ten).name != ten:
        raise ValueError("Tên file video không hợp lệ.")

    thu_muc_goc = Path(thu_muc_video).resolve()
    duong = thu_muc_goc / ten
    if duong.suffix.lower() not in DUOI_VIDEO_HOP_LE:
        raise ValueError("Định dạng video không hỗ trợ (chỉ nhận .mp4, .avi, .mov).")

    duong_thuc = duong.resolve()
    if duong_thuc.parent != thu_muc_goc:
        raise ValueError("File video phải nằm trực tiếp trong thư mục video.")
    if not duong_thuc.is_file():
        raise ValueError(f"Không tìm thấy file video '{ten}' trong thư mục video.")
    return duong_thuc


def kiem_tra_url_luong(url: str) -> str:
    """Kiểm tra URL luồng camera điện thoại (vd ``http://192.168.1.5:8080/video`` của IP Webcam).

    Chỉ nhận http/https/rtsp, có máy chủ, không khoảng trắng, ≤ 500 ký tự. Ném ``ValueError``.
    """
    from urllib.parse import urlsplit

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Chưa nhập URL luồng camera điện thoại.")
    url = url.strip()
    if len(url) > 500 or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("URL luồng không hợp lệ.")
    phan = urlsplit(url)
    if phan.scheme.lower() not in _GIAO_THUC_URL:
        raise ValueError("URL luồng phải bắt đầu bằng http://, https:// hoặc rtsp://.")
    if not phan.hostname:
        raise ValueError("URL luồng thiếu địa chỉ máy (vd http://192.168.1.5:8080/video).")
    return url


def _mo_luong_url(url: str) -> cv2.VideoCapture:
    """Mở luồng URL với timeout mở/đọc 5 s (truyền qua params — xem bẫy app cũ trong CLAUDE.md)."""
    return cv2.VideoCapture(
        url,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, _TIMEOUT_URL_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, _TIMEOUT_URL_MS],
    )


def lan_ips() -> list[str]:
    """Liệt kê các địa chỉ IPv4 LAN để in URL truy cập từ điện thoại cùng Wi-Fi."""
    ips: set[str] = set()
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET)
        ips |= {
            info[4][0]
            for info in infos
            if not info[4][0].startswith(("127.", "169.254."))
        }
    except OSError:
        pass
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.settimeout(0)
        probe.connect(("8.8.8.8", 80))
        ip = probe.getsockname()[0]
        if not ip.startswith(("127.", "169.254.")):
            ips.add(ip)
        probe.close()
    except OSError:
        pass
    return sorted(ips)


def _tai_font_cho(kich_co: int):
    """Nạp font có dấu tiếng Việt cho ảnh chờ MJPEG."""
    for duong in _CAC_FONT_TIENG_VIET:
        try:
            return ImageFont.truetype(duong, kich_co)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=kich_co)
    except TypeError:
        return ImageFont.load_default()


def _tao_anh_cho_jpeg(rong: int = 640, cao: int = 360) -> bytes:
    """Tạo ảnh JPEG nền tối hiển thị chữ 'Chưa bắt đầu' khi chưa có phiên."""
    hinh = Image.new("RGB", (rong, cao), (15, 18, 22))
    bo_ve = ImageDraw.Draw(hinh)
    font_chinh = _tai_font_cho(28)
    font_phu = _tai_font_cho(15)
    chu_chinh = "Chưa bắt đầu"
    chu_phu = "Chọn nguồn Video hoặc Webcam rồi nhấn Bắt đầu"

    hop_1 = bo_ve.textbbox((0, 0), chu_chinh, font=font_chinh)
    w1, h1 = hop_1[2] - hop_1[0], hop_1[3] - hop_1[1]
    bo_ve.text(((rong - w1) // 2, cao // 2 - h1 - 6), chu_chinh, font=font_chinh, fill=(232, 237, 243))

    hop_2 = bo_ve.textbbox((0, 0), chu_phu, font=font_phu)
    w2 = hop_2[2] - hop_2[0]
    bo_ve.text(((rong - w2) // 2, cao // 2 + 12), chu_phu, font=font_phu, fill=(147, 161, 176))

    anh_bgr = cv2.cvtColor(np.asarray(hinh), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", anh_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), _CHAT_LUONG_JPEG])
    if not ok:
        raise RuntimeError("Không mã hoá được ảnh chờ JPEG.")
    return buf.tobytes()


def _fps_ema(thoi_gian_ms: dict[str, float], fps_truoc: float | None) -> float | None:
    """Cập nhật trung bình trôi cho fps xử lý từ ``thoi_gian_ms['tong']``."""
    ms_tong = float(thoi_gian_ms.get("tong", 0.0) or 0.0)
    if ms_tong <= 0:
        return fps_truoc
    fps_hien_tai = 1000.0 / ms_tong
    if fps_truoc is None:
        return fps_hien_tai
    return fps_truoc * (1.0 - _TRONG_SO_EMA_FPS) + fps_hien_tai * _TRONG_SO_EMA_FPS


def _chuyen_trang_thai(
    kq: KetQuaKhung,
    fps_xu_ly: float | None,
    canh_bao: list[CanhBaoCamera] | None = None,
    goc_nhin: str | None = None,
) -> dict[str, Any]:
    """Đóng gói dữ liệu sự kiện SSE ``trang_thai`` từ một ``KetQuaKhung``."""
    bai_mo_hinh = getattr(kq, "bai_mo_hinh", None)
    return {
        "bai_khoa": getattr(kq, "bai_khoa", None),
        "bai_mo_hinh": bai_mo_hinh,
        "ten_bai_mo_hinh_vi": None if bai_mo_hinh is None else TEN_BAI_VI.get(bai_mo_hinh, bai_mo_hinh),
        "canh_bao_camera": [{"ma": cb.ma, "loi": cb.loi} for cb in (canh_bao or [])],
        "goc_nhin": goc_nhin,
        "ten_goc_nhin_vi": None if goc_nhin is None else TEN_GOC_NHIN_VI.get(goc_nhin, goc_nhin),
        "t": round(float(kq.t), 3),
        "bai_tap": kq.bai_tap,
        "ten_bai_vi": TEN_BAI_VI.get(kq.bai_tap, kq.bai_tap),
        "xac_suat": {str(k): round(float(v), 4) for k, v in kq.xac_suat.items()},
        "so_rep": {str(k): int(v) for k, v in kq.so_rep.items()},
        "fps_xu_ly": None if fps_xu_ly is None else round(float(fps_xu_ly), 2),
        "ms": {str(k): round(float(v), 2) for k, v in kq.thoi_gian_ms.items()},
        "co_nguoi": kq.box is not None,
    }


def _chuyen_rep(sk: SuKienRep) -> dict[str, Any]:
    """Đóng gói dữ liệu sự kiện SSE ``rep`` từ một ``SuKienRep``."""
    return {
        "bai_tap": sk.bai_tap,
        "so_thu_tu": int(sk.so_thu_tu),
        "t_bat_dau": round(float(sk.t_bat_dau), 3),
        "t_ket_thuc": round(float(sk.t_ket_thuc), 3),
        "diem": None if sk.diem is None else int(sk.diem),
        "nhan_xet": list(sk.nhan_xet),
        "bao_phu": None if sk.bao_phu is None else round(float(sk.bao_phu), 2),
    }


def _trang_thai_mac_dinh(bai_khoa: str | None = None) -> dict[str, Any]:
    return {
        "bai_khoa": bai_khoa,
        "bai_mo_hinh": None,
        "ten_bai_mo_hinh_vi": None,
        "canh_bao_camera": [],
        "goc_nhin": None,
        "ten_goc_nhin_vi": None,
        "t": 0.0,
        "bai_tap": NHAN_CHUA_RO,
        "ten_bai_vi": TEN_BAI_VI.get(NHAN_CHUA_RO, NHAN_CHUA_RO),
        "xac_suat": {},
        "so_rep": {},
        "fps_xu_ly": None,
        "ms": {},
        "co_nguoi": False,
    }


class _ClientSSE:
    """Hàng đợi riêng cho một kết nối SSE: giữ đủ mọi ``rep``/``tong_ket``/``loi``."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.wake = asyncio.Event()
        self._lock = threading.Lock()
        self._su_kien: deque[tuple[str, dict[str, Any]]] = deque()
        self._trang_thai: dict[str, Any] | None = None

    def day_su_kien(self, loai: str, du_lieu: dict[str, Any]) -> None:
        """Đẩy sự kiện vào hàng đợi client (an toàn gọi từ thread nền)."""
        with self._lock:
            if loai == "trang_thai":
                # Trạng thái chỉ cần bản mới nhất nếu client đọc chậm.
                self._trang_thai = du_lieu
            else:
                # Sự kiện rep / tong_ket / loi vào FIFO riêng, không bao giờ mất.
                self._su_kien.append((loai, du_lieu))
        try:
            self.loop.call_soon_threadsafe(self.wake.set)
        except RuntimeError:
            pass

    def lay_tat_ca(self) -> list[tuple[str, dict[str, Any]]]:
        """Rút mọi sự kiện đang chờ theo thứ tự FIFO rồi đến trạng thái mới nhất."""
        with self._lock:
            ket_qua = list(self._su_kien)
            self._su_kien.clear()
            if self._trang_thai is not None:
                ket_qua.append(("trang_thai", self._trang_thai))
                self._trang_thai = None
            self.wake.clear()
            return ket_qua


def _duong_luu_phien(thu_muc_phien: Path) -> Path:
    """Sinh đường dẫn ``phien_YYYYmmdd_HHMMSS.json``, tránh ghi đè nếu trùng trong cùng giây."""
    thu_muc_phien.mkdir(parents=True, exist_ok=True)
    moc = datetime.now().strftime("%Y%m%d_%H%M%S")
    ung_vien = thu_muc_phien / f"phien_{moc}.json"
    chi_so = 1
    while ung_vien.exists():
        ung_vien = thu_muc_phien / f"phien_{moc}_{chi_so}.json"
        chi_so += 1
    return ung_vien


class PhienChay:
    """Điều phối một phiên tập duy nhất chạy trong thread nền và phát dữ liệu ra web."""

    def __init__(
        self,
        tao_dong_co: Callable[[], DongCo],
        thu_muc_video: Path,
        thu_muc_phien: Path,
    ) -> None:
        self._tao_dong_co = tao_dong_co
        self._thu_muc_video = Path(thu_muc_video)
        self._thu_muc_phien = Path(thu_muc_phien)
        self._anh_cho_jpeg = _tao_anh_cho_jpeg()

        self._lock = threading.Lock()
        self._clients_lock = threading.Lock()
        self._clients: set[_ClientSSE] = set()

        self._dang_chay = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._reset_requested = False
        self._reset_done = threading.Event()
        self._dong_co_hien_tai: DongCo | None = None

        self._nguon: str | None = None
        self._ten_nguon: str | int | None = None
        self._trang_thai: dict[str, Any] | None = None
        self._cac_rep: list[dict[str, Any]] = []
        self._tong_ket: dict[str, Any] | None = None
        self._loi: str | None = None
        self._file_phien: str | None = None

        self._jpeg_moi_nhat: bytes | None = None
        self._jpeg_seq = 0

        # Khoá bài (APP_T05): lựa chọn của người dùng, giữ qua các phiên như DongCo.khoa_bai.
        self._bai_khoa: str | None = None
        self._khoa_can_ap_dung = False
        self._bo_kiem_tra = BoKiemTraCamera()

    def khoa_bai(self, bai: str | None) -> None:
        """Khoá một trong 4 bài (None = tự nhận dạng). Đang chạy → áp dụng ở khung kế tiếp."""
        if bai is not None and bai not in BON_BAI_KHOA:
            raise ValueError(f"Bài không hợp lệ: {bai!r} (chỉ nhận {', '.join(BON_BAI_KHOA)} hoặc null).")
        with self._lock:
            self._bai_khoa = bai
            self._khoa_can_ap_dung = True
            dang_chay = self._dang_chay
            tt = None
            if self._trang_thai is not None:
                self._trang_thai = {**self._trang_thai, "bai_khoa": bai}
                tt = dict(self._trang_thai)
        if tt is not None and not dang_chay:
            self._phat_sse("trang_thai", tt)

    def dang_ky_sse(self, client: _ClientSSE) -> None:
        with self._clients_lock:
            self._clients.add(client)

    def huy_dang_ky_sse(self, client: _ClientSSE) -> None:
        with self._clients_lock:
            self._clients.discard(client)

    def _phat_sse(self, loai: str, du_lieu: dict[str, Any]) -> None:
        with self._clients_lock:
            ds = list(self._clients)
        for client in ds:
            client.day_su_kien(loai, du_lieu)

    def anh_cho_jpeg(self) -> bytes:
        return self._anh_cho_jpeg

    def khung_mjpeg_hien_tai(self) -> tuple[bool, int, bytes | None]:
        with self._lock:
            return self._dang_chay, self._jpeg_seq, self._jpeg_moi_nhat

    def trang_thai_hien_tai(self) -> dict[str, Any]:
        with self._lock:
            return {
                "dang_chay": self._dang_chay,
                "nguon": self._nguon,
                "ten_nguon": self._ten_nguon,
                "trang_thai": None if self._trang_thai is None else dict(self._trang_thai),
                "cac_rep": list(self._cac_rep),
                "tong_ket": None if self._tong_ket is None else dict(self._tong_ket),
                "loi": self._loi,
                "file_phien": self._file_phien,
                "bai_khoa": self._bai_khoa,
            }

    def bat_dau(self, nguon: str, ten: str | None = None, chi_so: int = 0) -> None:
        """Khởi động phiên mới; ném ``RuntimeError`` (409) nếu đang chạy, ``ValueError`` (400) nếu sai."""
        if nguon not in ("video", "webcam", "url"):
            raise ValueError("Nguồn không hợp lệ (chỉ nhận 'video', 'webcam' hoặc 'url').")

        duong_video: Path | None = None
        url_luong: str | None = None
        if nguon == "video":
            duong_video = kiem_tra_ten_video(ten or "", self._thu_muc_video)
            ten_nguon: str | int = duong_video.name
        elif nguon == "url":
            url_luong = kiem_tra_url_luong(ten or "")
            ten_nguon = url_luong
        else:
            if isinstance(chi_so, bool) or not isinstance(chi_so, int) or chi_so < 0:
                raise ValueError("Chỉ số webcam phải là số nguyên không âm.")
            ten_nguon = chi_so

        luong_cu: threading.Thread | None = None
        with self._lock:
            if self._dang_chay:
                raise RuntimeError("Đang có phiên tập chạy — hãy dừng trước khi bắt đầu phiên mới.")
            luong_cu = self._thread

        if luong_cu is not None and luong_cu.is_alive():
            luong_cu.join(timeout=2.0)

        with self._lock:
            if self._dang_chay:
                raise RuntimeError("Đang có phiên tập chạy — hãy dừng trước khi bắt đầu phiên mới.")
            self._stop_event = threading.Event()
            self._reset_requested = False
            self._reset_done = threading.Event()
            self._dang_chay = True
            self._nguon = nguon
            self._ten_nguon = ten_nguon
            self._trang_thai = _trang_thai_mac_dinh(self._bai_khoa)
            self._cac_rep = []
            self._tong_ket = None
            self._loi = None
            self._file_phien = None
            self._jpeg_moi_nhat = None
            self._jpeg_seq = 0
            self._khoa_can_ap_dung = True
            self._bo_kiem_tra.dat_lai()

            self._thread = threading.Thread(
                target=self._chay_nen,
                args=(nguon, duong_video, chi_so, url_luong),
                daemon=True,
                name="FitCoachPhienChay",
            )
            self._thread.start()

    def dung(self, cho_ket_thuc: bool = True, timeout: float = 10.0) -> bool:
        """Yêu cầu dừng phiên hiện tại; trả True nếu có phiên vừa được yêu cầu dừng."""
        with self._lock:
            co_phien = self._dang_chay or (self._thread is not None and self._thread.is_alive())
            self._stop_event.set()
            luong = self._thread
        if cho_ket_thuc and luong is not None:
            luong.join(timeout=timeout)
        return co_phien

    def dat_lai(self) -> None:
        """Gọi ``dong_co.dat_lai()`` và khởi tạo nhật ký mới."""
        with self._lock:
            dang_chay = self._dang_chay
            if dang_chay:
                self._reset_requested = True
                self._reset_done.clear()
                ev = self._reset_done
            else:
                ev = None
                if self._dong_co_hien_tai is not None:
                    self._dong_co_hien_tai.dat_lai()
                self._cac_rep = []
                self._tong_ket = None
                self._loi = None
                self._file_phien = None
                self._trang_thai = _trang_thai_mac_dinh(self._bai_khoa)
        if ev is not None:
            ev.wait(timeout=2.0)
        else:
            self._phat_sse("trang_thai", _trang_thai_mac_dinh(self._bai_khoa))

    def _luu_va_ket_thuc(self, nhat_ky: NhatKyPhien, loi_neu_co: str | None = None) -> None:
        """Lưu nhật ký JSON nếu có khung hoặc kết thúc bình thường; phát ``loi`` / ``tong_ket``."""
        tk = nhat_ky.tong_ket()
        duong_json: Path | None = None
        if loi_neu_co is None or tk["so_khung"] > 0:
            duong_json = _duong_luu_phien(self._thu_muc_phien)
            nhat_ky.luu_json(duong_json)

        with self._lock:
            self._dang_chay = False
            if loi_neu_co is not None:
                self._loi = loi_neu_co
            if duong_json is not None:
                self._file_phien = str(duong_json)
            if loi_neu_co is None or tk["so_khung"] > 0:
                self._tong_ket = tk

        if loi_neu_co is not None:
            self._phat_sse("loi", {"thong_bao": loi_neu_co})
        if loi_neu_co is None or tk["so_khung"] > 0:
            self._phat_sse("tong_ket", tk)

    def _chay_nen(
        self, nguon: str, duong_video: Path | None, chi_so: int, url_luong: str | None = None,
    ) -> None:
        nhat_ky = NhatKyPhien()
        lam_muot = LamMuotKhungXuong()
        dong_co: DongCo | None = None
        fps_hien_thi: float | None = None
        t_gui_trang_thai_cuoi = 0.0
        t_ma_hoa_jpeg_cuoi = 0.0
        loi_thong_bao: str | None = None

        try:
            dong_co = self._tao_dong_co()
            dong_co.dat_lai()
            lam_muot.dat_lai()
            with self._lock:
                self._dong_co_hien_tai = dong_co

            if nguon == "video":
                assert duong_video is not None
                thong_tin = video_info(duong_video)
                fps = float(thong_tin["fps"])
                chu_ky = 1.0 / fps
                with closing(iter_frames(duong_video)) as luong_khung:
                    for khung in luong_khung:
                        if self._stop_event.is_set():
                            break
                        moc_bat_dau = time.perf_counter()
                        nhat_ky, fps_hien_thi, t_gui_trang_thai_cuoi, t_ma_hoa_jpeg_cuoi = self._xu_ly_mot_khung(
                            dong_co,
                            nhat_ky,
                            lam_muot,
                            khung.image,
                            khung.index / fps,
                            fps_hien_thi,
                            t_gui_trang_thai_cuoi,
                            t_ma_hoa_jpeg_cuoi,
                        )
                        con_lai = chu_ky - (time.perf_counter() - moc_bat_dau)
                        if con_lai > 0:
                            if self._stop_event.wait(timeout=con_lai):
                                break
            else:
                if nguon == "url":
                    assert url_luong is not None
                    cap = _mo_luong_url(url_luong)
                    ten_thiet_bi = "luồng camera điện thoại"
                else:
                    cap = cv2.VideoCapture(chi_so, cv2.CAP_DSHOW)
                    ten_thiet_bi = f"webcam {chi_so}"
                try:
                    if not cap.isOpened():
                        raise OSError(f"Không mở được {ten_thiet_bi}." + (
                            " Địa chỉ IP Webcam phải kết thúc bằng /video (vd 192.168.1.5:8080/video)."
                            if nguon == "url" else ""))
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    t0 = time.monotonic()
                    t_truoc: float | None = None
                    while not self._stop_event.is_set():
                        # Nếu vừa có lệnh đặt lại trong vòng webcam thì đặt lại đồng hồ t0.
                        with self._lock:
                            can_dat_lai = self._reset_requested
                        if can_dat_lai:
                            dong_co.dat_lai()
                            self._bo_kiem_tra.dat_lai()
                            lam_muot.dat_lai()
                            nhat_ky = NhatKyPhien()
                            fps_hien_thi = None
                            t0 = time.monotonic()
                            t_truoc = None
                            tt_moi = _trang_thai_mac_dinh(self._bai_khoa)
                            with self._lock:
                                self._cac_rep = []
                                self._tong_ket = None
                                self._loi = None
                                self._trang_thai = tt_moi
                                self._reset_requested = False
                                self._reset_done.set()
                            self._phat_sse("trang_thai", tt_moi)

                        ok, khung_bgr = cap.read()
                        if not ok or khung_bgr is None:
                            raise OSError(f"{ten_thiet_bi[0].upper()}{ten_thiet_bi[1:]} ngừng trả khung hình.")

                        t = time.monotonic() - t0
                        if t_truoc is not None and t <= t_truoc:
                            t = t_truoc + 1e-4
                        t_truoc = t
                        nhat_ky, fps_hien_thi, t_gui_trang_thai_cuoi, t_ma_hoa_jpeg_cuoi = self._xu_ly_mot_khung(
                            dong_co,
                            nhat_ky,
                            lam_muot,
                            khung_bgr,
                            t,
                            fps_hien_thi,
                            t_gui_trang_thai_cuoi,
                            t_ma_hoa_jpeg_cuoi,
                        )
                finally:
                    cap.release()
        except Exception as exc:
            loi_thong_bao = str(exc) or exc.__class__.__name__
        finally:
            with self._lock:
                if self._reset_requested:
                    self._reset_requested = False
                    self._reset_done.set()
            try:
                self._luu_va_ket_thuc(nhat_ky, loi_neu_co=loi_thong_bao)
            except Exception as loi_luu:
                with self._lock:
                    self._dang_chay = False
                    self._loi = f"Lỗi lưu phiên: {loi_luu}"
                self._phat_sse("loi", {"thong_bao": self._loi})

    def _xu_ly_mot_khung(
        self,
        dong_co: DongCo,
        nhat_ky: NhatKyPhien,
        lam_muot: LamMuotKhungXuong,
        khung_bgr: np.ndarray,
        t: float,
        fps_hien_thi: float | None,
        t_gui_trang_thai_cuoi: float,
        t_ma_hoa_jpeg_cuoi: float,
    ) -> tuple[NhatKyPhien, float | None, float, float]:
        with self._lock:
            can_dat_lai = self._reset_requested
        if can_dat_lai:
            dong_co.dat_lai()
            self._bo_kiem_tra.dat_lai()
            lam_muot.dat_lai()
            nhat_ky = NhatKyPhien()
            fps_hien_thi = None
            tt_moi = _trang_thai_mac_dinh(self._bai_khoa)
            with self._lock:
                self._cac_rep = []
                self._tong_ket = None
                self._loi = None
                self._trang_thai = tt_moi
                self._reset_requested = False
                self._reset_done.set()
            self._phat_sse("trang_thai", tt_moi)
            t_gui_trang_thai_cuoi = time.monotonic()

        with self._lock:
            ap_khoa = self._khoa_can_ap_dung
            bai_khoa = self._bai_khoa
            self._khoa_can_ap_dung = False
        if ap_khoa:
            dong_co.khoa_bai(bai_khoa)

        kq = dong_co.xu_ly(khung_bgr, t)
        kps_ve = lam_muot.cap_nhat(kq.keypoints, kq.t)
        nhat_ky.ghi(kq)
        fps_hien_thi = _fps_ema(kq.thoi_gian_ms, fps_hien_thi)
        cao_anh, rong_anh = khung_bgr.shape[:2]
        canh_bao = self._bo_kiem_tra.cap_nhat(kq, rong_anh, cao_anh)
        trang_thai = _chuyen_trang_thai(kq, fps_hien_thi, canh_bao, self._bo_kiem_tra.goc_nhin)
        cac_rep_moi = [_chuyen_rep(sk) for sk in kq.rep_moi]

        now = time.monotonic()
        jpeg_bytes: bytes | None = None
        if self._jpeg_seq == 0 or (now - t_ma_hoa_jpeg_cuoi) >= _KHOANG_MJPEG_MIN:
            anh_ve = khung_bgr.copy()
            _ve_hinh_hoc(anh_ve, kq, keypoints_ve=kps_ve)
            ok_jpg, buf = cv2.imencode(
                ".jpg", anh_ve, [int(cv2.IMWRITE_JPEG_QUALITY), _CHAT_LUONG_JPEG],
            )
            if ok_jpg:
                jpeg_bytes = buf.tobytes()
                t_ma_hoa_jpeg_cuoi = now

        with self._lock:
            self._trang_thai = trang_thai
            if cac_rep_moi:
                self._cac_rep.extend(cac_rep_moi)
            if jpeg_bytes is not None:
                self._jpeg_moi_nhat = jpeg_bytes
                self._jpeg_seq += 1

        # Mỗi SuKienRep gửi đúng một lần, không bao giờ bị giới hạn tần số chặn.
        for rep_dict in cac_rep_moi:
            self._phat_sse("rep", rep_dict)

        if t_gui_trang_thai_cuoi == 0.0 or (now - t_gui_trang_thai_cuoi) >= _KHOANG_TRANG_THAI_MIN:
            self._phat_sse("trang_thai", trang_thai)
            t_gui_trang_thai_cuoi = now

        return nhat_ky, fps_hien_thi, t_gui_trang_thai_cuoi, t_ma_hoa_jpeg_cuoi


def _dinh_dang_sse(loai: str, du_lieu: dict[str, Any]) -> bytes:
    chuoi_json = json.dumps(du_lieu, ensure_ascii=False)
    return f"event: {loai}\ndata: {chuoi_json}\n\n".encode("utf-8")


def tao_app(
    tao_dong_co: Callable[[], DongCo],
    thu_muc_video: Path,
    thu_muc_phien: Path,
) -> FastAPI:
    """Hàm nhà máy tạo ứng dụng FastAPI hoàn toàn độc lập, không dùng biến toàn cục."""
    thu_muc_video = Path(thu_muc_video)
    thu_muc_phien = Path(thu_muc_phien)
    phien = PhienChay(tao_dong_co, thu_muc_video, thu_muc_phien)
    app_thoat = threading.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        app_thoat.set()
        phien.dung(cho_ket_thuc=True, timeout=5.0)

    app = FastAPI(title="FitCoach v2", lifespan=lifespan)
    app.state.phien = phien
    app.mount("/static", StaticFiles(directory=str(_THU_MUC_TINH)), name="static")

    @app.get("/")
    def trang_chu() -> HTMLResponse:
        return HTMLResponse((_THU_MUC_TINH / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/video")
    def danh_sach_video() -> JSONResponse:
        ds: list[dict[str, Any]] = []
        if thu_muc_video.is_dir():
            cac_file = sorted(
                (
                    p
                    for p in thu_muc_video.iterdir()
                    if p.is_file() and p.suffix.lower() in DUOI_VIDEO_HOP_LE
                    and not video_bi_an(p.name)
                ),
                key=lambda p: p.name.lower(),
            )
            for tep in cac_file:
                kich_thuoc_mb = round(tep.stat().st_size / (1024 * 1024), 2)
                ds.append({"ten": tep.name, "kich_thuoc_mb": kich_thuoc_mb})
        return JSONResponse({"video": ds})

    @app.post("/api/bat_dau")
    async def bat_dau(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "Dữ liệu JSON không hợp lệ."}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"detail": "Nội dung yêu cầu phải là JSON object."}, status_code=400)

        nguon = body.get("nguon")
        ten = body.get("ten")
        chi_so = body.get("chi_so", 0)
        try:
            phien.bat_dau(nguon=nguon, ten=ten, chi_so=chi_so)
        except RuntimeError as loi_ban:
            return JSONResponse({"detail": str(loi_ban)}, status_code=409)
        except ValueError as loi_du_lieu:
            return JSONResponse({"detail": str(loi_du_lieu)}, status_code=400)
        return JSONResponse({"ok": True, "nguon": nguon})

    @app.post("/api/khoa_bai")
    async def khoa_bai(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"detail": "Dữ liệu JSON không hợp lệ."}, status_code=400)
        if not isinstance(body, dict) or "bai" not in body:
            return JSONResponse({"detail": "Cần trường 'bai' (tên bài hoặc null)."}, status_code=400)
        try:
            phien.khoa_bai(body["bai"])
        except ValueError as loi:
            return JSONResponse({"detail": str(loi)}, status_code=400)
        return JSONResponse({"ok": True, "bai_khoa": body["bai"]})

    @app.get("/api/kiem_tra_nguon")
    def kiem_tra_nguon(url: str = "") -> JSONResponse:
        """Thử mở URL camera điện thoại và đọc 1 khung (timeout 5 s) — như /api/check-source của app cũ."""
        try:
            url_sach = kiem_tra_url_luong(url)
        except ValueError as loi:
            return JSONResponse({"ok": False, "loi": str(loi)}, status_code=400)
        cap = _mo_luong_url(url_sach)
        try:
            if not cap.isOpened():
                return JSONResponse({
                    "ok": False,
                    "loi": ("Không mở được luồng — kiểm tra điện thoại cùng Wi-Fi, app IP Webcam đang chạy"
                            " và địa chỉ kết thúc bằng /video."),
                })
            ok, khung = cap.read()
            if not ok or khung is None:
                return JSONResponse({"ok": False, "loi": "Mở được nhưng không đọc được khung hình."})
            cao, rong = khung.shape[:2]
            return JSONResponse({"ok": True, "rong": int(rong), "cao": int(cao)})
        finally:
            cap.release()

    @app.post("/api/dung")
    def dung_phien() -> JSONResponse:
        da_dung = phien.dung(cho_ket_thuc=True, timeout=10.0)
        return JSONResponse({"ok": True, "da_dung": da_dung})

    @app.post("/api/dat_lai")
    def dat_lai_phien() -> JSONResponse:
        phien.dat_lai()
        return JSONResponse({"ok": True})

    @app.get("/api/trang_thai")
    def trang_thai() -> JSONResponse:
        return JSONResponse(phien.trang_thai_hien_tai())

    @app.get("/luong.mjpg")
    async def luong_mjpeg(request: Request) -> StreamingResponse:
        async def sinh_khung():
            seq_cuoi = -1
            moc_gui_cuoi = 0.0
            da_gui_khung_song = False
            da_gui_cho = False
            bat_dau_cho = time.monotonic()
            try:
                while not app_thoat.is_set() and not await request.is_disconnected():
                    dang_chay, seq, jpg = phien.khung_mjpeg_hien_tai()
                    if dang_chay and jpg is not None:
                        tre = _KHOANG_MJPEG_MIN - (time.monotonic() - moc_gui_cuoi)
                        if seq != seq_cuoi:
                            if da_gui_khung_song and tre > 0:
                                await asyncio.sleep(tre)
                                _, seq, jpg_moi = phien.khung_mjpeg_hien_tai()
                                if jpg_moi is not None:
                                    jpg = jpg_moi
                            phan_dau = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            yield phan_dau + jpg + b"\r\n"
                            seq_cuoi = seq
                            moc_gui_cuoi = time.monotonic()
                            da_gui_khung_song = True
                        else:
                            await asyncio.sleep(0.02)
                    elif dang_chay:
                        # Phiên vừa bắt đầu nhưng chưa có khung đầu tiên: đợi ngắn trước khi gửi ảnh chờ tạm.
                        if not da_gui_cho and (time.monotonic() - bat_dau_cho) >= 0.25:
                            anh_cho = phien.anh_cho_jpeg()
                            phan_dau = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(anh_cho)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            yield phan_dau + anh_cho + b"\r\n"
                            da_gui_cho = True
                        else:
                            await asyncio.sleep(0.02)
                    else:
                        if not da_gui_khung_song and not da_gui_cho:
                            anh_cho = phien.anh_cho_jpeg()
                            phan_dau = (
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(anh_cho)).encode("ascii")
                                + b"\r\n\r\n"
                            )
                            yield phan_dau + anh_cho + b"\r\n"
                        return
            except asyncio.CancelledError:
                return

        return StreamingResponse(
            sinh_khung(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/su_kien")
    async def luong_sse(request: Request) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        client = _ClientSSE(loop)
        phien.dang_ky_sse(client)

        async def sinh_su_kien():
            lan_gui_cuoi = time.monotonic()
            try:
                # Nếu đang có phiên chạy khi client vừa mở/tải lại trang, gửi đồng bộ trạng thái ngay.
                trang_thai_hien_tai = phien.trang_thai_hien_tai()
                if trang_thai_hien_tai["dang_chay"] and trang_thai_hien_tai["trang_thai"] is not None:
                    yield _dinh_dang_sse("trang_thai", trang_thai_hien_tai["trang_thai"])
                    lan_gui_cuoi = time.monotonic()

                while not app_thoat.is_set() and not await request.is_disconnected():
                    cac_su_kien = client.lay_tat_ca()
                    if cac_su_kien:
                        for loai, du_lieu in cac_su_kien:
                            yield _dinh_dang_sse(loai, du_lieu)
                        lan_gui_cuoi = time.monotonic()
                        continue

                    try:
                        await asyncio.wait_for(client.wake.wait(), timeout=1.0)
                    except asyncio.TimeoutError:
                        if time.monotonic() - lan_gui_cuoi >= _CHU_KY_PING_SSE_S:
                            yield b": ping\n\n"
                            lan_gui_cuoi = time.monotonic()
            except asyncio.CancelledError:
                return
            finally:
                phien.huy_dang_ky_sse(client)

        return StreamingResponse(
            sinh_su_kien(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app
