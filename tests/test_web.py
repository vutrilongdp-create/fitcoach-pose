"""Kiểm chứng giao diện web FitCoach v2 (FastAPI + SSE + MJPEG, phiếu WEB_T01).

Chạy bằng uvicorn thật trong thread nền và gọi bằng ``urllib.request`` (không dùng
``httpx`` / ``TestClient`` / ``websockets`` vì môi trường không cài sẵn).
"""

from __future__ import annotations

import json
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
import uvicorn

from fitcoach.app.giao_tiep import DongCoGia
from fitcoach.video.io import _thu_muc_tam_ascii
from fitcoach.web.may_chu import kiem_tra_ten_video, lan_ips, tao_app
from scripts.app import chay_web


def _tim_cong_trong() -> int:
    """Tìm một cổng TCP localhost đang rỗi."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tao_video_gia(duong: Path, so_khung: int = 100, fps: float = 25.0) -> None:
    """Tạo video MP4 giả nhỏ (160×120) trong ``tmp_path``, an toàn cả khi tên có dấu."""
    duong.parent.mkdir(parents=True, exist_ok=True)
    thu_tam = _thu_muc_tam_ascii()
    try:
        tep_tam = thu_tam / "gia.mp4"
        bo_ghi = cv2.VideoWriter(
            str(tep_tam), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120),
        )
        try:
            assert bo_ghi.isOpened(), f"Không tạo được video giả: {duong}"
            for i in range(so_khung):
                khung = np.full((120, 160, 3), 30 + (i % 180), dtype=np.uint8)
                cv2.putText(
                    khung,
                    f"f={i}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 220, 240),
                    2,
                )
                bo_ghi.write(khung)
        finally:
            bo_ghi.release()
        shutil.copyfile(tep_tam, duong)
    finally:
        shutil.rmtree(thu_tam, ignore_errors=True)


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 5.0):
    """Gọi HTTP JSON bằng ``urllib.request``, trả về ``(status_code, data_dict)``."""
    data_bytes = None
    headers = {}
    if payload is not None:
        data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return err.code, body


def _doc_phan_mjpeg_dau_tien(url: str, timeout: float = 5.0) -> bytes:
    """Mở luồng MJPEG, đọc tới khi thấy đủ ít nhất 1 khung JPEG (SOI..EOI) rồi đóng."""
    req = urllib.request.Request(url)
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        ctype = resp.headers.get("Content-Type", "")
        assert "multipart/x-mixed-replace" in ctype
        han = time.monotonic() + timeout
        while time.monotonic() < han:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
            if not chunk:
                break
            buf.extend(chunk)
            soi = buf.find(b"\xff\xd8")
            if soi != -1:
                eoi = buf.find(b"\xff\xd9", soi + 2)
                if eoi != -1:
                    return bytes(buf[soi : eoi + 2])
    pytest.fail("Không đọc được khung JPEG hoàn chỉnh từ /luong.mjpg trước khi hết giờ")


def _doc_sse_den_su_kien(
    url: str,
    su_kien_dung: tuple[str, ...] = ("tong_ket",),
    timeout: float = 15.0,
) -> list[tuple[str, dict]]:
    """Đọc luồng SSE theo dòng tới khi gặp một sự kiện thuộc ``su_kien_dung``."""
    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    ket_qua: list[tuple[str, dict]] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        ctype = resp.headers.get("Content-Type", "")
        assert "text/event-stream" in ctype
        loai_hien_tai = "message"
        cac_dong_du_lieu: list[str] = []
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if cac_dong_du_lieu:
                    payload = json.loads("\n".join(cac_dong_du_lieu))
                    ket_qua.append((loai_hien_tai, payload))
                    if loai_hien_tai in su_kien_dung:
                        break
                    loai_hien_tai = "message"
                    cac_dong_du_lieu = []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                loai_hien_tai = line[6:].strip()
            elif line.startswith("data:"):
                cac_dong_du_lieu.append(line[5:].lstrip())
    return ket_qua


def _chay_server(app):
    """Khởi chạy ``uvicorn.Server`` trong thread nền; trả ``(base_url, dung_fn)``."""
    cong = _tim_cong_trong()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=cong,
        log_level="warning",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    luong = threading.Thread(target=server.run, daemon=True)
    luong.start()
    han = time.monotonic() + 8.0
    while not server.started:
        if not luong.is_alive() or time.monotonic() > han:
            server.should_exit = True
            luong.join(timeout=3.0)
            raise RuntimeError("Không khởi động được uvicorn trong test")
        time.sleep(0.02)

    def dung():
        server.should_exit = True
        luong.join(timeout=5.0)
        assert not luong.is_alive(), "Thread uvicorn chưa thoát sạch"

    return f"http://127.0.0.1:{cong}", dung


# ------------------------------------------------------------------ unit ---


def test_kiem_tra_ten_video_hop_le_va_chan_duong_dan(tmp_path):
    """Hàm kiểm tên video chỉ cho phép tên file hợp lệ nằm trực tiếp trong thư mục."""
    thu_muc = tmp_path / "videos"
    thu_muc.mkdir()
    hop_le = thu_muc / "tap_squat.mp4"
    hop_le.write_bytes(b"fake")
    con = thu_muc / "sub"
    con.mkdir()
    (con / "an.mp4").write_bytes(b"fake")
    (thu_muc / "ghi_chu.txt").write_text("x", encoding="utf-8")

    assert kiem_tra_ten_video("tap_squat.mp4", thu_muc) == hop_le.resolve()

    for ten_xau in (
        "",
        "   ",
        "../x.mp4",
        "..\\x.mp4",
        "C:/x.mp4",
        "C:\\x.mp4",
        "C:tap_squat.mp4",
        "/tmp/x.mp4",
        "sub/an.mp4",
        "ghi_chu.txt",
        "khong_co.mp4",
    ):
        with pytest.raises(ValueError):
            kiem_tra_ten_video(ten_xau, thu_muc)


def test_lan_ips_khong_chua_loopback_hoac_apipa():
    """``lan_ips`` chỉ trả IPv4 LAN hợp lệ (không 127.*, không 169.254.*)."""
    ips = lan_ips()
    assert isinstance(ips, list)
    for ip in ips:
        assert not ip.startswith(("127.", "169.254."))


# ----------------------------------------------------------- integration ---


def test_web_day_du_video_sse_mjpeg_va_409(tmp_path):
    """Kiểm luồng đầy đủ với uvicorn thật: /, /api/video, /api/bat_dau, 400, 409, /luong.mjpg, /su_kien."""
    thu_video = tmp_path / "thu_video"
    thu_phien = tmp_path / "thu_phien"
    thu_video.mkdir()
    _tao_video_gia(thu_video / "b_clip.mp4", so_khung=100, fps=25.0)
    (thu_video / "khong_phai_video.txt").write_text("bo qua", encoding="utf-8")
    con = thu_video / "thu_muc_con"
    con.mkdir()
    _tao_video_gia(con / "a_con.mp4", so_khung=25, fps=25.0)

    app = tao_app(
        tao_dong_co=lambda: DongCoGia(bai_tap="squat", chu_ky_s=1.0),
        thu_muc_video=thu_video,
        thu_muc_phien=thu_phien,
    )
    base, dung = _chay_server(app)
    try:
        # 1. GET / và tài nguyên tĩnh offline
        with urllib.request.urlopen(f"{base}/", timeout=5.0) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "FitCoach" in html
            assert "http://" not in html and "https://" not in html  # không dùng CDN ngoài
        for tep_tinh in ("style.css", "app.js"):
            with urllib.request.urlopen(f"{base}/static/{tep_tinh}", timeout=5.0) as r_tinh:
                assert r_tinh.status == 200
                noi_dung_tinh = r_tinh.read().decode("utf-8")
                assert "http://" not in noi_dung_tinh and "https://" not in noi_dung_tinh

        # 2. GET /luong.mjpg khi chưa bắt đầu → có ít nhất 1 khung JPEG chờ hợp lệ
        jpg_cho = _doc_phan_mjpeg_dau_tien(f"{base}/luong.mjpg", timeout=5.0)
        assert jpg_cho.startswith(b"\xff\xd8") and jpg_cho.endswith(b"\xff\xd9")
        anh_cho = cv2.imdecode(np.frombuffer(jpg_cho, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert anh_cho is not None and anh_cho.shape[0] > 100 and (anh_cho > 40).any()

        # 3. GET /api/video chỉ liệt kê file video trực tiếp trong thư mục
        st, ds = _http_json(f"{base}/api/video")
        assert st == 200
        assert [v["ten"] for v in ds["video"]] == ["b_clip.mp4"]
        assert ds["video"][0]["kich_thuoc_mb"] >= 0

        # 4. POST /api/bat_dau với tên xấu → 400
        for ten_sai in ("../x.mp4", "C:/x.mp4", "khong_co.mp4"):
            st_sai, body_sai = _http_json(
                f"{base}/api/bat_dau",
                method="POST",
                payload={"nguon": "video", "ten": ten_sai},
            )
            assert st_sai == 400
            assert "detail" in body_sai

        # 5. Bắt đầu phiên thật trên video 4 s / 25 fps với DongCoGia(chu_ky_s=1)
        # Mở 2 client SSE song song để xác minh mỗi client có hàng đợi riêng, không mất rep.
        su_kien_ket_qua: list[tuple[str, dict]] = []
        su_kien_khach_2: list[tuple[str, dict]] = []
        loi_sse: list[BaseException] = []

        def _nghe_sse(dich: list[tuple[str, dict]]):
            try:
                dich.extend(
                    _doc_sse_den_su_kien(f"{base}/su_kien", ("tong_ket",), timeout=15.0)
                )
            except BaseException as exc:  # pragma: no cover - chỉ bắt khi lỗi
                loi_sse.append(exc)

        luong_sse = threading.Thread(target=_nghe_sse, args=(su_kien_ket_qua,), daemon=True)
        luong_sse_2 = threading.Thread(target=_nghe_sse, args=(su_kien_khach_2,), daemon=True)
        luong_sse.start()
        luong_sse_2.start()
        time.sleep(0.15)  # bảo đảm cả 2 client SSE đã đăng ký hàng đợi trước khi bắt đầu

        st_bd, _ = _http_json(
            f"{base}/api/bat_dau",
            method="POST",
            payload={"nguon": "video", "ten": "b_clip.mp4"},
        )
        assert st_bd == 200

        # 6. Bắt đầu lần hai khi đang chạy → 409
        st_409, _ = _http_json(
            f"{base}/api/bat_dau",
            method="POST",
            payload={"nguon": "video", "ten": "b_clip.mp4"},
        )
        assert st_409 == 409

        # 7. Đọc MJPEG khi đang chạy → JPEG hợp lệ
        jpg_chay = _doc_phan_mjpeg_dau_tien(f"{base}/luong.mjpg", timeout=5.0)
        assert jpg_chay.startswith(b"\xff\xd8")

        # 8. Trạng thái JSON hiện tại
        st_tt, trang_thai = _http_json(f"{base}/api/trang_thai")
        assert st_tt == 200
        assert "dang_chay" in trang_thai

        luong_sse.join(timeout=15.0)
        luong_sse_2.join(timeout=15.0)
        assert not loi_sse, f"Lỗi khi đọc SSE: {loi_sse[0]}"
        assert su_kien_ket_qua and su_kien_khach_2, "Thiếu sự kiện SSE ở một trong hai client"

        loai_cuoi, tong_ket = su_kien_ket_qua[-1]
        assert loai_cuoi == "tong_ket"
        cac_trang_thai = [d for loai, d in su_kien_ket_qua if loai == "trang_thai"]
        cac_rep = [d for loai, d in su_kien_ket_qua if loai == "rep"]
        cac_rep_2 = [d for loai, d in su_kien_khach_2 if loai == "rep"]

        assert len(cac_trang_thai) >= 1
        assert {
            "t", "bai_tap", "ten_bai_vi", "xac_suat", "so_rep", "fps_xu_ly", "ms", "co_nguoi"
        }.issubset(cac_trang_thai[0])

        # 100 khung / 25 fps = t cuối 3,96 s → DongCoGia(chu_ky_s=1) chốt đúng 3 rep (t=1, 2, 3)
        assert tong_ket["so_khung"] == 100
        assert tong_ket["tong_rep"] == {"squat": 3}
        assert len(cac_rep) == 3
        assert cac_rep_2 == cac_rep
        assert [r["so_thu_tu"] for r in cac_rep] == [1, 2, 3]
        assert [r["diem"] for r in cac_rep] == [100, 72, 40]
        assert all("nhan_xet" in r and "bai_tap" in r for r in cac_rep)

        # File JSON phiên được lưu trong thu_muc_phien
        cac_json = list(thu_phien.glob("phien_*.json"))
        assert len(cac_json) == 1
        du_lieu_json = json.loads(cac_json[0].read_text(encoding="utf-8"))
        assert du_lieu_json["so_khung"] == 100
        assert du_lieu_json["tong_rep"] == {"squat": 3}
    finally:
        dung()


def test_web_dat_lai_dung_va_loi_nguon(tmp_path, monkeypatch):
    """Kiểm chứng /api/dat_lai, /api/dung và sự kiện ``loi`` khi nguồn hỏng."""
    thu_video = tmp_path / "vids"
    thu_phien = tmp_path / "phien"
    _tao_video_gia(thu_video / "dai.mp4", so_khung=200, fps=25.0)  # 8 s

    class _DongCoKiemDatLai(DongCoGia):
        """Ghi nhận số lần dat_lai() và đặt mốc rep tiếp theo từ khung sau khi đặt lại."""

        def __init__(self):
            self.so_lan_dat_lai = 0
            self._vua_dat_lai = False
            super().__init__(bai_tap="squat", chu_ky_s=0.4)

        def dat_lai(self) -> None:
            self.so_lan_dat_lai += 1
            self._vua_dat_lai = True
            super().dat_lai()

        def xu_ly(self, frame_bgr: np.ndarray, t: float):
            if self._vua_dat_lai:
                self._t_rep_truoc = t
                self._vua_dat_lai = False
            return super().xu_ly(frame_bgr, t)

    dong_co = _DongCoKiemDatLai()
    app = tao_app(
        tao_dong_co=lambda: dong_co,
        thu_muc_video=thu_video,
        thu_muc_phien=thu_phien,
    )
    base, dung = _chay_server(app)
    try:
        su_kien: list[tuple[str, dict]] = []
        luong_sse = threading.Thread(
            target=lambda: su_kien.extend(_doc_sse_den_su_kien(f"{base}/su_kien", ("tong_ket",), timeout=10.0)),
            daemon=True,
        )
        luong_sse.start()
        time.sleep(0.1)

        st, _ = _http_json(f"{base}/api/bat_dau", method="POST", payload={"nguon": "video", "ten": "dai.mp4"})
        assert st == 200

        # Đợi tới khi chắc chắn có ít nhất 1 rep trước khi đặt lại.
        han = time.monotonic() + 3.0
        while time.monotonic() < han:
            _, tt_truoc = _http_json(f"{base}/api/trang_thai")
            if tt_truoc["cac_rep"]:
                break
            time.sleep(0.05)
        assert len(tt_truoc["cac_rep"]) >= 1

        st_dl, _ = _http_json(f"{base}/api/dat_lai", method="POST", payload={})
        assert st_dl == 200
        assert dong_co.so_lan_dat_lai >= 2  # 1 lần lúc bắt đầu + 1 lần khi /api/dat_lai
        st_tt, tt = _http_json(f"{base}/api/trang_thai")
        assert st_tt == 200
        assert tt["cac_rep"] == []

        st_dung, _ = _http_json(f"{base}/api/dung", method="POST", payload={})
        assert st_dung == 200
        luong_sse.join(timeout=5.0)
        assert any(loai == "tong_ket" for loai, _ in su_kien)

        # Kiểm tra sự kiện ``loi`` khi webcam không mở được
        class _CapHong:
            def isOpened(self):
                return False

            def release(self):
                pass

        monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **kw: _CapHong())
        su_kien_loi: list[tuple[str, dict]] = []
        luong_loi = threading.Thread(
            target=lambda: su_kien_loi.extend(_doc_sse_den_su_kien(f"{base}/su_kien", ("loi",), timeout=5.0)),
            daemon=True,
        )
        luong_loi.start()
        time.sleep(0.1)
        st_wc, _ = _http_json(f"{base}/api/bat_dau", method="POST", payload={"nguon": "webcam", "chi_so": 9})
        assert st_wc == 200
        luong_loi.join(timeout=5.0)
        cac_loi = [d for loai, d in su_kien_loi if loai == "loi"]
        assert len(cac_loi) == 1
        assert "webcam" in cac_loi[0]["thong_bao"].lower()
    finally:
        dung()


def test_chay_web_loi_nap_dong_co_that(monkeypatch, capsys):
    """``chay_web.py --dong-co that`` khi nạp model lỗi → báo tiếng Việt rõ, thoát mã ≠ 0."""
    import sys

    monkeypatch.setitem(sys.modules, "fitcoach.app.dong_co", None)
    ma = chay_web.main(["--dong-co", "that"])
    assert ma != 0
    loi = capsys.readouterr().err
    assert "lõi thật" in loi and "--dong-co gia" in loi


def test_chay_web_huong_dan_lan_0000(capsys, tmp_path):
    """Khi ``--host 0.0.0.0``, in URL LAN và nhắc chỉ dùng trong Wi-Fi tin cậy."""
    chay_web.in_huong_dan_ket_noi("0.0.0.0", 8080, tmp_path, tmp_path)
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8080" in out
    assert "Wi-Fi tin cậy" in out
    assert "không có đăng nhập" in out


def test_video_ten_unicode_chay_an_toan(tmp_path):
    """Video có dấu tiếng Việt trong thư mục kiểm được và đọc đủ mọi khung."""
    thu_video = tmp_path / "thư mục video"
    thu_phien = tmp_path / "thư mục phiên"
    ten_unicode = "Buổi tập squat mẫu.mp4"
    _tao_video_gia(thu_video / ten_unicode, so_khung=30, fps=30.0)

    assert kiem_tra_ten_video(ten_unicode, thu_video).name == ten_unicode

    app = tao_app(
        tao_dong_co=lambda: DongCoGia(bai_tap="squat", chu_ky_s=0.5),
        thu_muc_video=thu_video,
        thu_muc_phien=thu_phien,
    )
    base, dung = _chay_server(app)
    try:
        st_ds, ds = _http_json(f"{base}/api/video")
        assert st_ds == 200
        assert [v["ten"] for v in ds["video"]] == [ten_unicode]

        su_kien: list[tuple[str, dict]] = []
        luong = threading.Thread(
            target=lambda: su_kien.extend(_doc_sse_den_su_kien(f"{base}/su_kien", ("tong_ket",), timeout=8.0)),
            daemon=True,
        )
        luong.start()
        time.sleep(0.1)
        st_bd, _ = _http_json(
            f"{base}/api/bat_dau",
            method="POST",
            payload={"nguon": "video", "ten": ten_unicode},
        )
        assert st_bd == 200
        luong.join(timeout=8.0)
        assert su_kien and su_kien[-1][0] == "tong_ket"
        assert su_kien[-1][1]["so_khung"] == 30
    finally:
        dung()


def test_video_bi_an_plank():
    """Video tự quay đã xử lý tên '<mã>_<bài>_<gốc>.mp4': plank không có trong app → ẩn."""
    from fitcoach.web.may_chu import video_bi_an

    assert video_bi_an("01_plank_1795797236494_2077.mp4")
    assert video_bi_an("10a_PLANK_x.mp4")
    assert not video_bi_an("04a_pushup_1795797236795_2077.mp4")
    assert not video_bi_an("b_clip.mp4")
    assert not video_bi_an("planking_tips.mp4")  # chỉ ẩn khi đúng token bài
