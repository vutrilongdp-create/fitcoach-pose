"""APP_T05 — học từ app cũ: kiểm tra khung hình/camera, khoá bài trên web, nguồn camera điện thoại.

Không cần dữ liệu thật, không GPU; phần web dùng lõi giả ``DongCoGia`` + uvicorn thật như ``test_web.py``.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from fitcoach.app.giao_tiep import DongCoGia, KetQuaKhung
from fitcoach.app.kiem_tra_camera import (
    BoKiemTraCamera,
    danh_gia_khung,
    goc_truc_than,
    uoc_luong_goc_nhin,
)
from fitcoach.web.may_chu import kiem_tra_url_luong, tao_app
from test_web import _chay_server, _doc_sse_den_su_kien, _http_json, _tao_video_gia

RONG, CAO = 640, 480


def _kps_nguoi(dung: bool = True, chinh_dien: bool = True, conf: float = 0.9) -> np.ndarray:
    """Khung xương COCO-17 giả: đứng (trục dọc) hoặc nằm (trục ngang); chính diện = vai rộng."""
    kps = np.zeros((17, 3), dtype=np.float32)
    nua_vai = 40.0 if chinh_dien else 5.0
    if dung:
        vai_y, hong_y, chan_y, x = 150.0, 250.0, 400.0, 320.0
        kps[5] = (x - nua_vai, vai_y, conf)
        kps[6] = (x + nua_vai, vai_y, conf)
        kps[11] = (x - 20, hong_y, conf)
        kps[12] = (x + 20, hong_y, conf)
        kps[15] = (x - 20, chan_y, conf)
        kps[16] = (x + 20, chan_y, conf)
    else:
        vai_x, hong_x, chan_x, y = 200.0, 300.0, 450.0, 350.0
        kps[5] = (vai_x, y - nua_vai, conf)
        kps[6] = (vai_x, y + nua_vai, conf)
        kps[11] = (hong_x, y - 10, conf)
        kps[12] = (hong_x, y + 10, conf)
        kps[15] = (chan_x, y - 10, conf)
        kps[16] = (chan_x, y + 10, conf)
    return kps


def _kq(t=0.0, box=(200, 100, 440, 430), kps=None, bai_tap="squat", bai_khoa=None) -> KetQuaKhung:
    return KetQuaKhung(
        t=t,
        box=None if box is None else np.asarray(box, dtype=np.float32),
        keypoints=kps,
        bai_tap=bai_tap,
        xac_suat={},
        so_rep={},
        bai_khoa=bai_khoa,
        bai_mo_hinh=bai_tap,
    )


def _ma(ds) -> set[str]:
    return {cb.ma for cb in ds}


# ---------------------------------------------------------------- kiểm tra camera ---


def test_khung_tot_khong_canh_bao():
    kq = _kq(kps=_kps_nguoi(dung=True, chinh_dien=False), bai_tap="squat")
    assert danh_gia_khung(kq, RONG, CAO) == []


def test_khong_nguoi_qua_nho_va_mat_mep():
    assert _ma(danh_gia_khung(_kq(box=None), RONG, CAO)) == {"khong_nguoi"}
    assert "qua_nho" in _ma(danh_gia_khung(_kq(box=(300, 200, 350, 300)), RONG, CAO))
    ma = _ma(danh_gia_khung(_kq(box=(0, 0, 300, CAO)), RONG, CAO))
    assert {"mat_dau", "mat_chan", "sat_mep"} <= ma


def test_sai_huong_theo_bai():
    # Chống đẩy mà thân dựng đứng trong khung → camera nhìn dọc người.
    kq = _kq(kps=_kps_nguoi(dung=True, chinh_dien=False), bai_tap="pushup")
    assert "sai_huong" in _ma(danh_gia_khung(kq, RONG, CAO))
    # Chống đẩy nằm ngang → ổn.
    kq = _kq(kps=_kps_nguoi(dung=False, chinh_dien=False), bai_tap="pushup")
    assert "sai_huong" not in _ma(danh_gia_khung(kq, RONG, CAO))
    # Squat mà thân nằm ngang (video bị xoay) → cảnh báo; bài khoá được ưu tiên hơn nhãn mô hình.
    kq = _kq(kps=_kps_nguoi(dung=False, chinh_dien=False), bai_tap="pushup", bai_khoa="squat")
    assert "sai_huong" in _ma(danh_gia_khung(kq, RONG, CAO))
    # Chưa rõ bài → không đoán hướng.
    kq = _kq(kps=_kps_nguoi(dung=False), bai_tap="chua_ro")
    assert "sai_huong" not in _ma(danh_gia_khung(kq, RONG, CAO))


def test_goc_truc_than_va_goc_nhin():
    assert goc_truc_than(_kps_nguoi(dung=True)) == pytest.approx(0.0, abs=1e-6)
    assert goc_truc_than(_kps_nguoi(dung=False)) == pytest.approx(90.0, abs=1e-6)
    assert goc_truc_than(_kps_nguoi(conf=0.1)) is None
    assert goc_truc_than(None) is None
    assert uoc_luong_goc_nhin(_kps_nguoi(chinh_dien=True)) == "chinh_dien"   # vai 80 / thân 100
    assert uoc_luong_goc_nhin(_kps_nguoi(chinh_dien=False)) == "ngang"       # vai 10 / thân 100
    kps = _kps_nguoi(chinh_dien=True)
    kps[5, 0], kps[6, 0] = 300.0, 340.0                                      # vai 40 / thân 100
    assert uoc_luong_goc_nhin(kps) == "cheo"
    # Squat nhìn chính diện → lời khuyên quay chéo (khó đo góc gối).
    kq = _kq(kps=_kps_nguoi(dung=True, chinh_dien=True), bai_tap="squat")
    assert "goc_nhin" in _ma(danh_gia_khung(kq, RONG, CAO))
    kq = _kq(kps=_kps_nguoi(dung=True, chinh_dien=True), bai_tap="jumpingjack")
    assert "goc_nhin" not in _ma(danh_gia_khung(kq, RONG, CAO))


def test_bo_kiem_tra_lam_muot_va_tat_ngay():
    bo = BoKiemTraCamera(giu_hien_s=1.0)
    assert bo.cap_nhat(_kq(t=0.0, box=None), RONG, CAO) == []          # mới thấy → chưa hiện
    assert bo.cap_nhat(_kq(t=0.6, box=None), RONG, CAO) == []
    assert _ma(bo.cap_nhat(_kq(t=1.0, box=None), RONG, CAO)) == {"khong_nguoi"}
    tot = _kq(t=1.1, kps=_kps_nguoi(dung=True, chinh_dien=False))
    assert bo.cap_nhat(tot, RONG, CAO) == []                           # chỉnh xong → tắt ngay
    assert bo.goc_nhin == "ngang"
    assert bo.cap_nhat(_kq(t=1.2, box=None), RONG, CAO) == []          # mất lại → đếm lại từ đầu
    bo.dat_lai()
    assert bo.goc_nhin is None


# ---------------------------------------------------------------- URL điện thoại ---


def test_kiem_tra_url_luong():
    assert kiem_tra_url_luong(" http://192.168.1.5:8080/video ") == "http://192.168.1.5:8080/video"
    assert kiem_tra_url_luong("rtsp://10.0.0.2:554/h264") == "rtsp://10.0.0.2:554/h264"
    for sai in ("", "   ", "file:///C:/a.mp4", "ftp://x/y", "http://", "http://a b/video", "x" * 600,
                "C:\\video.mp4", "javascript:alert(1)"):
        with pytest.raises(ValueError):
            kiem_tra_url_luong(sai)


# ---------------------------------------------------------------- web: khoá bài ---


def test_web_khoa_bai_ap_dung_khi_dang_chay(tmp_path):
    thu_video = tmp_path / "vids"
    _tao_video_gia(thu_video / "a.mp4", so_khung=150, fps=25.0)  # 6 s
    dong_co = DongCoGia(bai_tap="lunge", chu_ky_s=0.5)
    app = tao_app(tao_dong_co=lambda: dong_co, thu_muc_video=thu_video, thu_muc_phien=tmp_path / "phien")
    base, dung = _chay_server(app)
    try:
        # Sai dữ liệu → 400; khoá khi chưa chạy → lưu lại, trạng thái báo đúng.
        assert _http_json(f"{base}/api/khoa_bai", "POST", {"bai": "plank"})[0] == 400
        assert _http_json(f"{base}/api/khoa_bai", "POST", {})[0] == 400
        st, body = _http_json(f"{base}/api/khoa_bai", "POST", {"bai": "squat"})
        assert st == 200 and body["bai_khoa"] == "squat"
        assert _http_json(f"{base}/api/trang_thai")[1]["bai_khoa"] == "squat"

        su_kien: list[tuple[str, dict]] = []
        luong = threading.Thread(
            target=lambda: su_kien.extend(_doc_sse_den_su_kien(f"{base}/su_kien", ("tong_ket",), timeout=15.0)),
            daemon=True,
        )
        luong.start()
        time.sleep(0.1)
        assert _http_json(f"{base}/api/bat_dau", "POST", {"nguon": "video", "ten": "a.mp4"})[0] == 200

        # Đợi qua 2,5 s video (lõi giả hết "chưa rõ" sau 2 s, đã có rep squat), rồi đổi khoá sang pushup.
        han = time.monotonic() + 8.0
        while time.monotonic() < han:
            tt = _http_json(f"{base}/api/trang_thai")[1]["trang_thai"] or {}
            if tt.get("t", 0.0) >= 2.5:
                break
            time.sleep(0.05)
        assert _http_json(f"{base}/api/khoa_bai", "POST", {"bai": "pushup"})[0] == 200
        luong.join(timeout=15.0)

        cac_rep = [d for loai, d in su_kien if loai == "rep"]
        cac_tt = [d for loai, d in su_kien if loai == "trang_thai"]
        assert cac_rep[0]["bai_tap"] == "squat"                       # khoá áp vào lõi ngay từ đầu phiên
        assert cac_rep[-1]["bai_tap"] == "pushup"                     # đổi khoá áp dụng khi đang chạy
        assert any(tt["bai_khoa"] == "squat" and tt["bai_mo_hinh"] == "lunge" for tt in cac_tt)
        assert all("canh_bao_camera" in tt and "goc_nhin" in tt for tt in cac_tt)
        # Khoá giữ qua phiên (như DongCo.khoa_bai): trạng thái sau phiên vẫn báo pushup.
        assert _http_json(f"{base}/api/trang_thai")[1]["bai_khoa"] == "pushup"
        # Mở khoá.
        assert _http_json(f"{base}/api/khoa_bai", "POST", {"bai": None})[0] == 200
        assert _http_json(f"{base}/api/trang_thai")[1]["bai_khoa"] is None
    finally:
        dung()


def test_web_nguon_url_kiem_tra_va_loi(tmp_path, monkeypatch):
    import cv2

    class _CapHong:
        def isOpened(self):
            return False

        def release(self):
            pass

    goi: list[tuple] = []

    def _gia_video_capture(*a, **kw):
        goi.append(a)
        return _CapHong()

    app = tao_app(tao_dong_co=DongCoGia, thu_muc_video=tmp_path, thu_muc_phien=tmp_path / "phien")
    base, dung = _chay_server(app)
    try:
        monkeypatch.setattr(cv2, "VideoCapture", _gia_video_capture)
        st, body = _http_json(f"{base}/api/kiem_tra_nguon?url=file:///C:/a.mp4")
        assert st == 400 and body["ok"] is False
        st, body = _http_json(f"{base}/api/kiem_tra_nguon?url=http://10.0.0.9:8080/video")
        assert st == 200 and body["ok"] is False and "IP Webcam" in body["loi"]
        # Timeout truyền qua params khi mở (bẫy app cũ), không qua set().
        assert goi[-1][1] == cv2.CAP_FFMPEG and cv2.CAP_PROP_OPEN_TIMEOUT_MSEC in goi[-1][2]

        assert _http_json(f"{base}/api/bat_dau", "POST", {"nguon": "url", "ten": "ftp://x"})[0] == 400
        su_kien: list[tuple[str, dict]] = []
        luong = threading.Thread(
            target=lambda: su_kien.extend(_doc_sse_den_su_kien(f"{base}/su_kien", ("loi",), timeout=5.0)),
            daemon=True,
        )
        luong.start()
        time.sleep(0.1)
        st, _ = _http_json(f"{base}/api/bat_dau", "POST", {"nguon": "url", "ten": "http://10.0.0.9:8080/video"})
        assert st == 200
        luong.join(timeout=5.0)
        cac_loi = [d for loai, d in su_kien if loai == "loi"]
        assert len(cac_loi) == 1 and "điện thoại" in cac_loi[0]["thong_bao"]
    finally:
        dung()
