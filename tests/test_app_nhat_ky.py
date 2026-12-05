"""Kiểm chứng nhật ký phiên + màn tổng kết (APP2_T02).

Không cần model thật: dùng ``DongCoGia``; video giả tạo bằng ``cv2.VideoWriter``.
"""

import json

import cv2
import numpy as np
import pytest

from fitcoach.app.giao_dien import ve_tong_ket
from fitcoach.app.giao_tiep import DongCoGia, KetQuaKhung, SuKienRep
from fitcoach.app.nhat_ky import NhatKyPhien, PHIEN_BAN_NHAT_KY
from fitcoach.video.io import iter_frames
from scripts.app import chay_app

FPS = 25.0  # fps của video giả 10 s trong test chính (theo phiếu)


def _tao_video_gia(duong, so_khung: int, fps: float) -> None:
    bo_ghi = cv2.VideoWriter(
        str(duong), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120),
    )
    try:
        assert bo_ghi.isOpened()
        for i in range(so_khung):
            # Màu xám thay đổi theo khung nhưng luôn trong miền uint8.
            bo_ghi.write(np.full((120, 160, 3), 30 + (i % 180), dtype=np.uint8))
    finally:
        bo_ghi.release()


def _chay_dong_co_gia_qua_video(video, chu_ky_s: float = 2.0) -> dict:
    """Chạy ``DongCoGia`` qua mọi khung video, ghi nhật ký, trả ``tong_ket()``."""
    dong_co = DongCoGia(bai_tap="squat", chu_ky_s=chu_ky_s)
    nhat_ky = NhatKyPhien()
    for khung in iter_frames(video):
        kq = dong_co.xu_ly(khung.image, khung.index / FPS)
        nhat_ky.ghi(kq)
    return nhat_ky.tong_ket()


def test_nhat_ky_10s_25fps(tmp_path):
    """Video giả 10 s, 25 fps (250 khung) qua ``DongCoGia(chu_ky_s=2)``.

    Số rep: lõi giả chốt rep khi ``t − t_rep_truoc ≥ 2``; khung cuối có
    ``t = 249/25 = 9,96 s < 10 s`` nên chốt đúng tại t = 2, 4, 6, 8 → **4 rep**
    (chỉ khi nguồn có khung t ≥ 10 s thì mới thành 5 rep).
    """
    video = tmp_path / "buoi_tap_10s.mp4"
    _tao_video_gia(video, so_khung=250, fps=FPS)

    tk = _chay_dong_co_gia_qua_video(video)

    assert tk["so_khung"] == 250
    assert tk["thoi_luong_s"] == pytest.approx(249 / FPS, abs=1e-6)
    assert tk["tong_rep"] == {"squat": 4}
    assert len(tk["su_kien_rep"]) == 4
    assert tk["su_kien_rep"][0]["so_thu_tu"] == 1
    assert tk["su_kien_rep"][0]["t_ket_thuc"] == pytest.approx(2.0, abs=1e-6)
    # Nhịp trung bình: mỗi rep dài đúng 2 s (khoảng 0→2→4→6→8).
    assert tk["nhip_tb_s_theo_rep"]["squat"] == pytest.approx(2.0, abs=1e-6)
    # Tổng thời gian theo nhãn = thời lượng phiên (sai số ≤ 1 khung = 0,04 s).
    assert sum(tk["thoi_gian_theo_nhan"].values()) == pytest.approx(
        tk["thoi_luong_s"], abs=1 / FPS,
    )
    assert set(tk["thoi_gian_theo_nhan"]) == {"chua_ro", "squat"}
    # DongCoGia luôn thấy người.
    assert tk["ti_le_mat_nguoi"] == 0.0
    # Thời gian theo khâu: đủ 4 khoá của DongCoGia, có trung vị + p90
    # (tang3 của lõi giả là 0 ms mỗi khung → trung vị 0, không phải lỗi).
    assert set(tk["thoi_gian_ms"]) == {"tang12", "tang3", "dem", "tong"}
    for khau in tk["thoi_gian_ms"].values():
        assert khau["trung_vi"] >= 0 and khau["p90"] >= khau["trung_vi"]
    # fps xử lý = 1000 / trung bình "tong" (30,1 ms của DongCoGia).
    assert tk["fps_xu_ly"] == pytest.approx(1000 / 30.1, rel=1e-3)


def test_luu_json_dau_viet_nguyen_van(tmp_path):
    """JSON lưu UTF-8 ``ensure_ascii=False`` — chữ có dấu đọc lại nguyên vẹn."""
    video = tmp_path / "ngan.mp4"
    _tao_video_gia(video, so_khung=60, fps=FPS)  # 2,4 s → rep tại t = 2,0
    dong_co = DongCoGia(bai_tap="squat", chu_ky_s=2.0)
    nhat_ky = NhatKyPhien()
    for khung in iter_frames(video):
        nhat_ky.ghi(dong_co.xu_ly(khung.image, khung.index / FPS))

    file_json = tmp_path / "nhat ky" / "Nhật ký phiên.json"
    nhat_ky.luu_json(file_json)

    noi_dung_tho = file_json.read_text(encoding="utf-8")
    assert "Nhật ký phiên tập FitCoach" in noi_dung_tho  # có dấu nguyên vẹn, không \\u
    with file_json.open(encoding="utf-8") as tep:
        du = json.load(tep)
    assert du["ten_app"] == "Nhật ký phiên tập FitCoach"
    assert du["so_khung"] == 60
    assert du["tong_rep"] == {"squat": 1}
    assert len(du["giao_keo"]["sha256_8"]) == 8
    assert "tao_luc" in du and "T" in du["tao_luc"]
    assert du["su_kien_rep"][0] == {
        "bai_tap": "squat", "so_thu_tu": 1, "t_bat_dau": 0.0, "t_ket_thuc": pytest.approx(2.0),
        # trường chấm form (giao kèo 30/11) — DongCoGia cho rep 1 điểm 100, không lỗi
        "diem": 100, "nhan_xet": [], "chi_so": {"goc_min": 90.0},
        "bao_phu": None,  # APP_T08 — DongCoGia không tính độ bao phủ
    }


def test_ve_tong_ket_phien_rong_va_co_du_lieu():
    """``ve_tong_ket`` không lỗi khi phiên rỗng (0 khung) và khi có dữ liệu."""
    tk_rong = NhatKyPhien().tong_ket()
    assert tk_rong["so_khung"] == 0 and tk_rong["thoi_luong_s"] == 0.0
    anh = ve_tong_ket((320, 240), tk_rong)
    assert anh.shape == (240, 320, 3) and anh.dtype == np.uint8

    tk_day = {
        "so_khung": 250,
        "thoi_luong_s": 9.96,
        "thoi_gian_theo_nhan": {"squat": 8.0, "chua_ro": 1.96},
        "su_kien_rep": [{"bai_tap": "squat", "so_thu_tu": 1, "t_bat_dau": 0.0, "t_ket_thuc": 2.0}] * 4,
        "tong_rep": {"squat": 4},
        "nhip_tb_s_theo_rep": {"squat": 2.0},
        "ti_le_mat_nguoi": 0.02,
        "thoi_gian_ms": {"tang12": {"trung_vi": 30.0, "p90": 30.1}},
        "fps_xu_ly": 33.2,
    }
    anh_day = ve_tong_ket((480, 360), tk_day)
    assert anh_day.shape == (360, 480, 3) and anh_day.dtype == np.uint8


def test_chay_app_nhat_ky_va_noi_tong_ket(tmp_path, capsys):
    """``chay_app --nhat-ky --ghi --khong-hien``: JSON đủ số khung; video nối thêm ~3 s tổng kết."""
    video = tmp_path / "clip_50.mp4"
    _tao_video_gia(video, so_khung=50, fps=20.0)  # 2,5 s → rep tại t = 2,0
    file_json = tmp_path / "phien.json"
    file_ra = tmp_path / "ra" / "phien_da_ve.mp4"

    ma = chay_app.main([
        "--video", str(video),
        "--dong-co", "gia", "--bai-gia", "squat",
        "--khong-hien", "--ghi", str(file_ra), "--nhat-ky", str(file_json),
    ])

    assert ma == 0
    with file_json.open(encoding="utf-8") as tep:
        du = json.load(tep)
    assert du["so_khung"] == 50
    assert du["tong_rep"] == {"squat": 1}

    # Video ra: 50 khung nguồn + 3 s × 20 fps = 60 khung màn tổng kết → 110.
    khung_ra = list(iter_frames(file_ra))
    assert len(khung_ra) == 110

    thong_bao = capsys.readouterr().out
    assert "Nhật ký phiên" in thong_bao and "squat=1" in thong_bao


def test_cham_form_6_rep_13s(tmp_path):
    """Phiếu APP2_T03: video 13 s / 25 fps (325 khung) qua ``DongCoGia(chu_ky_s=2)``.

    Rep chốt tại t = 2, 4, 6, 8, 10, 12 s (khung cuối t = 12,96 s < 13 s → đúng
    6 rep) → điểm xoay vòng 100/72/40/100/72/40, trung bình 424/6 = 70,67.
    ``so_lan`` của lỗi đếm theo số REP chứa lỗi: 4 rep có "Chưa xuống đủ sâu"
    (2 rep 72 + 2 rep 40), 2 rep có "Chưa duỗi thẳng hết".
    """
    video = tmp_path / "buoi_tap_13s.mp4"
    _tao_video_gia(video, so_khung=325, fps=FPS)

    tk = _chay_dong_co_gia_qua_video(video)

    assert tk["phien_ban_nhat_ky"] == PHIEN_BAN_NHAT_KY == 2
    assert tk["tong_rep"] == {"squat": 6}
    assert tk["diem_tb_theo_bai"]["squat"] == pytest.approx(70.67, abs=0.01)
    assert tk["so_rep_tot_theo_bai"] == {"squat": 2}
    assert tk["so_rep_chua_cham_theo_bai"] == {"squat": 0}
    loi = tk["loi_hay_gap_theo_bai"]["squat"]
    assert loi[0] == ["Chưa xuống đủ sâu", 4]  # đứng đầu, đúng số lần theo phiếu
    assert loi[1] == ["Chưa duỗi thẳng hết", 2]
    assert len(loi) <= 3


def test_rep_chua_cham_khong_vao_diem_tb():
    """Rep ``diem=None``: bỏ khỏi diem_tb/so_rep_tot, đếm vào so_rep_chua_cham; không có lỗi nào."""
    nhat_ky = NhatKyPhien()
    for i in range(3):
        nhat_ky.ghi(KetQuaKhung(
            t=float(i), box=None, keypoints=None, bai_tap="squat",
            xac_suat={}, so_rep={"squat": i + 1},
            rep_moi=[SuKienRep("squat", i + 1, float(i), float(i) + 1)],  # diem mặc định None
        ))
    tk = nhat_ky.tong_ket()
    assert "squat" not in tk["diem_tb_theo_bai"]  # chưa có rep chấm → không có khoá
    assert tk["so_rep_tot_theo_bai"] == {"squat": 0}
    assert tk["so_rep_chua_cham_theo_bai"] == {"squat": 3}
    assert tk["loi_hay_gap_theo_bai"] == {}  # nhan_xet rỗng → không mục lỗi nào
    # Màn tổng kết với dữ liệu này không lỗi (kể cả màn hẹp 320 px).
    assert ve_tong_ket((640, 480), tk).shape == (480, 640, 3)
    assert ve_tong_ket((320, 240), tk).shape == (240, 320, 3)
