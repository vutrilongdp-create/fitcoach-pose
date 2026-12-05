"""Test tiện ích đọc video/ảnh an toàn Unicode (D06).

Dữ liệu giả lập nhỏ: video MJPG .avi (30 fps, 45 khung) và ảnh PNG/JPEG tạo
tạm trong ``tmp_path`` — thư mục/tên file chứa dấu tiếng Việt để kiểm tra
đường dẫn Unicode.

Nén MJPG/JPEG mất dữ liệu (sai số đo được ~±3, xem ``test_sai_so_nen_mjpg_
trong_dung_sai`` và báo cáo D06), nên mỗi khung video mã hoá index thành
HAI vùng độ sáng (nửa trái/nửa phải) có bước 19/64 — lớn hơn nhiều lần sai
số nén — để giải mã lại được index đúng. Bằng chứng "mọi cặp index phân
biệt được" nằm ở ``test_ma_hoa_khung_phan_biet_moi_index`` (kiểm tra vét
cạn tất cả các cặp, không phụ thuộc lưới mod 256 có wrap như phiên bản cũ).
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import fitcoach.video.io as io_module
from fitcoach.video.io import (
    Frame,
    iter_frames,
    iter_image_dir,
    read_image,
    resample_indices,
    video_info,
    write_image,
)

FPS = 30
SO_KHUNG = 45
RONG, CAO = 320, 240

# Mã hoá index vào khung: dung sai kiểm tra ±8 (gấp ~2.7 lần sai số nén đo được
# ±3); bước mã hoá 19/64 > 2×8 ⇒ một khung đặt NHẦM chỗ (sai số giải mã ≤ 8 +
# ngưỡng kiểm tra 8 = 16) luôn bị phát hiện vì ít nhất một vùng lệch > 16.
KHOI = 13
BUOC_TRAI, BUOC_PHAI = 19, 64
DUNG_SAI_NEN = 8


def _gia_tri_trai(i: int) -> int:
    """Độ sáng vùng trái mã hoá ``i % KHOI``."""
    return (i % KHOI) * BUOC_TRAI + 2


def _gia_tri_phai(i: int) -> int:
    """Độ sáng vùng phải mã hoá ``i // KHOI``."""
    return (i // KHOI) * BUOC_PHAI + 2


def _ma_hoa_khung(i: int) -> np.ndarray:
    """Khung giả mã hoá index i: nửa trái và nửa phải là hai "chữ số" độ sáng."""
    anh = np.empty((CAO, RONG, 3), dtype=np.uint8)
    anh[:, : RONG // 2] = _gia_tri_trai(i)
    anh[:, RONG // 2 :] = _gia_tri_phai(i)
    return anh


def _giai_ma_index(anh: np.ndarray) -> int:
    """Giải mã index từ khung (nội suy về mức gần nhất trong lưới mã hoá)."""
    trai = float(anh[:, : RONG // 2].mean()) - 2
    phai = float(anh[:, RONG // 2 :].mean()) - 2
    return KHOI * round(phai / BUOC_PHAI) + round(trai / BUOC_TRAI)


def _kiem_tra_noi_dung(f: Frame) -> None:
    """Khung f giải mã lại phải ra đúng index của nó (chịu được nén MJPG)."""
    assert _giai_ma_index(f.image) == f.index


def _tao_video(duong_dan: Path, so_khung: int = SO_KHUNG, fps: float = FPS) -> None:
    """Tạo video giả MJPG .avi với khung index i được mã hoá bằng _ma_hoa_khung(i)."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(duong_dan), fourcc, fps, (RONG, CAO))
    assert writer.isOpened(), f"Không tạo được VideoWriter: {duong_dan}"
    for i in range(so_khung):
        writer.write(_ma_hoa_khung(i))
    writer.release()


# ------------------------------------------------ bằng chứng mã hoá index ----


def test_ma_hoa_khung_phan_biet_moi_index():
    """Vét cạn mọi cặp index: tách biệt > 2×dung sai ở ít nhất một vùng.

    Khung j đặt nhầm vào vị trí i chỉ thoát kiểm tra khi CẢ hai vùng cùng lệch
    ≤ 16 (8 sai số giải mã + 8 ngưỡng kiểm tra) — test này bảo đảm không tồn
    tại cặp nào như vậy, nên `_kiem_tra_noi_dung` phát hiện MỌI nhầm khung.
    """
    for i in range(SO_KHUNG):
        for j in range(i + 1, SO_KHUNG):
            trai_le = abs(_gia_tri_trai(i) - _gia_tri_trai(j))
            phai_le = abs(_gia_tri_phai(i) - _gia_tri_phai(j))
            assert max(trai_le, phai_le) > 2 * DUNG_SAI_NEN, (i, j, trai_le, phai_le)


def test_giai_ma_index_chua_qua_nen():
    """Khung chưa qua nén: giải mã trả đúng index (mức lưới chính xác)."""
    for i in range(SO_KHUNG):
        assert _giai_ma_index(_ma_hoa_khung(i)) == i


def test_sai_so_nen_mjpg_trong_dung_sai(tmp_path: Path):
    """Đo sai số nén MJPG trên khung phẳng 5/10/100/200 — phải ≤ ±8, in bảng đo.

    Là NGUỒN tái tạo cho các số đo MJPG trong báo cáo D06 (bị checker yêu cầu
    lần giao 2 vì probe cũ đã xoá, không chạy lại được). Chạy lệnh:

        python -X utf8 -m pytest "tests/test_video_io.py::test_sai_so_nen_mjpg_trong_dung_sai" -rP

    pytest in lại bảng B/G/R + sai số max + sai số mean cho từng mức ở phần
    "Captured stdout call" — đúng các đại lượng báo cáo trích dẫn.
    """
    video = tmp_path / "probe_nen.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video), fourcc, FPS, (RONG, CAO))
    assert writer.isOpened()
    cac_muc = (5, 10, 100, 200)
    for v in cac_muc:
        writer.write(np.full((CAO, RONG, 3), v, dtype=np.uint8))
    writer.release()
    cap = cv2.VideoCapture(str(video))
    khung = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        khung.append(f)
    cap.release()
    assert len(khung) == len(cac_muc)
    for f, v in zip(khung, cac_muc):
        sai_so = np.abs(f.astype(int) - v)
        print(
            f"gia tri {v}: B={int(f[0, 0, 0])} G={int(f[0, 0, 1])} R={int(f[0, 0, 2])} "
            f"| sai_so_max_toan_khung={int(sai_so.max())} sai_so_mean={sai_so.mean():.3f}"
        )
        assert int(sai_so.max()) <= DUNG_SAI_NEN, (v, int(sai_so.max()))


# ----------------------------------------------------------- video_info ----


def test_video_info_va_iter_frames_du_khung(tmp_path: Path):
    """Video giả trong thư mục tên có dấu: đọc đủ khung, timestamp đúng công thức."""
    video = tmp_path / "Thư mục có dấu Tiếng Việt" / "clip_co_dau.avi"
    _tao_video(video)

    info = video_info(video)
    assert info["fps"] == pytest.approx(30.0)
    assert info["n_frames"] == SO_KHUNG
    assert info["width"] == RONG
    assert info["height"] == CAO
    assert info["duration_s"] == pytest.approx(SO_KHUNG / FPS)

    khung = list(iter_frames(video))
    assert len(khung) == SO_KHUNG
    assert isinstance(khung[0], Frame)
    for i, f in enumerate(khung):
        assert f.index == i
        assert f.timestamp_ms == pytest.approx(i * 1000.0 / FPS)
    # khung đúng nội dung gốc: giải mã lại ra đúng index (phát hiện mọi nhầm khung)
    for f in khung:
        _kiem_tra_noi_dung(f)
    # dấu thời gian tăng đơn điệu
    ts = [f.timestamp_ms for f in khung]
    assert ts == sorted(ts)


def test_iter_frames_target_fps_15(tmp_path: Path):
    """Lấy mẫu 30 → 15 fps: đúng số khung, đúng index gốc, timestamp đúng."""
    video = tmp_path / "Chuỗi có dấu" / "clip.avi"
    _tao_video(video)

    khung = list(iter_frames(video, target_fps=15))
    chi_so = [f.index for f in khung]
    assert chi_so == list(range(0, SO_KHUNG, 2))  # 0, 2, ..., 44
    assert len(khung) == 23  # ceil(45 * 15 / 30)
    assert chi_so == resample_indices(SO_KHUNG, 30, 15)
    for f in khung:
        assert f.timestamp_ms == pytest.approx(f.index * 1000.0 / FPS)
        _kiem_tra_noi_dung(f)


def test_iter_frames_max_side_giu_ti_le(tmp_path: Path):
    """max_side=100 với ảnh 320x240 → 100x75, giữ tỉ lệ 4:3."""
    video = tmp_path / "Thư mục Việt" / "clip.avi"
    _tao_video(video)

    khung = list(iter_frames(video, max_side=100))
    assert len(khung) == SO_KHUNG
    cao, rong = khung[0].image.shape[:2]
    assert rong == 100 and cao == 75
    for f in khung:
        assert max(f.image.shape[:2]) <= 100


# --------------------------------------- fallback đường dẫn ASCII tạm ----


def test_fallback_copy_ascii_khi_khong_mo_duoc(tmp_path: Path, monkeypatch):
    """VideoCapture lỗi lần đầu → copy sang thư mục ASCII tạm, đọc được, dọn sạch."""
    video = tmp_path / "Tên có dấu" / "clip.avi"
    _tao_video(video)

    lan_goi = {"n": 0}
    duong_duoc_mo: list[str] = []
    thu_muc_tam: list[str] = []
    capture_that = cv2.VideoCapture
    mkdtemp_that = tempfile.mkdtemp

    def capture_gia(duong_dan, *a, **k):
        if lan_goi["n"] == 0:
            lan_goi["n"] += 1

            # giả lập VideoCapture "không mở được" với đường dẫn gốc (Unicode)
            class _CapLoi:
                def isOpened(self):
                    return False

                def release(self):
                    pass

            return _CapLoi()
        duong_duoc_mo.append(str(duong_dan))
        return capture_that(duong_dan, *a, **k)

    def mkdtemp_ghi(*a, **k):
        d = mkdtemp_that(*a, **k)
        thu_muc_tam.append(d)
        return d

    monkeypatch.setattr(cv2, "VideoCapture", capture_gia)
    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp_ghi)

    khung = list(iter_frames(video))
    assert len(khung) == SO_KHUNG  # đọc đủ từ bản sao ASCII
    assert len(duong_duoc_mo) == 1  # chỉ mở lại đúng 1 lần với bản sao
    assert all(ord(c) < 128 for c in duong_duoc_mo[0])  # đường dẫn mở lại thuần ASCII
    assert all(not Path(d).exists() for d in thu_muc_tam)  # đã dọn thư mục tạm
    for f in khung:
        _kiem_tra_noi_dung(f)


def test_thu_muc_tam_ascii_bo_qua_temp_co_dau(tmp_path: Path, monkeypatch):
    """TEMP người dùng có dấu → phải chọn ứng viên ASCII kế tiếp (SystemDrive)."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "Người Dùng"))
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Wi ndows có dấu"))
    monkeypatch.setenv("SystemDrive", str(tmp_path))

    thu = io_module._thu_muc_tam_ascii()
    try:
        assert thu.is_dir()
        assert thu.name.startswith("fitcoach_video_")
        assert str(thu).isascii()  # toàn bộ đường dẫn tạm phải ASCII
        assert thu.is_relative_to(tmp_path)  # rơi về ứng viên ASCII cuối
    finally:
        shutil.rmtree(thu, ignore_errors=True)


def test_thu_muc_tam_ascii_loi_khi_khong_co_ung_vien(tmp_path: Path, monkeypatch):
    """Cả 3 ứng viên đều có dấu → báo lỗi rõ thay vì lặng lẽ dùng đường dẫn Unicode."""
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "Người Dùng"))
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Wi ndows có dấu"))
    monkeypatch.setenv("SystemDrive", "Z:\\Thư mục có dấu")
    with pytest.raises(OSError):
        io_module._thu_muc_tam_ascii()


def test_goc_o_he_thong_tuyet_doi(monkeypatch):
    """SystemDrive dạng 'C:' (thiếu dấu \\) phải cho gốc TUYỆT ĐỐI, không phụ thuộc CWD ổ.

    Phản ví dụ của checker lần giao 2: Path('C:')/'fitcoach_tmp' = 'C:fitcoach_tmp'
    là đường dẫn tương đối theo ổ — nếu thư mục hiện hành của ổ C chứa Unicode
    thì mkdtemp sẽ tạo dưới đường dẫn Unicode. Sửa: nối dấu phân cách gốc.
    """
    monkeypatch.setenv("SystemDrive", "C:")
    assert io_module._goc_o_he_thong() == Path("C:\\")
    assert io_module._goc_o_he_thong().is_absolute()

    monkeypatch.setenv("SystemDrive", "C:\\")  # đã có dấu \ → không đổi
    assert io_module._goc_o_he_thong() == Path("C:\\")

    monkeypatch.setenv("SystemDrive", "C:/")  # dấu / → chuẩn hoá về C:\
    assert io_module._goc_o_he_thong() == Path("C:\\")

    monkeypatch.setenv("SystemDrive", "")  # rỗng → mặc định C:
    assert io_module._goc_o_he_thong() == Path("C:\\")


def test_thu_muc_tam_ascii_khong_phu_thuoc_thu_muc_hien_hanh(tmp_path, monkeypatch):
    """SystemDrive 'C:' + thư mục hiện hành có dấu → thư mục tạm vẫn tuyệt đối ASCII.

    Mô phỏng đúng tình huống checker nêu: CWD của ổ là đường dẫn Unicode; nếu
    code dựng ứng viên cuối dạng tương đối theo ổ, mkdtemp sẽ tạo dưới CWD.
    Gốc ổ được giả lập về tmp_path (ASCII) để không ghi thật vào gốc ổ C.
    """
    thu_cwd = tmp_path / "Thư mục hiện hành có dấu"
    thu_cwd.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "Người Dùng"))
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Wi ndows có dấu"))
    monkeypatch.setattr(io_module, "_goc_o_he_thong", lambda: tmp_path)
    monkeypatch.setenv("SystemDrive", str(tmp_path.drive))  # vd 'C:' — thiếu dấu \

    cwd_cu = os.getcwd()
    os.chdir(thu_cwd)
    try:
        thu = io_module._thu_muc_tam_ascii()
        try:
            assert thu.is_absolute()
            assert str(thu).isascii()
            assert thu.is_relative_to(tmp_path)  # ứng viên cuối (gốc ổ giả lập)
            assert not thu.is_relative_to(thu_cwd)  # KHÔNG rơi vào CWD có dấu
        finally:
            shutil.rmtree(thu, ignore_errors=True)
    finally:
        os.chdir(cwd_cu)


def test_thu_muc_tam_ascii_don_thu_muc_tao_xong_bi_tu_choi(tmp_path, monkeypatch):
    """Thư mục tạm đã tạo mà không ASCII → phải dọn trước khi báo OSError.

    Checker lần giao 2: "hàm từ chối sau khi tạo nhưng không dọn thư mục đó".
    Giả lập bằng mkdtemp trả về đường dẫn Unicode (mô phỏng nhánh lỗi lạ).
    """
    thu_bi_tu_choi = tmp_path / "Người Dùng" / "fitcoach_video_có_dấu"
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path / "Temp ASCII"))
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Wi ndows có dấu"))
    monkeypatch.setenv("SystemDrive", str(tmp_path / "Ổ có dấu"))  # ứng viên 3 bị bỏ qua
    so_lan_goi = {"n": 0}

    def mkdtemp_gia(*a, **k):
        so_lan_goi["n"] += 1
        thu_bi_tu_choi.mkdir(parents=True, exist_ok=True)
        return str(thu_bi_tu_choi)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp_gia)

    with pytest.raises(OSError):
        io_module._thu_muc_tam_ascii()

    assert so_lan_goi["n"] == 1  # chỉ ứng viên 1 tạo được, bị từ chối sau khi tạo
    assert not thu_bi_tu_choi.exists()  # đã dọn thư mục tạo xong bị từ chối


# ------------------------------------------------------- resample_indices ----


def test_resample_indices_30_toi_15():
    chi_so = resample_indices(45, 30, 15)
    assert chi_so == list(range(0, 45, 2))
    assert len(chi_so) == 23
    assert chi_so == sorted(set(chi_so))  # tăng ngặt
    assert all(0 <= j < 45 for j in chi_so)


def test_resample_indices_du_so_khung_cam_ket():
    """Số khung trả về phải đúng ceil(n*dst/src) cả khi tỉ lệ không nguyên, clip ngắn.

    Phản ví dụ của checker (lần giao 1): công thức cũ round(i*src/dst) rồi bỏ
    j >= n khiến (4, 30, 24) trả 3 khung thay vì 4, (2, 30, 20) trả 1 thay vì 2.
    """
    assert resample_indices(4, 30, 24) == [0, 1, 2, 3]
    assert resample_indices(2, 30, 20) == [0, 1]
    for n, src, dst in [
        (1, 30, 15),
        (2, 30, 20),
        (4, 30, 24),
        (5, 30, 29),
        (7, 30, 23),
        (10, 30, 25),
        (45, 30, 15),
        (44, 30, 29),
        (101, 30, 7),
    ]:
        chi_so = resample_indices(n, src, dst)
        k = math.ceil(n * dst / src)
        assert len(chi_so) == k, (n, src, dst, chi_so)
        assert chi_so == sorted(set(chi_so)), (n, src, dst, chi_so)
        assert chi_so[0] == 0 and chi_so[-1] == n - 1, (n, src, dst, chi_so)
        assert all(0 <= j < n for j in chi_so)


def test_resample_indices_cac_truong_hop():
    assert resample_indices(10, 30, 60) == list(range(10))  # dst >= src: giữ nguyên
    assert resample_indices(10, 30, 30) == list(range(10))
    assert resample_indices(0, 30, 15) == []
    assert resample_indices(-3, 30, 15) == []
    with pytest.raises(ValueError):
        resample_indices(10, 0, 15)
    with pytest.raises(ValueError):
        resample_indices(10, 30, -1)


# ------------------------------------------------------- iter_image_dir ----


def test_iter_image_dir_sap_theo_ten_so(tmp_path: Path):
    """Thư mục ảnh tên có dấu: sắp số đúng (1 < 2 < 3 < 10 < 11 < 20), bỏ file lạ."""
    thu = tmp_path / "Chuỗi ảnh có dấu"
    thu.mkdir()
    for i in [1, 2, 10, 11, 3, 20]:
        anh = np.full((40, 50, 3), i * 10, dtype=np.uint8)
        write_image(thu / f"{i}.jpg", anh)
    (thu / "ghi_chu.txt").write_text("không phải ảnh", encoding="utf-8")

    khung = list(iter_image_dir(thu, fps=15))
    assert [f.index for f in khung] == list(range(6))
    # nội dung theo đúng thứ tự tên số: 1, 2, 3, 10, 11, 20 (JPEG nén mất dữ
    # liệu → suy id từ mean về mức gần nhất; id kề nhau cách ≥ 10 > 2×sai số)
    id_suy_doan = [round(f.image.mean() / 10) for f in khung]
    for f, id_ in zip(khung, id_suy_doan):
        assert f.image.mean() == pytest.approx(id_ * 10, abs=6)
    assert id_suy_doan == [1, 2, 3, 10, 11, 20]
    for f in khung:
        assert f.timestamp_ms == pytest.approx(f.index * 1000.0 / 15)


def test_iter_image_dir_thu_muc_rong_va_loi(tmp_path: Path):
    thu_rong = tmp_path / "Thư mục rỗng có dấu"
    thu_rong.mkdir()
    assert list(iter_image_dir(thu_rong, fps=15)) == []
    with pytest.raises(FileNotFoundError):
        list(iter_image_dir(tmp_path / "khong_ton_tai", fps=15))
    with pytest.raises(ValueError):
        list(iter_image_dir(thu_rong, fps=0))


# ------------------------------------------------------ read/write image ----


def test_read_write_image_duong_dan_co_dau(tmp_path: Path):
    thu = tmp_path / "Ảnh có dấu"
    thu.mkdir()
    rng = np.random.default_rng(0)
    anh = rng.integers(0, 255, size=(60, 80, 3), dtype=np.uint8)

    # PNG không mất dữ liệu
    png = thu / "khung_001.png"
    write_image(png, anh)
    assert np.array_equal(read_image(png), anh)

    # JPEG chất lượng 90: cùng kích thước, nội dung gần gốc
    jpg = thu / "khung_002.jpg"
    write_image(jpg, anh, quality=90)
    doc_jpg = read_image(jpg)
    assert doc_jpg.shape == anh.shape
    assert doc_jpg.dtype == np.uint8

    # quality thấp → file nhỏ hơn (ảnh nhiễu ngẫu nhiên có seed)
    write_image(thu / "q10.jpg", anh, quality=10)
    write_image(thu / "q90.jpg", anh, quality=90)
    assert (thu / "q10.jpg").stat().st_size < (thu / "q90.jpg").stat().st_size


def test_read_image_loi(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "Thư mục có dấu" / "khong_ton_tai.png")


def test_video_loi_fps(tmp_path: Path, monkeypatch):
    """fps metadata ≤ 0 → guard THẬT trong _fps_video phải từ chối (ValueError).

    Giữ nguyên `_fps_video` thật, chỉ giả lập cap trả metadata fps = 0 —
    kiểm tra logic từ chối của module, không phải chỉ truyền ngoại lệ.
    """

    class CapMetadataLoi:
        """Cap giả: mở được nhưng metadata fps = 0 (lỗi như một số stream)."""

        def isOpened(self):
            return True

        def release(self):
            pass

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 0.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(SO_KHUNG)
            return 0.0

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: CapMetadataLoi())
    video = tmp_path / "Thư mục có dấu" / "clip_fps_loi.avi"  # không cần file thật

    with pytest.raises(ValueError):
        video_info(video)
    with pytest.raises(ValueError):
        list(iter_frames(video))
    with pytest.raises(ValueError):
        list(iter_frames(video, target_fps=15))
