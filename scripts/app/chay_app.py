"""Chạy app FitCoach: video/webcam → lõi → giao diện, hiển thị / ghi / tóm tắt.

Giao diện (``fitcoach.app.giao_dien``) và lõi chỉ trao đổi qua ``KetQuaKhung``
(giao kèo ``fitcoach.app.giao_tiep``). Mặc định dùng lõi thật
``fitcoach.app.dong_co.DongCoApp`` (phiên APP1); module chưa có → báo lỗi rõ
ràng bằng tiếng Việt. Phát triển/test dùng ``--dong-co gia`` (``DongCoGia``).

Ví dụ:
    python -X utf8 scripts/app/chay_app.py --video clip.mp4 --khong-hien --ghi out.mp4
    python -X utf8 scripts/app/chay_app.py --webcam 0 --dong-co gia

Phím (khi có cửa sổ): ``q``/Esc thoát · ``space`` tạm dừng/tiếp tục · ``r`` đặt lại phiên ·
``1``–``4`` khoá bài squat/pushup/lunge/jumpingjack · ``0`` mở khoá (APP1_T04 — khi khoá,
đếm + chấm luôn theo bài đã khoá, tầng 3 vẫn chạy để cảnh báo lệch).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.app.giao_dien import BoVe, ve_tong_ket
from fitcoach.app.giao_tiep import DongCo, DongCoGia
from fitcoach.app.nhat_ky import NhatKyPhien
from fitcoach.video.io import _thu_muc_tam_ascii, iter_frames, video_info

# Vòng chờ phím khi tạm dừng (ms) — nhịp vẽ lại cửa sổ để thấy phím mới.
_MS_CHO_PHOI = 30
# Fps ghi video khi nguồn không cho fps (webcam một số backend trả 0).
_FPS_GHI_MAC_DINH = 25.0
# Trọng số trung bình trôi cho fps hiển thị (mượt, phản ứng chậm hơn ~10 khung).
_TRONG_SO_EMA = 0.1
# Độ dài đoạn màn tổng kết nối vào cuối video ra (--ghi), giây.
_THOI_GIAN_TONG_KET_S = 3.0
# Phím khoá bài (APP1_T04): 1–4 → bài; 0 → mở khoá (xử lý trong _xu_ly_phim).
_PHIM_KHOA_BAI = {
    ord("1"): "squat",
    ord("2"): "pushup",
    ord("3"): "lunge",
    ord("4"): "jumpingjack",
}


def _tao_bo_doc() -> argparse.ArgumentParser:
    bo_doc = argparse.ArgumentParser(
        description="Chạy app FitCoach (video hoặc webcam) với lõi thật hoặc lõi giả.",
    )
    nguon = bo_doc.add_mutually_exclusive_group(required=True)
    nguon.add_argument("--video", type=Path, help="đường dẫn video nguồn (xử lý mọi khung)")
    nguon.add_argument("--webcam", type=int, metavar="CHỈ_SỐ", help="chỉ số webcam (lấy khung mới nhất)")
    bo_doc.add_argument(
        "--dong-co", choices=("gia", "that"), default="that",
        help="lõi giả (DongCoGia, để phát triển/test) hay lõi thật (APP1), mặc định thật",
    )
    bo_doc.add_argument("--ghi", type=Path, help="ghi khung đã vẽ ra file video (.mp4)")
    bo_doc.add_argument(
        "--khong-hien", action="store_true",
        help="không mở cửa sổ hiển thị (dùng cho test/máy chủ)",
    )
    bo_doc.add_argument(
        "--bai-gia", choices=("squat", "pushup", "lunge", "jumpingjack"), default="squat",
        help="bài tập của lõi giả (chỉ dùng khi --dong-co gia)",
    )
    bo_doc.add_argument(
        "--khoa-bai", choices=("squat", "pushup", "lunge", "jumpingjack"), default=None,
        help="khoá bài ngay từ đầu: đếm + chấm luôn theo bài này bất kể tầng 3 "
             "(không có cờ = tự nhận dạng); phím 1–4 đổi khoá, 0 mở khoá",
    )
    bo_doc.add_argument(
        "--nhat-ky", type=Path, metavar="FILE_JSON",
        help="ghi nhật ký phiên (tổng kết cuối phiên) ra file JSON này",
    )
    return bo_doc


def _tao_dong_co(bo_doc: argparse.ArgumentParser, ten: str, bai_gia: str) -> DongCo:
    """Nạp lõi thật (APP1) hoặc tạo lõi giả; lỗi nạp → thông báo tiếng Việt rõ ràng."""
    if ten == "gia":
        return DongCoGia(bai_tap=bai_gia)
    try:
        from fitcoach.app.dong_co import DongCoApp  # type: ignore[import-not-found]
    except ImportError as loi:
        bo_doc.error(
            "Chưa có lõi thật: không nạp được module 'fitcoach.app.dong_co' "
            f"({loi.__class__.__name__}: {loi}). Lõi này do phiên APP1 viết; "
            "hãy chạy lại với --dong-co gia để dùng lõi giả."
        )
    return DongCoApp()


@contextmanager
def _mo_ghi_video(duong_ra: Path, fps: float, kich_thuoc: tuple[int, int]):
    """Mở bộ ghi ra file tạm đường dẫn ASCII, công bố video sau khi đóng.

    Cách ghi giống ``scripts/pose/chay_video_app.py`` (đường dẫn có dấu tiếng
    Việt không đưa vào OpenCV): ghi file tạm trong thư mục đích nếu tên tạm
    ASCII, ngược lại ghi vào thư mục tạm ASCII rồi chép về đích.
    """
    duong_ra.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".app_", suffix=".mp4", dir=duong_ra.parent, delete=False,
    ) as tep:
        duong_tam = Path(tep.name)
    try:
        duong_ghi = duong_tam
        thu_muc_ascii: Path | None = None
        if not str(duong_tam).isascii():
            thu_muc_ascii = _thu_muc_tam_ascii()
            duong_ghi = thu_muc_ascii / "app.mp4"
        try:
            bo_ghi = cv2.VideoWriter(
                str(duong_ghi), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                (kich_thuoc[0] + kich_thuoc[0] % 2, kich_thuoc[1] + kich_thuoc[1] % 2),
            )
            try:
                if not bo_ghi.isOpened():
                    raise OSError(f"Không mở được bộ ghi video cho {duong_ra}")
                yield bo_ghi
            finally:
                bo_ghi.release()
            if duong_tam != duong_ghi:
                # Hai thư mục có thể khác ổ — chép rồi thay, không đổi tên xuyên ổ.
                shutil.copyfile(duong_ghi, duong_tam)
            if duong_tam.stat().st_size == 0:
                raise OSError(f"Bộ ghi không tạo được dữ liệu video cho {duong_ra}")
            os.replace(duong_tam, duong_ra)
        finally:
            if thu_muc_ascii is not None:
                shutil.rmtree(thu_muc_ascii, ignore_errors=True)
    finally:
        duong_tam.unlink(missing_ok=True)


def _fps_hien_thi_moi(kq_thoi_gian_ms: dict[str, float], fps_hien_thi: float | None) -> float | None:
    """Cập nhật fps hiển thị (trung bình trôi từ ``tong`` ms của khung)."""
    ms_tong = kq_thoi_gian_ms.get("tong", 0.0)
    if ms_tong <= 0:
        return fps_hien_thi
    fps_khung = 1000.0 / ms_tong
    if fps_hien_thi is None:
        return fps_khung
    return fps_hien_thi * (1 - _TRONG_SO_EMA) + fps_khung * _TRONG_SO_EMA


class _PhienChay:
    """Trạng thái một lượt chạy: đếm khung, thời lượng, rep theo bài, fps xử lý, nhật ký."""

    def __init__(self) -> None:
        self.so_khung = 0
        self.t_cuoi = 0.0
        self.tong_ms_xu_ly = 0.0
        self.tong_rep: dict[str, int] = {}
        self.fps_hien_thi: float | None = None
        self.nhat_ky = NhatKyPhien()
        self.kich_thuoc_khung: tuple[int, int] | None = None  # (rong, cao) của khung

    def ghi_nhan_khung(self, kq, ms_xu_ly: float, khung_anh) -> None:
        self.so_khung += 1
        self.t_cuoi = kq.t
        self.tong_ms_xu_ly += ms_xu_ly
        for sk in kq.rep_moi:
            self.tong_rep[sk.bai_tap] = self.tong_rep.get(sk.bai_tap, 0) + 1
        self.fps_hien_thi = _fps_hien_thi_moi(kq.thoi_gian_ms, self.fps_hien_thi)
        self.nhat_ky.ghi(kq)
        cao, rong = khung_anh.shape[:2]
        self.kich_thuoc_khung = (rong, cao)

    @property
    def fps_xu_ly_tb(self) -> float:
        if self.tong_ms_xu_ly <= 0:
            return 0.0
        return self.so_khung * 1000.0 / self.tong_ms_xu_ly

    def in_tom_tat(self) -> None:
        print("=== Tóm tắt phiên ===")
        print(f"Số khung đã xử lý: {self.so_khung}")
        print(f"Thời lượng phiên: {_so_thap_phan(self.t_cuoi)} s")
        print(f"Fps xử lý trung bình: {_so_thap_phan(self.fps_xu_ly_tb, 2)} (không tính thời gian hiển thị)")
        if self.tong_rep:
            chuoi = ", ".join(f"{bai}={so}" for bai, so in sorted(self.tong_rep.items()))
            print(f"Tổng rep: {chuoi}")
        else:
            print("Tổng rep: chưa có rep nào")


def _so_thap_phan(x: float, chu_so: int = 1) -> str:
    return f"{x:.{chu_so}f}".replace(".", ",")


def _xu_ly_phim(phim: int, dong_co: DongCo, bo_ve: BoVe) -> bool:
    """Xử lý phím điều khiển chung; trả True nếu muốn thoát.

    ``q``/Esc → thoát · ``r`` → đặt lại phiên (lõi + hiệu ứng vẽ) ·
    ``1``–``4`` → khoá bài squat/pushup/lunge/jumpingjack · ``0`` → mở khoá ·
    ``space`` được xử lý ở vòng gọi (cần vòng chờ riêng).
    """
    if phim in (ord("q"), 27):
        return True
    if phim == ord("r"):
        dong_co.dat_lai()
        bo_ve.dat_lai()
    if phim in _PHIM_KHOA_BAI:
        dong_co.khoa_bai(_PHIM_KHOA_BAI[phim])
    if phim == ord("0"):
        dong_co.khoa_bai(None)
    return False


def _cho_phoi_tam_dung(dong_co: DongCo, bo_ve: BoVe) -> tuple[bool, float | None]:
    """Vòng chờ khi đang tạm dừng (space). Trả (thoát?, chênh lệch đồng hồ)."""
    bat_dau = time.monotonic()
    while True:
        phim = cv2.waitKey(_MS_CHO_PHOI) & 0xFF
        if phim == 32:  # space lần nữa → tiếp tục
            return False, time.monotonic() - bat_dau
        if _xu_ly_phim(phim, dong_co, bo_ve):
            return True, None


class _MoGhiLua:
    """Mở bộ ghi ở khung đầu tiên (biết kích thước), đóng khi kết thúc bằng ExitStack."""

    def __init__(self, duong_ra: Path, fps: float, ngan_xep: ExitStack) -> None:
        self._duong_ra = duong_ra
        self._fps = fps
        self._ngan_xep = ngan_xep
        self._mo_ra: cv2.VideoWriter | None = None

    def ket_noi(self, hinh_anh) -> cv2.VideoWriter:
        if self._mo_ra is None:
            cao, rong = hinh_anh.shape[:2]
            self._mo_ra = self._ngan_xep.enter_context(
                _mo_ghi_video(self._duong_ra, self._fps, (rong, cao)),
            )
        return self._mo_ra


def _ghi_man_tong_ket(bo_ghi_mo: _MoGhiLua, anh_mau, nhat_ky: NhatKyPhien, fps: float) -> None:
    """Nối ~3 s màn tổng kết (ảnh tĩnh, cùng kích thước khung nguồn) vào cuối video ra."""
    cao, rong = anh_mau.shape[:2]
    bo_ghi = bo_ghi_mo.ket_noi(anh_mau)
    man = ve_tong_ket((rong, cao), nhat_ky.tong_ket())
    for _ in range(int(round(_THOI_GIAN_TONG_KET_S * fps))):
        bo_ghi.write(man)


def _chay_video(video: Path, dong_co: DongCo, bo_ve: BoVe, args) -> _PhienChay:
    """Chạy trên file video: t = chỉ số khung / fps, xử lý MỌI khung."""
    fps = video_info(video)["fps"]
    phien = _PhienChay()
    with ExitStack() as ngan_xep:
        bo_ghi_mo = _MoGhiLua(Path(args.ghi), fps, ngan_xep) if args.ghi is not None else None
        thoat = False
        for khung in iter_frames(video):
            bat_dau = time.perf_counter()
            kq = dong_co.xu_ly(khung.image, khung.index / fps)
            anh = bo_ve.ve_khung(khung.image, kq, phien.fps_hien_thi)
            phien.ghi_nhan_khung(kq, (time.perf_counter() - bat_dau) * 1000, khung.image)
            if bo_ghi_mo is not None:
                bo_ghi_mo.ket_noi(anh).write(anh)
            if not args.khong_hien:
                cv2.imshow("FitCoach", anh)
                phim = cv2.waitKey(max(1, int(1000 / fps))) & 0xFF
                if phim == 32:
                    thoat, _ = _cho_phoi_tam_dung(dong_co, bo_ve)
                elif _xu_ly_phim(phim, dong_co, bo_ve):
                    thoat = True
            if thoat:
                break
        if bo_ghi_mo is not None and phien.so_khung > 0:
            _ghi_man_tong_ket(bo_ghi_mo, anh, phien.nhat_ky, fps)
    return phien


def _chay_webcam(chi_so: int, dong_co: DongCo, bo_ve: BoVe, args) -> _PhienChay:
    """Chạy trên webcam: t = monotonic − t0 (không tính thời gian tạm dừng)."""
    cap = cv2.VideoCapture(chi_so)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được webcam {chi_so}.")
    try:
        # Xin bộ đệm ngắn để khung xử lý luôn gần với khung mới nhất (backend
        # không hỗ trợ thì set trả False, app vẫn chạy bình thường).
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps_nguon = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps_nguon) or fps_nguon <= 0:
            fps_nguon = _FPS_GHI_MAC_DINH
        phien = _PhienChay()
        with ExitStack() as ngan_xep:
            bo_ghi_mo = _MoGhiLua(Path(args.ghi), fps_nguon, ngan_xep) if args.ghi is not None else None
            t0 = time.monotonic()
            thoat = False
            while True:
                bat_dau = time.perf_counter()
                ok, khung_anh = cap.read()
                if not ok:
                    print("Webcam ngừng trả khung — kết thúc phiên.")
                    break
                t = time.monotonic() - t0
                kq = dong_co.xu_ly(khung_anh, t)
                anh = bo_ve.ve_khung(khung_anh, kq, phien.fps_hien_thi)
                phien.ghi_nhan_khung(kq, (time.perf_counter() - bat_dau) * 1000, khung_anh)
                if bo_ghi_mo is not None:
                    bo_ghi_mo.ket_noi(anh).write(anh)
                if not args.khong_hien:
                    cv2.imshow("FitCoach", anh)
                    phim = cv2.waitKey(1) & 0xFF
                    if phim == 32:
                        thoat, chenh = _cho_phoi_tam_dung(dong_co, bo_ve)
                        if chenh is not None:
                            # Không tính thời gian tạm dừng vào đồng hồ phiên.
                            t0 += chenh
                    elif _xu_ly_phim(phim, dong_co, bo_ve):
                        thoat = True
                if thoat:
                    break
            if bo_ghi_mo is not None and phien.so_khung > 0:
                _ghi_man_tong_ket(bo_ghi_mo, anh, phien.nhat_ky, fps_nguon)
        return phien
    finally:
        cap.release()
        if not args.khong_hien:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    bo_doc = _tao_bo_doc()
    args = bo_doc.parse_args(argv)
    dong_co = _tao_dong_co(bo_doc, args.dong_co, args.bai_gia)
    if args.khoa_bai is not None:
        # Dùng được cho cả lõi thật (APP1) và lõi giả — khoa_bai là giao kèo chung (DongCo).
        dong_co.khoa_bai(args.khoa_bai)
        print(f"Khoá bài: {args.khoa_bai} (đếm + chấm theo bài này; phím 0 để mở khoá).")
    if args.video is not None and not args.video.is_file():
        bo_doc.error(f"Không có file video: {args.video}")
    if args.dong_co == "gia":
        print(f"Lõi giả: bài tập '{args.bai_gia}'.")

    bo_ve = BoVe()
    if args.video is not None:
        phien = _chay_video(args.video, dong_co, bo_ve, args)
    else:
        phien = _chay_webcam(args.webcam, dong_co, bo_ve, args)

    # Nhật ký phiên: luôn ghi trước khi báo lỗi không khung (file vẫn nhận được tạo).
    if args.nhat_ky is not None:
        duong = phien.nhat_ky.luu_json(args.nhat_ky)
        print(f"Nhật ký phiên → {duong}")

    if phien.so_khung == 0:
        print("Không xử lý được khung nào.")
        return 1
    phien.in_tom_tat()

    if not args.khong_hien:
        # Màn tổng kết giữ trên màn hình đến khi bấm một phím bất kỳ.
        rong, cao = phien.kich_thuoc_khung
        man = ve_tong_ket((rong, cao), phien.nhat_ky.tong_ket())
        cv2.imshow("FitCoach — tổng kết", man)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
