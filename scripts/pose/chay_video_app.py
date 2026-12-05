"""Chạy pipeline pose của app trên một video và lưu kết quả demo."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack, closing, contextmanager
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import REPO_ROOT, data_root
from fitcoach.pose.app import tao_pipeline_app
from fitcoach.pose.keypoints import SKELETON
from fitcoach.video.io import _thu_muc_tam_ascii, video_info

sys.path.insert(0, str(REPO_ROOT))
from scripts.seq.extract_keypoints import gom_ket_qua_fitcoach, luu_npz, ten_an_toan


@contextmanager
def _mo_ghi_video(duong_ra: Path, fps: float, kich_thuoc: tuple[int, int]):
    """Ghi ra file tạm và công bố video sau khi đóng bộ mã hoá."""
    with ExitStack() as ngan_xep:
        with tempfile.NamedTemporaryFile(
            prefix=".pose_", suffix=".mp4", dir=duong_ra.parent, delete=False,
        ) as tep:
            duong_tam = Path(tep.name)
        ngan_xep.callback(duong_tam.unlink, missing_ok=True)

        duong_ghi = duong_tam
        if not str(duong_tam).isascii():
            # Cả đường dẫn đưa vào OpenCV phải là ASCII, kể cả thư mục cha.
            thu_muc_ascii = _thu_muc_tam_ascii()
            ngan_xep.callback(shutil.rmtree, thu_muc_ascii)
            duong_ghi = thu_muc_ascii / "pose.mp4"

        bo_ghi = cv2.VideoWriter(
            str(duong_ghi), cv2.VideoWriter_fourcc(*"mp4v"), fps, kich_thuoc,
        )
        try:
            if not bo_ghi.isOpened():
                raise OSError(f"Không mở được bộ ghi video cho {duong_ra}")
            yield bo_ghi
        finally:
            bo_ghi.release()

        if duong_tam != duong_ghi:
            # Hai thư mục có thể nằm trên hai ổ. Đổi tên ở thư mục đích sau khi chép xong.
            shutil.copyfile(duong_ghi, duong_tam)
        if duong_tam.stat().st_size == 0:
            raise OSError(f"Bộ ghi không tạo được dữ liệu video cho {duong_ra}")
        os.replace(duong_tam, duong_ra)


def _ve_pose(anh: np.ndarray, kq: dict) -> None:
    """Vẽ hộp và các khớp, cạnh xương đạt độ tin cậy 0,3."""
    if kq["box"] is not None:
        x1, y1, x2, y2 = np.rint(kq["box"]).astype(int).tolist()
        cv2.rectangle(anh, (x1, y1), (x2, y2), (30, 230, 255), 2)

    khop = kq["keypoints"]
    if khop is None:
        return
    du_tin_cay = (khop[:, 2] >= 0.3) & np.isfinite(khop[:, :2]).all(axis=1)
    diem = {i: tuple(np.rint(khop[i, :2]).astype(int).tolist()) for i in np.flatnonzero(du_tin_cay)}
    for a, b in SKELETON:
        if a in diem and b in diem:
            cv2.line(anh, diem[a], diem[b], (100, 255, 120), 2, cv2.LINE_AA)
    for xy in diem.values():
        cv2.circle(anh, xy, 3, (50, 160, 255), -1, cv2.LINE_AA)


def _ve_nhan(anh: np.ndarray, ten: str, tau: float, mili_giay: float) -> None:
    """Vẽ tên model, τ và thời gian theo khung ở góc trên trái."""
    font, ty_le, mau = cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255)
    x, y = 8, 22
    cv2.putText(anh, ten, (x, y), font, ty_le, mau, 1, cv2.LINE_AA)
    x_tau = x + cv2.getTextSize(ten, font, ty_le, 1)[0][0] + 5
    # Font Hershey không có chữ τ và dấu giữa dòng nên vẽ hai ký hiệu bằng nét.
    cv2.line(anh, (x_tau, y - 8), (x_tau + 9, y - 8), mau, 1, cv2.LINE_AA)
    cv2.line(anh, (x_tau + 5, y - 8), (x_tau + 3, y - 2), mau, 1, cv2.LINE_AA)
    cv2.line(anh, (x_tau + 3, y - 2), (x_tau + 5, y), mau, 1, cv2.LINE_AA)
    x_gia_tri, chu_tau = x_tau + 10, f"={tau:g}"
    cv2.putText(anh, chu_tau, (x_gia_tri, y), font, ty_le, mau, 1, cv2.LINE_AA)
    x_cham = x_gia_tri + cv2.getTextSize(chu_tau, font, ty_le, 1)[0][0] + 5
    cv2.circle(anh, (x_cham, y - 6), 1, mau, -1, cv2.LINE_AA)
    cv2.putText(anh, f"{mili_giay:.1f} ms/khung", (x_cham + 5, y), font, ty_le, mau, 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description=__doc__)
    bo_doc.add_argument("--video", type=Path, required=True, help="đường dẫn video nguồn")
    bo_doc.add_argument("--out-dir", type=Path, help="thư mục đầu ra, mặc định là FITCOACH_DATA/demo")
    bo_doc.add_argument("--target-fps", type=float, help="tần số khung muốn lấy mẫu")
    bo_doc.add_argument("--max-side", type=int, help="giới hạn cạnh dài nhất khi đọc khung")
    bo_doc.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"), help="thiết bị suy luận")
    bo_doc.add_argument("--khong-ve", action="store_true", help="chỉ lưu NPZ")
    args = bo_doc.parse_args(argv)
    if not args.video.is_file():
        bo_doc.error(f"Không có file video: {args.video}")
    if args.target_fps is not None and (not isfinite(args.target_fps) or args.target_fps <= 0):
        bo_doc.error("--target-fps phải hữu hạn và lớn hơn 0.")
    if args.max_side is not None and args.max_side <= 0:
        bo_doc.error("--max-side phải lớn hơn 0.")

    fps_nguon = video_info(args.video)["fps"]
    fps_doc = min(fps_nguon, args.target_fps) if args.target_fps is not None else fps_nguon
    pipeline, thong_tin = tao_pipeline_app(device=args.device)
    thu_ra = args.out_dir if args.out_dir is not None else data_root() / "demo"
    thu_ra.mkdir(parents=True, exist_ok=True)
    ten_video = ten_an_toan(args.video.stem)
    file_video, file_npz = thu_ra / f"{ten_video}_pose.mp4", thu_ra / f"{ten_video}_kps.npz"

    cac_ket_qua = []
    tong_ms = 0.0
    with ExitStack() as ngan_xep:
        cac_khung = ngan_xep.enter_context(closing(
            pipeline.process_video(args.video, target_fps=args.target_fps, max_side=args.max_side),
        ))
        bo_ghi = None
        bat_dau = time.perf_counter()
        for khung, kq in cac_khung:
            ms_khung = (time.perf_counter() - bat_dau) * 1000
            tong_ms += ms_khung
            cac_ket_qua.append((khung.timestamp_ms, kq))
            if not args.khong_ve:
                cao, rong = khung.image.shape[:2]
                if bo_ghi is None:
                    bo_ghi = ngan_xep.enter_context(
                        _mo_ghi_video(file_video, fps_doc, (rong + rong % 2, cao + cao % 2)),
                    )
                # MP4 có thể cắt bớt cạnh lẻ. Đệm một pixel ở phải/dưới để giữ mọi điểm.
                anh = cv2.copyMakeBorder(khung.image, 0, cao % 2, 0, rong % 2, cv2.BORDER_REPLICATE)
                _ve_pose(anh, kq)
                _ve_nhan(anh, thong_tin["ten_pose"], thong_tin["tau"], ms_khung)
                bo_ghi.write(anh)
            bat_dau = time.perf_counter()

    if not cac_ket_qua:
        raise ValueError(f"Không đọc được khung nào từ {args.video}")
    ket_qua = gom_ket_qua_fitcoach(cac_ket_qua)
    luu_npz(file_npz, ket_qua, fps_doc, thong_tin=thong_tin)
    so_khung = len(cac_ket_qua)
    co_nguoi = ket_qua["detected"].mean() * 100
    print(f"{so_khung} khung | Có người {co_nguoi:.1f}% | Trung bình {tong_ms / so_khung:.1f} ms/khung")
    if not args.khong_ve:
        print(f"Video → {file_video}")
    print(f"Keypoint → {file_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
