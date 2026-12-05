"""Khởi chạy máy chủ web FitCoach v2 (FastAPI + SSE + MJPEG).

Ví dụ:
    python -X utf8 scripts/app/chay_web.py --dong-co gia
    python -X utf8 scripts/app/chay_web.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.app.giao_tiep import DongCo, DongCoGia
from fitcoach.web.may_chu import lan_ips, tao_app


def _thu_muc_data_ca_nhan() -> Path:
    """Tìm ``<repo chính>/data_ca_nhan`` kể cả khi đang chạy trong git worktree."""
    repo_hien_tai = Path(__file__).resolve().parents[2]
    if (repo_hien_tai / "data_ca_nhan").is_dir():
        return repo_hien_tai / "data_ca_nhan"

    tep_git = repo_hien_tai / ".git"
    if tep_git.is_file():
        noi_dung = tep_git.read_text(encoding="utf-8", errors="ignore")
        for dong in noi_dung.splitlines():
            if dong.startswith("gitdir:"):
                gitdir = Path(dong.split(":", 1)[1].strip())
                if not gitdir.is_absolute():
                    gitdir = (repo_hien_tai / gitdir).resolve()
                # <repo chính>/.git/worktrees/<ten> → parents[2] là <repo chính>
                if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                    repo_chinh = gitdir.parents[2]
                    if (repo_chinh / "data_ca_nhan").is_dir():
                        return repo_chinh / "data_ca_nhan"
    return repo_hien_tai / "data_ca_nhan"


def thu_muc_video_mac_dinh() -> Path:
    """Ưu tiên ``data_ca_nhan/da_xu_ly`` (video tự quay đã cắt + chỉnh sáng, tên có mã bài);
    chưa có thì dùng ``data_ca_nhan``."""
    goc = _thu_muc_data_ca_nhan()
    return goc / "da_xu_ly" if (goc / "da_xu_ly").is_dir() else goc


def _tao_bo_doc() -> argparse.ArgumentParser:
    bo_doc = argparse.ArgumentParser(
        description="Khởi chạy dashboard web FitCoach v2 (FastAPI + SSE + MJPEG).",
    )
    bo_doc.add_argument(
        "--host",
        default="127.0.0.1",
        help="địa chỉ lắng nghe (127.0.0.1 mặc định, hoặc 0.0.0.0 cho điện thoại cùng Wi-Fi)",
    )
    bo_doc.add_argument("--port", type=int, default=8000, help="cổng HTTP (mặc định 8000)")
    bo_doc.add_argument(
        "--dong-co",
        choices=("that", "gia"),
        default="that",
        help="lõi thật (DongCoApp) hay lõi giả (DongCoGia), mặc định thật",
    )
    bo_doc.add_argument(
        "--bai-gia",
        choices=("squat", "pushup", "lunge", "jumpingjack"),
        default="squat",
        help="bài tập của lõi giả khi --dong-co gia",
    )
    bo_doc.add_argument(
        "--thu-muc-video",
        type=Path,
        default=thu_muc_video_mac_dinh(),
        help="thư mục chứa video (.mp4/.avi/.mov), mặc định <repo chính>/data_ca_nhan/da_xu_ly (video plank bị ẩn)",
    )
    bo_doc.add_argument(
        "--thu-muc-phien",
        type=Path,
        default=Path("E:/fitcoach_data/app_phien"),
        help="thư mục lưu file JSON nhật ký phiên",
    )
    return bo_doc


def _tao_ham_dong_co(ten: str, bai_gia: str):
    """Kiểm tra và tạo factory ``DongCo``; trả ``(tao_dong_co, None)`` hoặc ``(None, thong_bao_loi)``."""
    if ten == "gia":
        return (lambda: DongCoGia(bai_tap=bai_gia)), None
    try:
        from fitcoach.app.dong_co import DongCoApp
    except ImportError as loi:
        return None, (
            f"Không nạp được lõi thật 'fitcoach.app.dong_co' ({loi.__class__.__name__}: {loi}). "
            "Hãy kiểm tra mã nguồn lõi thật hoặc chạy lại với --dong-co gia."
        )
    try:
        dong_co_san: DongCo = DongCoApp()
    except Exception as loi:
        return None, (
            f"Không nạp được model của lõi thật ({loi.__class__.__name__}: {loi}). "
            "Kiểm tra checkpoint trong E:/fitcoach_data hoặc chạy lại với --dong-co gia để thử giao diện."
        )

    def _lay_dong_co() -> DongCo:
        dong_co_san.dat_lai()
        return dong_co_san

    return _lay_dong_co, None


def in_huong_dan_ket_noi(host: str, port: int, thu_muc_video: Path, thu_muc_phien: Path) -> None:
    """In URL truy cập PC/LAN và cảnh báo Wi-Fi tin cậy khi mở 0.0.0.0."""
    print(f"[FitCoach web] PC: http://127.0.0.1:{port}", flush=True)
    if host == "0.0.0.0":
        ips = lan_ips()
        if ips:
            print("[FitCoach web] Điện thoại cùng Wi-Fi:", flush=True)
            for ip in ips:
                print(f"[FitCoach web]   http://{ip}:{port}", flush=True)
        print(
            "[FitCoach web] Lưu ý: chỉ dùng trong Wi-Fi tin cậy, không có đăng nhập.",
            flush=True,
        )
    print(f"[FitCoach web] Thư mục video: {thu_muc_video}", flush=True)
    print(f"[FitCoach web] Thư mục phiên: {thu_muc_phien}", flush=True)


def main(argv: list[str] | None = None) -> int:
    bo_doc = _tao_bo_doc()
    args = bo_doc.parse_args(argv)

    tao_dong_co, loi = _tao_ham_dong_co(args.dong_co, args.bai_gia)
    if loi is not None or tao_dong_co is None:
        print(f"Lỗi: {loi}", file=sys.stderr, flush=True)
        return 2

    if args.dong_co == "gia":
        print(f"[FitCoach web] Dùng lõi giả (bài '{args.bai_gia}').", flush=True)

    in_huong_dan_ket_noi(args.host, args.port, args.thu_muc_video, args.thu_muc_phien)
    app = tao_app(tao_dong_co, args.thu_muc_video, args.thu_muc_phien)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        timeout_graceful_shutdown=2,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
