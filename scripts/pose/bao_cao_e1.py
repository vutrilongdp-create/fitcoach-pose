r"""Gộp kết quả E1, vẽ đường cong COCO val và so sánh với MediaPipe trên Penn.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts/pose/bao_cao_e1.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from fitcoach.paths import REPO_ROOT, runs_dir

GHI_CHU_E1 = "1 seed, chạy thử trên GTX 1650 — chưa phải số cuối"
GHI_CHU_MAE = (
    "E0 dùng ghép thẳng cho MAE góc. E1 báo thêm MAE sau khi chọn cách ghép "
    "trái/phải tốt hơn theo từng khung. Cột MAE thẳng dùng cùng quy tắc ghép. "
    "Điểm tin cậy của hai model khác thang nên tập góc hợp lệ có thể khác nhau."
)
GHI_CHU_MAE_HINH_HOC = (
    "MAE hình học dùng mọi khớp hữu hạn ở khung có dự đoán sau khi ghép trái/phải, "
    "không lọc theo độ tin cậy — đây là cột so E0 với E1 công bằng (dòng E0 MAE đầy đủ). "
    "MAE chuẩn 19,05° của E0 cao hơn vì ghép thẳng trái/phải (nhãn Penn hay đổi chéo), "
    "không phải vì lọc độ tin cậy."
)


def _doc_json(duong: Path) -> dict | list:
    return json.loads(duong.read_text(encoding="utf-8"))


def ve_duong_cong(history: list[dict], duong_hinh: Path) -> None:
    """Dùng hai trục để đọc loss và PCK với thang đo riêng."""
    hinh = Figure(figsize=(7.2, 3.6), dpi=120, layout="constrained")
    # Agg xuất hình được cả khi máy chạy train không có cửa sổ đồ họa.
    FigureCanvasAgg(hinh)
    truc_loss = hinh.subplots()
    truc_pck = truc_loss.twinx()
    epochs = [muc["epoch"] for muc in history]
    gia_tri_pck = [muc["pck_val"] for muc in history]
    # Train dùng -1 khi thiếu val. Để trống mốc đó, tránh vẽ như PCK đã đo.
    pck_huu_hieu = [gia_tri if gia_tri is not None and gia_tri >= 0 else None for gia_tri in gia_tri_pck]
    (loss,) = truc_loss.plot(
        epochs, [muc["loss_train"] for muc in history], "o-",
        markersize=3, color="tab:blue", label="Loss train",
    )
    (pck,) = truc_pck.plot(
        epochs, pck_huu_hieu, "s-",
        markersize=3, color="tab:orange", label="PCK COCO val",
    )
    truc_loss.set_xlabel("Epoch")
    truc_loss.set_ylabel("Loss train", color=loss.get_color())
    truc_pck.set_ylabel("PCK COCO val", color=pck.get_color())
    # Để matplotlib tự chọn thang PCK: thang 0–1 làm đoạn tăng 0,83 → 0,94 trông như phẳng.
    truc_loss.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
    truc_loss.grid(axis="y", alpha=0.25)
    # Loss giảm, PCK tăng nên giữa hình thường trống; đặt chú thích ở đó để không đè đường.
    truc_loss.legend(handles=[loss, pck], loc="center right")
    duong_hinh.parent.mkdir(parents=True, exist_ok=True)
    hinh.savefig(duong_hinh)


def _dinh_dang(gia_tri: float | None, so_le: int) -> str:
    return "—" if gia_tri is None else f"{gia_tri:.{so_le}f}"


def in_bang_penn(e0: dict, penn: dict[str, dict], e0_day_du: dict | None = None) -> None:
    """In cùng một bảng cho E0, E1 hộp nhãn và E1 detector nếu đã đo.

    ``e0_day_du``: E0 chạy lại với ``--mae-day-du`` để có MAE hình học đo cùng cách với E1.
    """
    print("Penn Action test · PCK@0.2 và MAE góc (độ)")
    print(
        "| Kết quả | Lớp | Chuỗi | PCK bất biến | PCK thẳng | "
        "MAE ghép tốt hơn | MAE thẳng | MAE hình học |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    cac_luot = {"E0 MediaPipe": e0}
    if e0_day_du is not None:
        cac_luot["E0 MediaPipe (MAE đầy đủ)"] = e0_day_du
    cac_luot.update({f"E1 {hop}": kq for hop, kq in penn.items()})
    for ten, ket_qua in cac_luot.items():
        so_chuoi_lop = ket_qua.get("so_chuoi_theo_lop", {})
        cac_lop = {"Tổng": ket_qua["tong"], **ket_qua["theo_lop"]}
        for lop, metrics in cac_lop.items():
            so_chuoi = ket_qua.get("so_chuoi") if lop == "Tổng" else so_chuoi_lop.get(lop)
            mae = metrics.get("mae_goc_mean")
            # E0 chính thức chỉ có MAE ghép thẳng; các lượt còn lại có đủ ba kiểu.
            mae_thang = mae if ten == "E0 MediaPipe" else metrics.get("mae_goc_thang_mean")
            mae_ghep = None if ten == "E0 MediaPipe" else mae
            print(
                f"| {ten} | {lop} | {_dinh_dang(so_chuoi, 0)} | "
                f"{_dinh_dang(metrics.get('pck_lr_bat_bien'), 4)} | "
                f"{_dinh_dang(metrics.get('pck_mean'), 4)} | "
                f"{_dinh_dang(mae_ghep, 2)} | {_dinh_dang(mae_thang, 2)} | "
                f"{_dinh_dang(metrics.get('mae_goc_hinh_hoc_mean'), 2)} |"
            )
    print(GHI_CHU_MAE)
    if penn:
        print(GHI_CHU_MAE_HINH_HOC)


def _ghi_chu_penn(penn: dict[str, dict]) -> list[str]:
    """Giữ dấu vết phạm vi đo và checkpoint để người đọc đối chiếu đúng lượt."""
    ghi_chu = []
    if any(luot.get("max_seq") is not None for luot in penn.values()):
        ghi_chu.append("E1 có lượt giới hạn --max-seq. Đọc số chuỗi trong bảng trước khi so với E0.")
    sha = {luot["ckpt_sha256"] for luot in penn.values() if luot.get("ckpt_sha256")}
    if len(sha) > 1:
        ghi_chu.append("Các lượt Penn của E1 dùng checkpoint khác nhau theo SHA-256.")
    return ghi_chu


def main(argv: list[str] | None = None) -> None:
    bo_doc = argparse.ArgumentParser(description=__doc__)
    bo_doc.add_argument(
        "--run-dir", type=Path, default=runs_dir("e1_h2_mnv3_simcc"),
        help="thư mục chứa history.json và result.json",
    )
    bo_doc.add_argument(
        "--reports-dir", type=Path, default=REPO_ROOT / "reports",
        help="thư mục chứa results/ và nơi ghi hinh/",
    )
    bo_doc.add_argument("--e0", type=Path, help="đường dẫn E0 nếu nằm ngoài results/")
    args = bo_doc.parse_args(argv)

    results = args.reports_dir / "results"
    duong_history = args.run_dir / "history.json"
    duong_train = args.run_dir / "result.json"
    duong_e0 = args.e0 or results / "E0_mediapipe_penn.json"
    duong_penn = {hop: results / f"E1_h2_local_penn_{hop}.json" for hop in ("gt", "detector")}
    duong_penn = {hop: duong for hop, duong in duong_penn.items() if duong.is_file()}

    history = _doc_json(duong_history)
    train = _doc_json(duong_train)
    e0 = _doc_json(duong_e0)
    penn = {hop: _doc_json(duong) for hop, duong in duong_penn.items()}
    # Bản E0 đo MAE theo cùng cách với E1 (eval_mediapipe_penn.py --mae-day-du), nếu đã chạy.
    duong_e0_day_du = results / "E0_mediapipe_penn_mae_day_du.json"
    e0_day_du = _doc_json(duong_e0_day_du) if duong_e0_day_du.is_file() else None
    ghi_chu_pham_vi = _ghi_chu_penn(penn)
    duong_hinh = args.reports_dir / "hinh" / "E1_curve.png"
    ve_duong_cong(history, duong_hinh)

    bao_cao = {
        "ghi_chu": GHI_CHU_E1,
        "ghi_chu_so_sanh": GHI_CHU_MAE,
        "ghi_chu_mae_hinh_hoc": GHI_CHU_MAE_HINH_HOC,
        "ghi_chu_pham_vi": ghi_chu_pham_vi,
        "tep_nguon": {
            "history": str(duong_history),
            "train": str(duong_train),
            "e0": str(duong_e0),
            "e0_mae_day_du": str(duong_e0_day_du) if e0_day_du is not None else None,
            "penn": {hop: str(duong) for hop, duong in duong_penn.items()},
        },
        "train": train,
        "history": history,
        "e0": e0,
        "e0_mae_day_du": e0_day_du,
        "penn": penn,
    }
    duong_json = results / "E1_h2_local.json"
    results.mkdir(parents=True, exist_ok=True)
    duong_json.write_text(
        json.dumps(bao_cao, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    in_bang_penn(e0, penn, e0_day_du)
    for ghi_chu in ghi_chu_pham_vi:
        print(ghi_chu)
    print(f"Đã ghi {duong_json} và {duong_hinh}")


if __name__ == "__main__":
    main()
