"""Dựng manifest UCF101 từ tập con repo cũ (task D03).

Quy trình:
1. Copy 3 lớp (BodyWeightSquats/PushUps/JumpingJack) từ ``--src`` sang
   ``FITCOACH_DATA/raw/ucf101/<LớpGốc>/`` — tránh vấn đề đường dẫn Unicode của OpenCV,
   dùng bản copy này để đọc metadata và làm ``path`` trong manifest (tương đối so với
   FITCOACH_DATA).
2. ``build_records`` → ``validate`` → ghi CSV ra ``FITCOACH_DATA/<--out>``.
3. Đọc lại manifest vừa ghi và tính thống kê → ``reports/data/ucf101_stats.json`` (stats
   tính từ bản ĐỌC LẠI nên khớp đúng file CSV đã commit đường dẫn vào báo cáo).

Dùng:
    python -X utf8 scripts/data/build_ucf101_manifest.py \
        --src "E:\\Đại học\\kì 1 năm 5\\Xu_li_anh\\UCF101_Starter_Downloader\\datasets\\UCF101_subset\\datasets\\ucf101\\video" \
        --out manifests/ucf101.csv
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.manifest import read_manifest, validate, write_manifest  # noqa: E402
from fitcoach.data.ucf101 import MAP_LOP, build_records  # noqa: E402
from fitcoach.paths import REPO_ROOT, data_root  # noqa: E402

# Copy chỉ ~25–100 MB; dừng nếu đĩa dữ liệu còn trống dưới ngưỡng này (giả định an toàn,
# quy tắc < 3 GB trong AGENTS.md áp cho tải dữ liệu mới).
NGUONG_TRONG_TOI_THIEU_GB = 1.0


def copy_lop(src: Path, dich_goc: Path) -> int:
    """Copy ``<src>/<LớpGốc>/*.avi`` sang ``<dich_goc>/<LớpGốc>/``; trả về số file."""
    tong = 0
    for lop_goc in sorted(MAP_LOP):
        nguon_lop = src / lop_goc
        if not nguon_lop.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục lớp nguồn: {nguon_lop}")
        dich_lop = dich_goc / lop_goc
        dich_lop.mkdir(parents=True, exist_ok=True)
        cac_file = sorted([*nguon_lop.glob("*.avi"), *nguon_lop.glob("*.mp4")])
        if not cac_file:
            raise FileNotFoundError(f"Thư mục lớp không có file .avi/.mp4: {nguon_lop}")
        for i, file in enumerate(cac_file, start=1):
            shutil.copy2(file, dich_lop / file.name)
            tong += 1
            if i % 25 == 0 or i == len(cac_file):
                print(f"  [{lop_goc}] {i}/{len(cac_file)} đã copy", flush=True)
    return tong


def tinh_stats(records) -> dict:
    """Thống kê từ danh sách ClipRecord (đọc lại từ manifest để khớp file CSV)."""
    theo_lop: dict[str, list] = defaultdict(list)
    for r in records:
        theo_lop[r.label].append(r)
    ket_qua: dict = {
        "ngay_chay": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tong_clip": len(records),
        "tong_group": len({r.group for r in records}),
        "tong_khung": sum(r.n_frames for r in records),
        "fps_min": min(r.fps for r in records) if records else None,
        "fps_max": max(r.fps for r in records) if records else None,
        "theo_lop": {},
    }
    for lop in sorted(theo_lop):
        mot_lop = theo_lop[lop]
        thoi_luong = [r.n_frames / r.fps for r in mot_lop]
        ket_qua["theo_lop"][lop] = {
            "so_clip": len(mot_lop),
            "so_group": len({r.group for r in mot_lop}),
            "fps_min": min(r.fps for r in mot_lop),
            "fps_max": max(r.fps for r in mot_lop),
            "thoi_luong_tb_s": round(sum(thoi_luong) / len(thoi_luong), 3),
            "tong_khung": sum(r.n_frames for r in mot_lop),
        }
    return ket_qua


def main() -> None:
    bo_phan_tich = argparse.ArgumentParser(
        description="Copy 3 lớp UCF101 sang FITCOACH_DATA và dựng manifest + stats."
    )
    bo_phan_tich.add_argument("--src", required=True,
                              help="Thư mục video gốc (chứa <LớpGốc>/*.avi)")
    bo_phan_tich.add_argument("--out", default="manifests/ucf101.csv",
                              help="Đường dẫn CSV, TƯƠNG ĐỐI so với FITCOACH_DATA")
    tham_so = bo_phan_tich.parse_args()

    goc_du_lieu = data_root()
    trong_gb = shutil.disk_usage(goc_du_lieu).free / 1e9
    print(f"Đĩa dữ liệu {goc_du_lieu}: còn trống {trong_gb:.2f} GB")
    if trong_gb < NGUONG_TRONG_TOI_THIEU_GB:
        raise SystemExit(f"Đĩa còn trống < {NGUONG_TRONG_TOI_THIEU_GB} GB — dừng.")

    src = Path(tham_so.src)
    if not src.is_dir():
        raise SystemExit(f"--src không tồn tại: {src}")

    dich_goc = goc_du_lieu / "raw" / "ucf101"
    print(f"Copy 3 lớp từ {src} sang {dich_goc} ...")
    tong_copy = copy_lop(src, dich_goc)
    print(f"Đã copy {tong_copy} file.")

    print("Đọc metadata và dựng records ...", flush=True)
    records = build_records(dich_goc)
    validate(records)
    print(f"validate OK cho {len(records)} bản ghi.")

    out = goc_du_lieu / tham_so.out
    write_manifest(records, out)
    print(f"Đã ghi manifest: {out}")

    # Đọc LẠI file vừa ghi — stats khớp đúng nội dung CSV.
    records_da_ghi = read_manifest(out)
    stats = tinh_stats(records_da_ghi)
    stats["manifest"] = out.as_posix()
    stats["nguon_copy"] = dich_goc.as_posix()
    file_stats = REPO_ROOT / "reports" / "data" / "ucf101_stats.json"
    file_stats.parent.mkdir(parents=True, exist_ok=True)
    file_stats.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã ghi stats: {file_stats}")

    for lop, so in stats["theo_lop"].items():
        print(
            f"  {lop}: {so['so_clip']} clip, {so['so_group']} group, "
            f"fps {so['fps_min']}–{so['fps_max']}, "
            f"thời lượng TB {so['thoi_luong_tb_s']} s"
        )
    print(
        f"TỔNG: {stats['tong_clip']} clip, {stats['tong_group']} group, "
        f"{stats['tong_khung']} khung"
    )


if __name__ == "__main__":
    main()
