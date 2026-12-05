"""UCF101 tập con → manifest thống nhất (task D03).

Nguồn (chỉ đọc): tập con trong repo cũ, cấu trúc ``<video_root>/<LớpGốc>/*.avi`` với
``LớpGốc`` ∈ :data:`MAP_LOP` (BodyWeightSquats / PushUps / JumpingJack / Lunges — plank
không có trong UCF101). Mỗi file ``v_<Lớp>_gNN_cNN.avi`` = một clip; group ``ucf101:gNN`` là đơn vị
chia tập chống rò rỉ (người/buổi quay — docs/de_xuat/02_DU_LIEU.md §3).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from fitcoach.data.manifest import ClipRecord
from fitcoach.video.io import video_info

# Map lớp gốc UCF101 → lớp chính đề tài. Plank không có trong UCF101 → không nằm ở đây.
MAP_LOP = {
    "BodyWeightSquats": "squat",
    "PushUps": "pushup",
    "JumpingJack": "jumpingjack",
    "Lunges": "lunge",  # thêm 2026-11-29 (lunge thay plank)
}

# Mẫu tên file UCF101: v_<Lớp>_gNN_cNN.<avi|mp4> — tập con trong repo cũ là .mp4
# (kiểm ngày 2026-11-18), đề tài chuẩn .avi; chấp nhận cả hai.
_MAU_TEN = re.compile(r"^v_([A-Za-z]+)_g(\d+)_c(\d+)\.(avi|mp4)$")


def parse_name(ten_file: str) -> tuple[str, str, str]:
    """Tách tên file UCF101 → ``(lớp gốc, group, clip)``.

    Ví dụ: ``"v_PushUps_g05_c02.avi"`` → ``("PushUps", "ucf101:g05", "c02")``;
    ``.mp4`` cũng chấp nhận. Tên không đúng mẫu → ``ValueError``.
    """
    m = _MAU_TEN.match(ten_file)
    if m is None:
        raise ValueError(f"Tên file không đúng mẫu v_<Lớp>_gNN_cNN.avi|.mp4: {ten_file!r}")
    lop_goc, g, c, _duoi = m.groups()
    return lop_goc, f"ucf101:g{int(g):02d}", f"c{int(c):02d}"


def build_records(video_root: str | Path) -> list[ClipRecord]:
    """Dựng danh sách :class:`ClipRecord` từ cây ``<video_root>/<LớpGốc>/*.avi|.mp4``.

    - Chỉ quét các thư mục lớp trong :data:`MAP_LOP`; thư mục lớp khác (BenchPress,
      PullUps...) và thư mục không tồn tại được bỏ qua.
    - ``clip_id = "ucf101:<tên file không đuôi>"`` (duy nhất toàn đề tài).
    - fps/n_frames/width/height đọc bằng :func:`fitcoach.video.io.video_info`
      (tự kiểm ``isOpened``, tự copy sang thư mục ASCII tạm nếu đường dẫn Unicode
      không mở được); mở không được → ``OSError`` thông báo tên file.
    - ``path``: tương đối so với ``FITCOACH_DATA`` (dùng ``fitcoach.paths.data_root``)
      nếu file nằm trong đó; ngược lại là đường dẫn tuyệt đối POSIX — file tạm của test
      rơi vào nhánh này.
    - ``has_keypoints=False`` (UCF101 không có nhãn khớp), ``official_split=""`` (tập con
      không kèm cờ split gốc — chia tập tự làm theo group ở task sau).
    - Không tìm thấy thư mục lớp nào → ``FileNotFoundError`` (root sai).
    """
    goc = Path(video_root)
    if not goc.is_dir():
        raise FileNotFoundError(f"video_root không tồn tại: {goc}")

    goc_du_lieu = None
    try:
        from fitcoach.paths import data_root

        goc_du_lieu = data_root().resolve()
    except Exception:  # noqa: BLE001 — data_root chỉ để tính path tương đối
        goc_du_lieu = None

    records: list[ClipRecord] = []
    tim_thay_lop = False
    for lop_goc in sorted(MAP_LOP):
        thu_muc_lop = goc / lop_goc
        if not thu_muc_lop.is_dir():
            continue
        tim_thay_lop = True
        cac_video = sorted([*thu_muc_lop.glob("*.avi"), *thu_muc_lop.glob("*.mp4")])
        for file in cac_video:
            lop_ten, group, clip = parse_name(file.name)
            try:
                thong_tin = video_info(file)
            except OSError as loi:
                raise OSError(f"Không đọc được metadata video {file}: {loi}") from loi
            try:
                path_str = file.resolve().relative_to(goc_du_lieu).as_posix()
            except (ValueError, TypeError):
                path_str = file.resolve().as_posix()
            records.append(
                ClipRecord(
                    clip_id=f"ucf101:{file.stem}",
                    source="ucf101",
                    label=MAP_LOP[lop_ten],
                    variant="",
                    group=group,
                    path=path_str,
                    fps=thong_tin["fps"],
                    n_frames=int(thong_tin["n_frames"]),
                    width=int(thong_tin["width"]),
                    height=int(thong_tin["height"]),
                    has_keypoints=False,
                    official_split="",
                )
            )
    if not tim_thay_lop:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục lớp nào của {sorted(MAP_LOP)} trong {goc}"
        )
    return records


def dem_theo_lop(records: Sequence[ClipRecord]) -> dict[str, dict]:
    """Thống kê nhanh theo lớp (dùng cho test và script): số clip, số group, tổng khung."""
    ket_qua: dict[str, dict] = {}
    for lop in sorted({r.label for r in records}):
        mot_lop = [r for r in records if r.label == lop]
        ket_qua[lop] = {
            "so_clip": len(mot_lop),
            "so_group": len({r.group for r in mot_lop}),
            "tong_khung": sum(r.n_frames for r in mot_lop),
        }
    return ket_qua
