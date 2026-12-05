"""Penn Action → manifest thống nhất (task D04).

Nguồn chính thức: https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz (trang dự án
dreamdragon.github.io/PennAction — Zhang, Zhu, Derpanis, ICCV 2013 "From Actemes to Action").
13 khớp theo nguyên văn trang chính thức (đã xác minh 2026-11-18):

    1. head; 2. left_shoulder; 3. right_shoulder; 4. left_elbow; 5. right_elbow;
    6. left_wrist; 7. right_wrist; 8. left_hip; 9. right_hip; 10. left_knee;
    11. right_knee; 12. left_ankle; 13. right_ankle

Cấu trúc file ``labels/<seq>.mat``: parser chấp nhận HAI layout —
  (a) ``x``/``y`` dạng (T,13) kèm ``visibility`` (T,13) logical (ví dụ trên trang chủ),
  (b) ``joint_x``/``joint_y`` dạng (13,T) (README tar gốc) — visibility suy từ x>0 và y>0.
``fps = 30`` là GIẢ ĐỊNH (nhãn .mat không ghi fps; phiếu cho phép, ghi rõ trong báo cáo).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.io import loadmat

from fitcoach.data.manifest import ClipRecord
from fitcoach.paths import data_root

# 13 khớp theo nguyên văn trang chính thức (xác minh 2026-11-18 — xem docstring).
PENN_JOINTS = (
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Lớp gốc Penn Action → lớp chính đề tài (chỉ giữ 3 lớp; plank không có).
# Tên action gốc theo labels .mat THẬT: 'squat', 'pushup', 'jumping_jacks'
# (kiểm ngày 2026-11-18 — khác tên 'squats'/'push_ups' từng ghi trong đề xuất 02 §2).
MAP_LOP_PENN = {
    "squat": "squat",
    "pushup": "pushup",
    "jumping_jacks": "jumpingjack",
}

FPS_GIA_DINH = 30.0  # nhãn .mat không ghi fps — giả định theo phiếu


def _nhu_so(gia_tri) -> int:
    return int(np.asarray(gia_tri).ravel()[0])


def _nhu_chu(gia_tri) -> str:
    phan_tu = np.asarray(gia_tri).ravel()[0]
    return str(phan_tu.decode() if isinstance(phan_tu, bytes) else phan_tu)


def doc_nhan(duong_dan_mat: str | Path) -> dict:
    """Đọc một file ``labels/<seq>.mat`` → dict đã chuẩn hoá.

    Chấp nhận 2 layout, XÁC ĐỊNH THEO TÊN TRƯỜNG (không đoán theo shape — T=13 gây
    mơ hồ, checker tái hiện sai ở lần 1):
      (a) ``x``/``y`` dạng (T,13) kèm ``visibility`` (T,13) logical (ví dụ trang chủ);
      (b) ``joint_x``/``joint_y`` dạng (13,T) (README tar gốc) — LUÔN transpose;
          visibility suy từ x>0 & y>0 (0 = khớp không thấy).
    ``train`` trả bool (giá trị gốc == 1) theo hợp đồng; giá trị gốc 1/-1 giữ ở
    ``train_raw`` (-1 suy là test — bằng chứng ở báo cáo D04).
    ``bbox`` LUÔN (T,4): thiếu hàng so với nframes (dữ liệu thật có 2/2326 chuỗi, ví dụ
    1865: bbox (72,4) với nframes 73) thì ĐỆM NaN và trả ``bbox_valid`` (T,) bool đánh dấu
    hàng dữ liệu thật; dư hàng thì crop.
    """
    mat = loadmat(str(duong_dan_mat))
    mat = {k: v for k, v in mat.items() if not k.startswith("__")}

    nframes = _nhu_so(mat["nframes"]) if "nframes" in mat else None

    if "joint_x" in mat and "joint_y" in mat:
        x = np.asarray(mat["joint_x"])  # (13, T) — trục khớp đứng trước: LUÔN transpose
        y = np.asarray(mat["joint_y"])
        if nframes is None:
            nframes = x.shape[1]
        x, y = x.T, y.T
    elif "x" in mat and "y" in mat:
        x, y = np.asarray(mat["x"]), np.asarray(mat["y"])  # (T, 13) — giữ nguyên
        if nframes is None:
            nframes = x.shape[0]
    else:
        raise KeyError(f"Thiếu trường khớp (x/joint_x, y/joint_y): {duong_dan_mat}")

    if x.shape != (nframes, 13) or y.shape != (nframes, 13):
        raise ValueError(
            f"Kích thước khớp sai ({x.shape}, {y.shape}), kỳ vọng ({nframes}, 13): {duong_dan_mat}"
        )
    joints = np.stack([x, y], axis=-1).astype(np.float32)

    hien = mat.get("visibility")
    if hien is not None:
        hien = np.asarray(hien)
        if hien.shape != (nframes, 13):
            raise ValueError(f"Kích thước visibility sai {hien.shape}: {duong_dan_mat}")
        visibility = hien.astype(bool)
    else:
        visibility = (x > 0) & (y > 0)

    # bbox: giữ layout (T',4) như lưu trong file; thiếu hàng so với nframes → đệm NaN +
    # bbox_valid; dư hàng → crop. KHÔNG trả bbox ngắn hơn hợp đồng (T,4).
    bbox_raw = np.asarray(mat.get("bbox"))
    if bbox_raw.ndim != 2 or bbox_raw.shape[1] != 4:
        raise ValueError(f"Kích thước bbox sai {bbox_raw.shape}: {duong_dan_mat}")
    bbox = np.full((nframes, 4), np.nan, dtype=np.float32)
    so_hang_dung = min(nframes, bbox_raw.shape[0])
    bbox[:so_hang_dung] = bbox_raw[:so_hang_dung].astype(np.float32)
    bbox_valid = np.zeros(nframes, dtype=bool)
    bbox_valid[:so_hang_dung] = True

    dims_raw = np.asarray(mat.get("dimensions"))
    dimensions: int | list[int] = (
        int(dims_raw.ravel()[0]) if dims_raw.size == 1
        else [int(v) for v in dims_raw.ravel()]
    )

    train_raw = _nhu_so(mat["train"]) if "train" in mat else None
    return {
        "action": _nhu_chu(mat["action"]) if "action" in mat else "",
        "pose": _nhu_chu(mat["pose"]) if "pose" in mat and np.asarray(mat["pose"]).dtype.kind in "US"
        else (_nhu_so(mat["pose"]) if "pose" in mat else None),
        # Giá trị gốc của cờ train trong dữ liệu thật: 1 hoặc -1 (không có 0 — khảo sát
        # 2026-11-18 trên 2326 label). -1 được suy là TEST: split 1/-1 trên 554 chuỗi
        # 3 lớp = 274/280 ≈ 50/50, khớp mô tả "official 50% test split" của bản sao
        # Penn Action trên HuggingFace; ghi giả định vào báo cáo task D04.
        "train_raw": train_raw,
        "train": (train_raw == 1) if train_raw is not None else None,
        "official_split": "train" if train_raw == 1 else "test",
        "nframes": nframes,
        "dimensions": dimensions,
        "bbox": bbox,
        "bbox_valid": bbox_valid,
        "joints": joints,
        "visibility": visibility,
    }


def load_sequence(seq_id: str, root: str | Path | None = None) -> dict:
    """Đọc một chuỗi Penn Action từ ``root`` (mặc định FITCOACH_DATA/raw/penn_action).

    Trả về dict gồm mọi trường của :func:`doc_nhan` cộng ``frames``: list[Path] các khung
    đã sắp theo tên, ``seq_id``, ``label`` (lớp chính nếu thuộc MAP_LOP_PENN, else None).
    """
    goc = Path(root) if root is not None else data_root() / "raw" / "penn_action"
    du_lieu = doc_nhan(goc / "labels" / f"{seq_id}.mat")
    thu_muc_khung = goc / "frames" / seq_id
    du_lieu["frames"] = sorted(thu_muc_khung.iterdir()) if thu_muc_khung.is_dir() else []
    du_lieu["seq_id"] = seq_id
    du_lieu["label"] = MAP_LOP_PENN.get(du_lieu["action"])
    return du_lieu


def build_records(root: str | Path | None = None) -> list[ClipRecord]:
    """Dựng ClipRecord cho mọi chuỗi thuộc 3 lớp (action ∈ MAP_LOP_PENN).

    group = "penn:<seq>"; path = "raw/penn_action/frames/<seq>" (tương đối
    FITCOACH_DATA); fps = FPS_GIA_DINH (30 — giả định, nhãn không ghi);
    official_split = "train"/"test" từ cờ train.
    """
    goc = Path(root) if root is not None else data_root() / "raw" / "penn_action"
    thu_muc_nhan = goc / "labels"
    if not thu_muc_nhan.is_dir():
        raise FileNotFoundError(f"Không có thư mục labels Penn Action: {thu_muc_nhan}")
    records: list[ClipRecord] = []
    for file_nhan in sorted(thu_muc_nhan.glob("*.mat")):
        nhan = doc_nhan(file_nhan)
        lop = MAP_LOP_PENN.get(nhan["action"])
        if lop is None:
            continue  # chỉ giữ 3 lớp chính
        seq = file_nhan.stem
        records.append(
            ClipRecord(
                clip_id=f"penn:{seq}",
                source="penn_action",
                label=lop,
                variant="",
                group=f"penn:{seq}",
                path=f"raw/penn_action/frames/{seq}",
                fps=FPS_GIA_DINH,
                n_frames=nhan["nframes"],
                width=0,  # trường dimensions không cho biết rõ (w,h) — chưa suy (báo cáo)
                height=0,
                has_keypoints=True,
                official_split=nhan["official_split"],
            )
        )
    return records


def dem_theo_lop(records: Sequence[ClipRecord]) -> dict[str, dict]:
    """Thống kê theo lớp: số chuỗi train/test, tổng khung (dùng cho stats JSON)."""
    ket_qua: dict[str, dict] = {}
    for r in records:
        so = ket_qua.setdefault(
            r.label, {"so_train": 0, "so_test": 0, "tong_khung": 0}
        )
        so["tong_khung"] += r.n_frames
        if r.official_split == "train":
            so["so_train"] += 1
        else:
            so["so_test"] += 1
    return ket_qua
