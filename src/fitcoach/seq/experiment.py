"""Thí nghiệm S1/S1b — so sánh model nhận dạng bài tập trên keypoint (A04, A06).

Quy trình (đề xuất 03 §4 — luật cứng R-19/R-20/R-22/R-23):

1. Nạp MỘT hoặc NHIỀU manifest + cache keypoint (A02) → ``build_features`` (A01)
   → cửa sổ ``sliding_windows``; **đặc trưng tính MỘT LẦN** dùng lại cho mọi
   model/fold/seed. ST-GCN đi đường riêng: khung xương ĐÃ chuẩn hoá (B, T, 17, 3).
   A06: lọc clip ít người (``ty_le_nguoi_toi_thieu``), so cặp hai nguồn pose
   (``cache_doi_chung``), chỉ số chuyển động từng cửa sổ (``chi_so_chuyen_dong``).
2. Chia **theo group** (người/nhóm quay) 5 fold × 3 seed bằng
   ``fitcoach.data.split.group_kfold`` (chỉ trên clip ĐỦ dữ liệu); trong mỗi fold
   train, tách val **theo group** (GroupShuffleSplit); kiểm tra không rò group ở
   MỌI cặp tập (train/val/test). A06: tuỳ chọn bỏ cửa sổ "đứng yên" của đoạn tập
   QEVD **chỉ khỏi train/val** (``bo_cua_so_dung_yen``), test giữ nhãn gốc.
3. Train model DL theo **epoch** (A04, giữ nguyên) hoặc theo **ngân sách bước**
   (A06: cùng số ``optimizer.step()`` cho mọi model DL, đánh giá val định kỳ, giữ
   trọng số tốt nhất); 4 baseline sklearn; dự đoán clip = **trung bình xác suất
   cửa sổ**. Metric clip + metric cửa sổ + tách theo nguồn + hai tỉ lệ lỗi
   "không tập" cho app.
4. Tổng hợp mean ± std + CI95 (phân phối t, df = số lần chạy − 1) trên fold×seed,
   kèm giá trị từng lần chạy.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from scipy import stats as scipy_stats

from fitcoach import LOP_KHONG_TAP
from fitcoach.data.manifest import ClipRecord, read_manifest
from fitcoach.data.split import CAC_CACH_CHIA_FOLD
from fitcoach.paths import data_root
from fitcoach.seq import baselines as bl
from fitcoach.seq import models as mq
from fitcoach.seq.features import build_features, normalize_skeleton, sliding_windows
from fitcoach.video.io import resample_indices

CAC_MODEL_DL = ("gru", "lstm", "tcn", "transformer", "stgcn")
CAC_MODEL_BASELINE = ("majority", "centroid", "knn", "rf")

# Lý do bỏ clip (A06 mục 1) — ghi theo (source, label, lý do).
LY_DO_THIEU_CACHE = "thieu_cache"
LY_DO_IT_NGUOI = "it_nguoi"
LY_DO_QUA_NGAN = "qua_ngan"
LY_DO_KHONG_CHUAN_HOA = "khong_chuan_hoa"
# Clip đủ ở cache chính nhưng bị loại ở cache đối chứng → "doi_chung_<lý do>".
TIEN_TO_DOI_CHUNG = "doi_chung_"

# Cửa sổ có người ở ít hơn tỉ lệ này thì không đo chỉ số chuyển động (NaN) —
# cùng điều kiện leader dùng khi khảo sát (reports/tasks/A06.md).
TY_LE_NGUOI_DO_CHUYEN_DONG = 0.8
NGUONG_DUNG_YEN_MAC_DINH = 0.02


@dataclass
class DuLieuWindows:
    """Đặc trưng cửa sổ đã tính MỘT lần cho toàn bộ thí nghiệm."""

    X: np.ndarray  # (N, W, F) float32 — đặc trưng coords+angles
    X_gcn: np.ndarray  # (N, W, 17, 3) float32 — khung xương chuẩn hoá cho ST-GCN
    y: np.ndarray  # (N,) int — nhãn lớp (mã hoá theo thứ tự cac_lop)
    groups: np.ndarray  # (N,) str — group của clip chứa cửa sổ
    clip_of_window: np.ndarray  # (N,) int — chỉ số clip (trong records_du)
    cac_lop: tuple[str, ...]  # thứ tự lớp → chỉ số nhãn
    so_clip_bo_qua: int  # tổng clip bị bỏ (mọi lý do)
    so_nan_thay_the: int  # số giá trị NaN đã thay bằng 0 (góc thiếu tin cậy)
    W: int
    F: int
    # A06 — mặc định rỗng để code/test A04 tạo DuLieuWindows cũ vẫn chạy
    sources: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))
    chuyen_dong: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bo_qua_chi_tiet: dict = field(default_factory=dict)  # "source|label|lý do" → số clip


def ten_an_toan_cache(clip_id: str) -> str:
    """Tên file cache của clip (cùng quy tắc với A02: [A-Za-z0-9._-])."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(clip_id))


def _kiem_tra_khong_ro_nhom(
    nhom_a: set[str], nhom_b: set[str], ten_a: str, ten_b: str
) -> None:
    """Cặp tập không được chia sẻ group nào (R-19) — vi phạm → AssertionError."""
    roi = nhom_a & nhom_b
    if roi:
        raise AssertionError(f"Rò rỉ group giữa {ten_a} và {ten_b}: {sorted(roi)[:5]}")


# ------------------------------------------------------------ nạp manifest ----


def _duong_manifest(duong: str | Path) -> Path:
    """Manifest tương đối → tính từ FITCOACH_DATA (cùng gốc với cache — checker A04
    lần 2: hard-code E:/ làm manifest và cache có thể ra hai nguồn khác nhau)."""
    p = Path(duong)
    return p if p.is_absolute() else data_root() / p


def nap_records(cac_manifest) -> list[ClipRecord]:
    """Đọc một hoặc nhiều manifest, nối records THEO THỨ TỰ (A06 mục 1).

    - ``clip_id`` trùng giữa các manifest (hoặc trong một manifest) → ``ValueError``.
    - Một group có ``source`` khác nhau → ``ValueError``: tránh vô tình ghép hai
      người khác bộ dữ liệu vào cùng group (vd hai bộ đều dùng tên "g01").
    """
    if isinstance(cac_manifest, (str, Path)):
        cac_manifest = [cac_manifest]
    records: list[ClipRecord] = []
    da_thay: dict[str, Path] = {}
    nguon_cua_nhom: dict[str, str] = {}
    for duong in cac_manifest:
        p = _duong_manifest(duong)
        for r in read_manifest(p):
            if r.clip_id in da_thay:
                raise ValueError(
                    f"clip_id trùng {r.clip_id!r}: có ở {da_thay[r.clip_id]} và {p}"
                )
            da_thay[r.clip_id] = p
            nguon_cu = nguon_cua_nhom.setdefault(r.group, r.source)
            if nguon_cu != r.source:
                raise ValueError(
                    f"group {r.group!r} xuất hiện với hai source khác nhau: "
                    f"{nguon_cu!r} và {r.source!r}"
                )
            records.append(r)
    return records


# ------------------------------------------------------ chỉ số chuyển động ----


def _chieu_dai_than(kps17: np.ndarray) -> np.ndarray:
    """Khoảng cách giữa-vai → giữa-hông từng khung (cùng định nghĩa normalize_skeleton)."""
    giua_vai = 0.5 * (kps17[:, 5, :2] + kps17[:, 6, :2])
    giua_hong = 0.5 * (kps17[:, 11, :2] + kps17[:, 12, :2])
    return np.linalg.norm(giua_vai - giua_hong, axis=1)


def chi_so_chuyen_dong(
    kps17: np.ndarray,
    detected: np.ndarray,
    boxes: np.ndarray | None = None,
    ty_le_nguoi_toi_thieu: float = TY_LE_NGUOI_DO_CHUYEN_DONG,
) -> float:
    """Chỉ số chuyển động của MỘT cửa sổ (A06 mục 1b).

    = trung bình (qua 17 khớp × x, y) độ lệch chuẩn theo thời gian của toạ độ khớp
    (chỉ khung có người), chia cho thước đo cỡ người:

    - có ``boxes`` (cache N1, x1 y1 x2 y2): chiều cao hộp TRUNG VỊ;
    - không có (cache MediaPipe): chiều dài thân TRUNG VỊ (giữa-vai → giữa-hông,
      như ``normalize_skeleton``). Thân ≈ 1/3 chiều cao người nên chỉ số theo
      thước này lớn hơn khoảng 3 lần — ngưỡng 0,02 được đo với hộp; bộ lọc chỉ
      áp cho QEVD (cache N1 có hộp) nên không ảnh hưởng.

    Trả về NaN khi cửa sổ có người ở < ``ty_le_nguoi_toi_thieu`` khung, hoặc thước
    đo không dương.
    """
    kps17 = np.asarray(kps17, dtype=np.float64)
    co = np.asarray(detected, dtype=bool)
    if len(co) == 0 or co.mean() < ty_le_nguoi_toi_thieu or co.sum() < 2:
        return float("nan")
    xy = kps17[co, :, :2]
    if boxes is not None:
        hop = np.asarray(boxes, dtype=np.float64)[co]
        thuoc = float(np.median(hop[:, 3] - hop[:, 1]))
    else:
        thuoc = float(np.median(_chieu_dai_than(kps17[co])))
    if not np.isfinite(thuoc) or thuoc <= 0:
        return float("nan")
    return float(xy.std(axis=0).mean() / thuoc)


# ---------------------------------------------------------- đọc một clip ----


def _doc_clip(
    file_npz: Path,
    ty_le_nguoi_toi_thieu: float,
    fps_muc_tieu: float,
    kind: str,
    win_s: float,
    hop_s: float,
) -> tuple[str | None, dict | None]:
    """Đọc + kiểm một clip → ``(lý do bỏ hoặc None, dữ liệu đã resample hoặc None)``.

    Thứ tự kiểm cố định: thiếu cache → ít người → quá ngắn → không chuẩn hoá được.
    Dùng cho cả cache chính lẫn cache đối chứng (cùng tiêu chí).
    """
    if not file_npz.exists() or file_npz.stat().st_size == 0:
        return LY_DO_THIEU_CACHE, None
    with np.load(file_npz, allow_pickle=False) as z:
        kps17 = np.asarray(z["kps17"], dtype=np.float32)
        fps = float(z["fps"])
        detected = (
            np.asarray(z["detected"], dtype=bool)
            if "detected" in z.files
            else np.ones(len(kps17), dtype=bool)
        )
        boxes = np.asarray(z["boxes"], dtype=np.float32) if "boxes" in z.files else None
    # tỉ lệ khung có người tính trên khung GỐC (trước resample)
    ty_le_nguoi = float(detected.mean()) if len(detected) else 0.0
    if ty_le_nguoi < ty_le_nguoi_toi_thieu:
        return LY_DO_IT_NGUOI, None
    chi_so = resample_indices(len(kps17), fps, fps_muc_tieu)
    kps17_mau = kps17[chi_so]  # resample về fps_muc_tieu (lấy mẫu đều)
    try:
        feat, _ = build_features(kps17_mau, fps_muc_tieu, kind)
        cua_so, _ = sliding_windows(feat, fps_muc_tieu, win_s=win_s, hop_s=hop_s)
        if cua_so.shape[0] == 0:
            return LY_DO_QUA_NGAN, None
        kps_chuan = normalize_skeleton(kps17_mau)
    except ValueError:
        # clip không chuẩn hoá được (vd không thấy người ở ≥ nửa khung → chiều dài
        # thân trung vị = 0 — clip 0% người của A02) → bỏ, không dừng thí nghiệm
        return LY_DO_KHONG_CHUAN_HOA, None
    return None, {
        "kps17": kps17_mau,
        "detected": detected[chi_so],
        "boxes": boxes[chi_so] if boxes is not None else None,
        "cua_so": cua_so,
        "kps_chuan": kps_chuan,
        "ty_le_nguoi": ty_le_nguoi,
    }


def _chuyen_dong_cac_cua_so(du: dict, win_s: float, hop_s: float, fps: float) -> np.ndarray:
    """Chỉ số chuyển động cho từng cửa sổ của clip — cùng lưới cửa sổ với đặc trưng."""
    T = len(du["kps17"])
    W = int(round(win_s * fps))
    buoc = int(round(hop_s * fps))
    ket_qua = []
    for s in range(0, T - W + 1, buoc):
        hop = du["boxes"][s : s + W] if du["boxes"] is not None else None
        ket_qua.append(
            chi_so_chuyen_dong(du["kps17"][s : s + W], du["detected"][s : s + W], hop)
        )
    return np.asarray(ket_qua, dtype=np.float64)


def nap_windows(
    duong_manifest,
    out_name: str,
    kind: str,
    win_s: float,
    hop_s: float,
    fps_muc_tieu: float = 25.0,
    in_tien_do: bool = True,
    ty_le_nguoi_toi_thieu: float = 0.0,
    cache_doi_chung: str | None = None,
) -> tuple[DuLieuWindows, list[ClipRecord]]:
    """Nạp manifest (một đường dẫn hoặc list) + cache keypoint → đặc trưng cửa sổ.

    ``fps_muc_tieu``: resample clip về cùng một fps (mặc định 25) bằng
    ``resample_indices`` (A01) trước khi build features — UCF101 có 2 fps gốc
    (25.0 và 29.97) nên không resample thì W cửa sổ lệch nhau giữa các clip.

    A06:
    - ``ty_le_nguoi_toi_thieu``: bỏ clip có tỉ lệ khung có người (``detected``) dưới
      ngưỡng, TRƯỚC khi chia fold (0 = không lọc, như A04).
    - ``cache_doi_chung``: chỉ giữ clip đủ điều kiện ở CẢ cache này lẫn cache đối
      chứng (cùng tiêu chí) → hai lần chạy đổi vai hai cache dùng đúng cùng tập clip.

    Trả về ``(du_lieu, records_du)``: ``records_du`` = các clip ĐỦ dữ liệu, đúng thứ
    tự; ``du_lieu.clip_of_window`` trỏ vào ``records_du``. Mọi clip bị bỏ được đếm
    theo ``source|label|lý do`` trong ``du_lieu.bo_qua_chi_tiet``.
    """
    from fitcoach.paths import cache_dir

    records = nap_records(duong_manifest)
    thu_muc = cache_dir(out_name)
    thu_muc_doi_chung = cache_dir(cache_doi_chung) if cache_doi_chung else None
    cac_X: list[np.ndarray] = []
    cac_Xg: list[np.ndarray] = []
    cac_y: list[int] = []
    cac_nhom: list[str] = []
    cac_nguon: list[str] = []
    cac_clip: list[int] = []
    cac_cd: list[np.ndarray] = []
    records_du: list[ClipRecord] = []
    cac_lop = tuple(sorted({r.label for r in records}))
    bo_qua: Counter = Counter()
    for r in records:
        ten_file = ten_an_toan_cache(r.clip_id) + ".npz"
        ly_do, du = _doc_clip(
            thu_muc / ten_file, ty_le_nguoi_toi_thieu, fps_muc_tieu, kind, win_s, hop_s
        )
        if ly_do is None and thu_muc_doi_chung is not None:
            ly_do_kia, _ = _doc_clip(
                thu_muc_doi_chung / ten_file,
                ty_le_nguoi_toi_thieu,
                fps_muc_tieu,
                kind,
                win_s,
                hop_s,
            )
            if ly_do_kia is not None:
                ly_do = TIEN_TO_DOI_CHUNG + ly_do_kia
        if ly_do is not None:
            bo_qua[f"{r.source}|{r.label}|{ly_do}"] += 1
            continue
        cua_so = du["cua_so"]
        kps_chuan = du["kps_chuan"]
        # sliding_windows (A01) nhận 2D — làm phẳng (T, 17×3) rồi reshape lại:
        # cửa sổ là lát cắt khung liên tiếp nên reshape không đổi nội dung
        kps_phang = kps_chuan.reshape(kps_chuan.shape[0], -1)
        cua_so_gcn_phang, _ = sliding_windows(
            kps_phang, fps_muc_tieu, win_s=win_s, hop_s=hop_s
        )
        cua_so_gcn = cua_so_gcn_phang.reshape(
            cua_so_gcn_phang.shape[0], cua_so_gcn_phang.shape[1], 17, 3
        )
        n = cua_so.shape[0]
        cac_X.append(cua_so)
        cac_Xg.append(cua_so_gcn.astype(np.float32))
        cac_cd.append(_chuyen_dong_cac_cua_so(du, win_s, hop_s, fps_muc_tieu))
        cac_y += [cac_lop.index(r.label)] * n
        cac_nhom += [r.group] * n
        cac_nguon += [r.source] * n
        cac_clip += [len(records_du)] * n
        records_du.append(r)
        if in_tien_do and len(records_du) % 50 == 0:
            print(f"  nạp windows: {len(records_du)} clip...", flush=True)
    if not cac_X:
        raise RuntimeError("Không nạp được cửa sổ nào từ cache keypoint")
    X = np.concatenate(cac_X, axis=0).astype(np.float32)
    X_gcn = np.concatenate(cac_Xg, axis=0).astype(np.float32)
    # NaN (góc thiếu tin cậy < 0.3 từ A01) → 0 TRƯỚC khi vào model DL: 0 × NaN
    # = NaN trong loss làm tham số thành NaN → model dự đoán hằng (bị bắt khi
    # chạy thật S1 lần 1). window_stats của baselines cũng bỏ NaN nên nhất quán.
    so_nan = int(np.isnan(X).sum()) + int(np.isnan(X_gcn).sum())
    X = np.where(np.isnan(X), np.float32(0.0), X)
    X_gcn = np.where(np.isnan(X_gcn), np.float32(0.0), X_gcn)
    du_lieu = DuLieuWindows(
        X=X,
        X_gcn=X_gcn,
        y=np.asarray(cac_y, dtype=np.int64),
        groups=np.asarray(cac_nhom),
        clip_of_window=np.asarray(cac_clip, dtype=np.int64),
        cac_lop=cac_lop,
        so_clip_bo_qua=int(sum(bo_qua.values())),
        so_nan_thay_the=so_nan,
        W=int(cac_X[0].shape[1]),
        F=int(cac_X[0].shape[2]),
        sources=np.asarray(cac_nguon),
        chuyen_dong=np.concatenate(cac_cd),
        bo_qua_chi_tiet=dict(sorted(bo_qua.items())),
    )
    return du_lieu, records_du


def sha256_cach_chia(cac_fold: list[dict]) -> str:
    """SHA-256 của cách chia (seed, fold, danh sách group test) — so nhanh hai lần chạy
    có cùng fold không (KINH_NGHIEM mục F: local và Kaggle khác fold mà không biết)."""
    chuoi = "\n".join(
        f"{d['seed']}|{d['fold']}|{','.join(sorted(d['nhom_test']))}"
        for d in sorted(cac_fold, key=lambda d: (d["seed"], d["fold"]))
    )
    return hashlib.sha256(chuoi.encode("utf-8")).hexdigest()


def sha256_danh_sach_clip(records: list[ClipRecord]) -> str:
    """sha256 của danh sách clip_id ĐÃ SẮP XẾP (nối bằng xuống dòng) — so hai lần chạy."""
    noi = "\n".join(sorted(r.clip_id for r in records))
    return hashlib.sha256(noi.encode("utf-8")).hexdigest()


# ------------------------------------------------------ cửa sổ đứng yên ----


def mask_cua_so_dung_yen(du_lieu: DuLieuWindows, cau_hinh: dict | None) -> np.ndarray:
    """Cửa sổ BỊ BỎ KHỎI TRAIN do "đứng yên" (A06 mục 1b); tắt → toàn False.

    Điều kiện: source ∈ ``nguon`` VÀ lớp không phải ``khong_tap`` VÀ chỉ số chuyển
    động hữu hạn < ``nguong``. Cửa sổ không đo được (NaN) không bị bỏ.
    """
    N = len(du_lieu.y)
    if not cau_hinh:
        return np.zeros(N, dtype=bool)
    nguong = float(cau_hinh.get("nguong", NGUONG_DUNG_YEN_MAC_DINH))
    nguon = set(cau_hinh.get("nguon", []))
    la_tap = np.ones(N, dtype=bool)
    if LOP_KHONG_TAP in du_lieu.cac_lop:
        la_tap = du_lieu.y != du_lieu.cac_lop.index(LOP_KHONG_TAP)
    cd = du_lieu.chuyen_dong
    with np.errstate(invalid="ignore"):
        dung_yen = np.isfinite(cd) & (cd < nguong)
    return np.isin(du_lieu.sources, list(nguon)) & la_tap & dung_yen


def thong_ke_dung_yen(du_lieu: DuLieuWindows, nguong: float) -> dict:
    """Tỉ lệ cửa sổ đứng yên theo ``source|label`` (luôn ghi, kể cả khi tắt lọc)."""
    ra: dict[str, dict] = {}
    for nguon in sorted(set(du_lieu.sources.tolist())):
        for k, lop in enumerate(du_lieu.cac_lop):
            m = (du_lieu.sources == nguon) & (du_lieu.y == k)
            if not m.any():
                continue
            cd = du_lieu.chuyen_dong[m]
            do_duoc = np.isfinite(cd)
            so_do = int(do_duoc.sum())
            ra[f"{nguon}|{lop}"] = {
                "so_cua_so": int(m.sum()),
                "so_cua_so_do_duoc": so_do,
                "ty_le_dung_yen": (
                    round(float((cd[do_duoc] < nguong).mean()), 6) if so_do else None
                ),
            }
    return ra


# ----------------------------------------------------------- chia + metric ----


def _mask_cua_clip(clip_of_window: np.ndarray, cac_clip: np.ndarray) -> np.ndarray:
    """Mask cửa sổ thuộc tập hợp clip cho trước."""
    return np.isin(clip_of_window, cac_clip)


def _chia_val_theo_nhom(
    records_du: list[ClipRecord], idx_train_clip: np.ndarray, val_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Tách fold-train clip thành (train nội, val nội) THEO GROUP.

    GroupShuffleSplit 1 lượt, test_size = val_frac; nếu val rỗng (ít group) →
    chuyển 1 clip cuối thành val để vẫn dừng sớm được.
    """
    nhom_train = np.asarray([records_du[i].group for i in idx_train_clip])
    bo_chia = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    idx_noi, idx_val = next(
        bo_chia.split(np.zeros((len(idx_train_clip), 1)), groups=nhom_train)
    )
    if len(idx_val) == 0:
        idx_val = np.asarray([len(idx_train_clip) - 1])
        idx_noi = idx_noi[idx_noi != len(idx_train_clip) - 1]
    return idx_train_clip[idx_noi], idx_train_clip[idx_val]


def _du_bao_clip(proba: np.ndarray, clip_of_window: np.ndarray, so_clip: int) -> np.ndarray:
    """Trung bình xác suất cửa sổ của mỗi clip → xác suất clip (so_clip, số lớp)."""
    so_lop = proba.shape[1]
    tong = np.zeros((so_clip, so_lop), dtype=np.float64)
    bo_dem = np.zeros(so_clip, dtype=np.int64)
    np.add.at(tong, clip_of_window, proba)
    np.add.at(bo_dem, clip_of_window, 1)
    bo_dem = np.maximum(bo_dem, 1)
    return tong / bo_dem[:, None]


def _metric_clip(y_true: np.ndarray, y_pred: np.ndarray, cac_lop: tuple[str, ...]) -> dict:
    """Metric clip: accuracy, macro-F1 (các lớp có mặt), recall + precision từng lớp,
    ma trận nhầm lẫn."""
    lop_co_mat = sorted(set(y_true.tolist()))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, labels=lop_co_mat, average="macro", zero_division=0))
    recall = recall_score(y_true, y_pred, labels=lop_co_mat, average=None, zero_division=0)
    precision = precision_score(
        y_true, y_pred, labels=lop_co_mat, average=None, zero_division=0
    )
    ma_tran = confusion_matrix(y_true, y_pred, labels=list(range(len(cac_lop))))
    return {
        "accuracy": acc,
        "f1_macro": f1,
        "recall_theo_lop": {cac_lop[k]: float(v) for k, v in zip(lop_co_mat, recall)},
        "precision_theo_lop": {cac_lop[k]: float(v) for k, v in zip(lop_co_mat, precision)},
        "ma_tran_nham_lan": ma_tran.tolist(),
    }


def f1_cua_so(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-F1 MỨC CỬA SỔ (không gộp clip) trên các lớp có mặt trong y_true."""
    lop_co_mat = sorted(set(np.asarray(y_true).tolist()))
    return float(
        f1_score(y_true, y_pred, labels=lop_co_mat, average="macro", zero_division=0)
    )


def ty_le_loi_khong_tap(
    y_true: np.ndarray, y_pred: np.ndarray, cac_lop: tuple[str, ...]
) -> dict:
    """Hai tỉ lệ lỗi mức cửa sổ cho app (A06 mục 3); None khi không tính được.

    - ``ty_le_khong_tap_bi_doan_la_tap``: trong cửa sổ khong_tap, tỉ lệ bị đoán
      thành MỘT bài tập bất kỳ (app sẽ đếm rep sai).
    - ``ty_le_tap_bi_doan_la_khong_tap``: trong cửa sổ bài tập, tỉ lệ bị đoán là
      khong_tap (app sẽ bỏ sót).
    """
    if LOP_KHONG_TAP not in cac_lop:
        return {"ty_le_khong_tap_bi_doan_la_tap": None, "ty_le_tap_bi_doan_la_khong_tap": None}
    k = cac_lop.index(LOP_KHONG_TAP)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    la_nghi = y_true == k
    return {
        "ty_le_khong_tap_bi_doan_la_tap": (
            float((y_pred[la_nghi] != k).mean()) if la_nghi.any() else None
        ),
        "ty_le_tap_bi_doan_la_khong_tap": (
            float((y_pred[~la_nghi] == k).mean()) if (~la_nghi).any() else None
        ),
    }


def metric_theo_nguon(
    y_true_clip: np.ndarray, y_pred_clip: np.ndarray, nguon_clip: np.ndarray
) -> dict:
    """Accuracy + macro-F1 mức clip riêng từng ``source`` (lớp có mặt trong nguồn đó)."""
    ra: dict[str, dict] = {}
    nguon_clip = np.asarray(nguon_clip)
    for nguon in sorted(set(nguon_clip.tolist())):
        m = nguon_clip == nguon
        yt, yp = np.asarray(y_true_clip)[m], np.asarray(y_pred_clip)[m]
        ra[nguon] = {
            "accuracy": float(accuracy_score(yt, yp)),
            "f1_macro": float(
                f1_score(yt, yp, labels=sorted(set(yt.tolist())), average="macro", zero_division=0)
            ),
            "so_clip": int(m.sum()),
        }
    return ra


def _tong_hop_n(cac_gia_tri: list[float]) -> dict:
    """Tổng hợp một chỉ số: mean ± std (ddof=1) ± CI95 (phân phối t, df = n − 1).

    Dùng chung cho mọi model/metric — test kiểm với giá trị kỳ vọng viết tay
    (không self-test bằng chính scipy như lần giao 1).
    """
    arr = np.asarray(cac_gia_tri, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95": None}
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    t_q = float(scipy_stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    ci95 = t_q * std / float(np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(float(arr.mean()), 6),
        "std": round(std, 6),
        "ci95": round(ci95, 6),
    }


# ------------------------------------------------------------- train DL ----


def trong_so_can_bang(y: np.ndarray, so_lop: int) -> np.ndarray:
    """Weight lớp = nghịch đảo tần suất (công thức ``balanced`` của sklearn).

    ``w_c = N / (K × n_c)`` với K = số lớp CÓ MẶT trong y; lớp vắng → weight 0
    (không có mẫu nào nên không ảnh hưởng loss).
    """
    y = np.asarray(y, dtype=np.int64)
    dem = np.bincount(y, minlength=so_lop).astype(np.float64)
    co_mat = dem > 0
    w = np.zeros(so_lop, dtype=np.float64)
    w[co_mat] = len(y) / (co_mat.sum() * dem[co_mat])
    return w


def chon_thiet_bi(ten: str = "cpu") -> torch.device:
    """``cpu | cuda | auto`` → torch.device; ``cuda`` khi không có GPU → RuntimeError."""
    ten = str(ten or "cpu").lower()
    if ten == "auto":
        ten = "cuda" if torch.cuda.is_available() else "cpu"
    if ten == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("thiet_bi=cuda nhưng torch không thấy GPU")
    if ten not in ("cpu", "cuda"):
        raise ValueError(f"thiet_bi phải là cpu | cuda | auto, nhận {ten!r}")
    return torch.device(ten)


def _train_dl(
    model: torch.nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val_clip: np.ndarray,
    clip_of_window_val: np.ndarray,
    clip_val: np.ndarray,
    cfg: dict,
    seed: int,
) -> tuple[torch.nn.Module, int, int, float]:
    """Train model DL theo EPOCH (A04, giữ nguyên): Adam + early stopping theo
    macro-F1 val (clip level).

    Trả về (model trọng số tốt nhất, số epoch đã chạy, **số bước tối ưu đã làm**,
    thời gian giây). Chế độ ngân sách bước của A06: ``_train_dl_ngan_sach``.
    """
    max_epochs = int(cfg.get("epochs", 8))
    batch = int(cfg.get("batch", 128))
    lr = float(cfg.get("lr", 1e-3))
    patience = int(cfg.get("patience", 2))
    rng = np.random.default_rng([seed, 777])
    bo_toi_uu = torch.optim.Adam(model.parameters(), lr=lr)
    ham_loi = torch.nn.CrossEntropyLoss()
    tot_nhat = (-1.0, None, 0)  # (f1_val, state_dict, epoch đạt được)
    bat_dau = time.perf_counter()
    so_epoch_da_chay = 0
    so_buoc = 0
    so_clip_val = int(clip_val.max()) + 1 if len(clip_val) else 1
    for epoch in range(max_epochs):
        model.train()
        thu_tu = rng.permutation(len(y_tr))
        for i in range(0, len(y_tr), batch):
            idx = thu_tu[i : i + batch]
            loi = ham_loi(model(X_tr[idx]), y_tr[idx])
            bo_toi_uu.zero_grad()
            loi.backward()
            bo_toi_uu.step()
            so_buoc += 1
        so_epoch_da_chay = epoch + 1
        model.eval()
        with torch.no_grad():
            proba_val = torch.softmax(model(X_val), dim=1).numpy()
        proba_clip = _du_bao_clip(proba_val, clip_of_window_val, so_clip_val)
        y_pred = proba_clip[clip_val].argmax(axis=1)
        f1_val = f1_score(
            y_val_clip,
            y_pred,
            labels=sorted(set(y_val_clip.tolist())),
            average="macro",
            zero_division=0,
        )
        if f1_val > tot_nhat[0]:
            tot_nhat = (
                f1_val,
                {k: v.clone() for k, v in model.state_dict().items()},
                epoch + 1,
            )
        elif epoch + 1 - tot_nhat[2] >= patience:
            break
    if tot_nhat[1] is not None:
        model.load_state_dict(tot_nhat[1])
    return model, so_epoch_da_chay, so_buoc, time.perf_counter() - bat_dau


def _train_dl_ngan_sach(
    model: torch.nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    danh_gia_val: Callable[[torch.nn.Module], float],
    cfg: dict,
    seed: int,
    thiet_bi: torch.device | str = "cpu",
    trong_so_lop: np.ndarray | None = None,
) -> dict:
    """Train model DL theo NGÂN SÁCH BƯỚC (A06 mục 2).

    - Chạy tối đa ``ngan_sach_buoc`` lần ``optimizer.step()`` (Adam, ``lr``).
    - Batch lấy theo vòng: hết một lượt dữ liệu thì xáo lại (rng seed cố định).
    - Sau mỗi ``danh_gia_moi`` bước gọi ``danh_gia_val(model)`` (điểm càng cao càng
      tốt — macro-F1 clip val); giữ trọng số của lần đánh giá TỐT NHẤT (hoà → giữ
      lần sớm hơn). Số lần đánh giá = ``ngan_sach_buoc // danh_gia_moi`` khi không
      dừng sớm.
    - ``dung_som_sau_lan_danh_gia`` > 0: dừng khi ngần ấy lần đánh giá liên tiếp
      không cải thiện, nhưng chỉ khi đã chạy ≥ ``buoc_toi_thieu`` bước.
    - ``trong_so_lop``: weight CrossEntropy (None = không weight).

    X_tr/y_tr nằm ở CPU; mỗi batch chuyển sang ``thiet_bi`` (đủ cho GPU 4 GB).
    Trả về dict: model (trọng số tốt nhất, ở ``thiet_bi``), buoc_tot_nhat,
    tong_buoc, so_lan_danh_gia, f1_val_tot_nhat, thoi_gian.
    """
    ngan_sach = int(cfg["ngan_sach_buoc"])
    danh_gia_moi = max(1, int(cfg.get("danh_gia_moi", 50)))
    kien_nhan = int(cfg.get("dung_som_sau_lan_danh_gia", 0))
    buoc_toi_thieu = int(cfg.get("buoc_toi_thieu", 0))
    batch = int(cfg.get("batch", 128))
    lr = float(cfg.get("lr", 1e-3))
    thiet_bi = torch.device(thiet_bi)

    model.to(thiet_bi)
    rng = np.random.default_rng([seed, 777])
    bo_toi_uu = torch.optim.Adam(model.parameters(), lr=lr)
    w = None
    if trong_so_lop is not None:
        w = torch.as_tensor(np.asarray(trong_so_lop), dtype=torch.float32, device=thiet_bi)
    ham_loi = torch.nn.CrossEntropyLoss(weight=w)

    bat_dau = time.perf_counter()
    n = len(y_tr)
    thu_tu = rng.permutation(n)
    vi_tri = 0
    tot_nhat_f1, tot_nhat_state, buoc_tot_nhat = -float("inf"), None, 0
    so_lan_danh_gia = 0
    lan_khong_cai_thien = 0
    tong_buoc = 0
    while tong_buoc < ngan_sach:
        if vi_tri >= n:  # hết một lượt → xáo lại
            thu_tu = rng.permutation(n)
            vi_tri = 0
        idx = thu_tu[vi_tri : vi_tri + batch]
        vi_tri += batch
        model.train()
        xb = X_tr[idx].to(thiet_bi)
        yb = y_tr[idx].to(thiet_bi)
        loi = ham_loi(model(xb), yb)
        bo_toi_uu.zero_grad()
        loi.backward()
        bo_toi_uu.step()
        tong_buoc += 1
        if tong_buoc % danh_gia_moi == 0:
            model.eval()
            f1_val = float(danh_gia_val(model))
            so_lan_danh_gia += 1
            if f1_val > tot_nhat_f1:
                tot_nhat_f1 = f1_val
                tot_nhat_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                buoc_tot_nhat = tong_buoc
                lan_khong_cai_thien = 0
            else:
                lan_khong_cai_thien += 1
            if kien_nhan > 0 and lan_khong_cai_thien >= kien_nhan and tong_buoc >= buoc_toi_thieu:
                break
    if tot_nhat_state is not None:
        model.load_state_dict(tot_nhat_state)
    else:
        buoc_tot_nhat = tong_buoc  # chưa đánh giá lần nào → giữ trọng số cuối
    return {
        "model": model,
        "buoc_tot_nhat": buoc_tot_nhat,
        "tong_buoc": tong_buoc,
        "so_lan_danh_gia": so_lan_danh_gia,
        "f1_val_tot_nhat": None if tot_nhat_state is None else tot_nhat_f1,
        "thoi_gian": time.perf_counter() - bat_dau,
    }


def _proba_toan_cuc(proba: np.ndarray, classes: np.ndarray, so_lop: int) -> np.ndarray:
    """Đưa cột ``predict_proba`` của baseline về bộ mã lớp toàn cục 0..so_lop−1.

    sklearn chỉ có cột cho lớp xuất hiện trong tập fit (``classes_``); fold train thiếu một
    lớp mà lấy argmax theo VỊ TRÍ cột sẽ đọc nhầm lớp (lỗi checker A04 lần 3). Lớp vắng → 0.
    """
    ra = np.zeros((proba.shape[0], so_lop), dtype=np.float64)
    ra[:, np.asarray(classes, dtype=np.int64)] = proba
    return ra


def _proba_dl(
    model: torch.nn.Module,
    X: np.ndarray,
    thiet_bi: torch.device | str | None = None,
    lo: int = 1024,
) -> np.ndarray:
    """Softmax logits của model DL trên cửa sổ (eval, no_grad), THEO LÔ ``lo`` cửa sổ
    để không tràn bộ nhớ GPU 4 GB; kết quả về CPU numpy."""
    if thiet_bi is None:
        thiet_bi = next(model.parameters()).device
    model.eval()
    cac_phan = []
    with torch.no_grad():
        for i in range(0, len(X), lo):
            xb = torch.as_tensor(X[i : i + lo]).to(thiet_bi)
            cac_phan.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    if not cac_phan:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(cac_phan, axis=0)


def so_tham_so(model: torch.nn.Module) -> int:
    """Số tham số học được của model."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------- chạy ----


def _bat_deterministic(thiet_bi: torch.device) -> bool:
    """Bật deterministic (CUDA: CUBLAS_WORKSPACE_CONFIG phải đặt TRƯỚC lần dùng CUDA đầu)."""
    if thiet_bi.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True)
        return True
    except Exception:
        return False


def _la_loi_deterministic(loi: BaseException) -> bool:
    return isinstance(loi, RuntimeError) and "deterministic" in str(loi).lower()


def run_experiment(cfg: dict, in_tien_do: bool = True) -> dict:
    """Chạy thí nghiệm S1/S1b theo config → dict kết quả (các list, mean/std/CI95)."""
    cac_manifest = cfg.get("manifests") or cfg["manifest"]
    du_lieu, records_du = nap_windows(
        cac_manifest,
        cfg.get("cache_out_name", "kps_mediapipe"),
        cfg.get("kind", "coords+angles"),
        float(cfg.get("win_s", 2.0)),
        float(cfg.get("hop_s", 0.5)),
        fps_muc_tieu=float(cfg.get("fps_muc_tieu", 25.0)),
        in_tien_do=in_tien_do,
        ty_le_nguoi_toi_thieu=float(cfg.get("ty_le_nguoi_toi_thieu", 0.0)),
        cache_doi_chung=cfg.get("cache_doi_chung"),
    )
    so_luong_cpu = int(cfg.get("so_luong_cpu", 0)) or torch.get_num_threads()
    torch.set_num_threads(so_luong_cpu)
    che_do_buoc = cfg.get("ngan_sach_buoc") is not None
    thiet_bi = chon_thiet_bi(cfg.get("thiet_bi", "cpu")) if che_do_buoc else torch.device("cpu")
    deterministic = _bat_deterministic(thiet_bi)
    op_khong_deterministic: list[str] = []
    random.seed(0)
    np.random.seed(0)

    cac_model = list(
        cfg.get(
            "models",
            ["majority", "centroid", "knn", "rf", "gru", "lstm", "tcn", "transformer", "stgcn"],
        )
    )
    n_splits = int(cfg.get("n_splits", 5))
    val_frac = float(cfg.get("val_frac", 0.2))
    seed_tat_ca = list(cfg.get("seeds", [0, 1, 2]))
    # cách chia fold (A06b): "sklearn" = StratifiedGroupKFold (mặc định, giữ kết quả cũ);
    # "xao_theo_bac" = seed thật sự đổi chỗ group to (KINH_NGHIEM mục F)
    cach_chia = str(cfg.get("chia_fold", "sklearn"))
    if cach_chia not in CAC_CACH_CHIA_FOLD:
        raise ValueError(f"chia_fold={cach_chia!r} không hợp lệ; chọn {sorted(CAC_CACH_CHIA_FOLD)}")
    ham_chia = CAC_CACH_CHIA_FOLD[cach_chia]
    cac_fold_da_chia: list[dict] = []
    so_lop = len(du_lieu.cac_lop)
    can_bang = str(cfg.get("trong_so_lop", "khong")).lower() == "can_bang"

    # cửa sổ đứng yên: chỉ bỏ khỏi TRAIN (train-nội + val), test giữ nguyên
    cau_hinh_dung_yen = cfg.get("bo_cua_so_dung_yen") or None
    mask_bo = mask_cua_so_dung_yen(du_lieu, cau_hinh_dung_yen)
    nguong_dy = float(
        (cau_hinh_dung_yen or {}).get("nguong", NGUONG_DUNG_YEN_MAC_DINH)
    )
    so_bo_dung_yen = Counter(
        f"{du_lieu.sources[i]}|{du_lieu.cac_lop[du_lieu.y[i]]}" for i in np.flatnonzero(mask_bo)
    )

    nguon_clip_tat_ca = np.asarray([r.source for r in records_du])

    gom: dict[str, dict] = {
        ten: {
            "acc": [], "f1": [], "f1_cua_so": [], "recall": {}, "precision": {},
            "thoi_gian": 0.0, "epochs": [], "buoc": [], "buoc_tot_nhat": [],
            "theo_nguon": {}, "nghi_thanh_tap": [], "tap_thanh_nghi": [],
            "tung_lan": [], "so_tham_so": None,
        }
        for ten in cac_model
    }
    ma_tran_tong: dict[str, np.ndarray | None] = {ten: None for ten in cac_model}

    for seed in seed_tat_ca:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        for fi, (idx_train, idx_test) in enumerate(
            ham_chia(records_du, n_splits=n_splits, seed=seed)
        ):
            cac_fold_da_chia.append({
                "seed": int(seed),
                "fold": fi,
                "so_clip_test": int(len(idx_test)),
                "nhom_test": sorted({records_du[i].group for i in idx_test}),
            })
            mask_tr = _mask_cua_clip(du_lieu.clip_of_window, idx_train)
            mask_te = _mask_cua_clip(du_lieu.clip_of_window, idx_test)
            # kiểm không rò group ở MỌI cặp tập (R-19) — mức cửa sổ
            _kiem_tra_khong_ro_nhom(
                set(du_lieu.groups[mask_tr].tolist()),
                set(du_lieu.groups[mask_te].tolist()),
                "train",
                "test",
            )
            idx_train_noi, idx_val = _chia_val_theo_nhom(
                records_du, idx_train, val_frac, seed * 100 + fi
            )
            mask_tr_noi = _mask_cua_clip(du_lieu.clip_of_window, idx_train_noi)
            mask_val = _mask_cua_clip(du_lieu.clip_of_window, idx_val)
            _kiem_tra_khong_ro_nhom(
                set(du_lieu.groups[mask_tr_noi].tolist()),
                set(du_lieu.groups[mask_val].tolist()),
                "train_noi",
                "val",
            )
            _kiem_tra_khong_ro_nhom(
                set(du_lieu.groups[mask_tr_noi].tolist()),
                set(du_lieu.groups[mask_te].tolist()),
                "train_noi",
                "test",
            )
            _kiem_tra_khong_ro_nhom(
                set(du_lieu.groups[mask_val].tolist()),
                set(du_lieu.groups[mask_te].tolist()),
                "val",
                "test",
            )
            # bỏ cửa sổ đứng yên khỏi train/val (KHÔNG khỏi test)
            mask_tr = mask_tr & ~mask_bo
            mask_tr_noi = mask_tr_noi & ~mask_bo
            mask_val = mask_val & ~mask_bo

            # nhãn CLIP test: cửa sổ cùng clip cùng nhãn → lấy cửa sổ đầu tiên của mỗi clip
            _, vi_tri_dau = np.unique(du_lieu.clip_of_window[mask_te], return_index=True)
            y_te_clip = du_lieu.y[mask_te][vi_tri_dau]
            clip_test = np.unique(du_lieu.clip_of_window[mask_te])
            clip_val = np.unique(du_lieu.clip_of_window[mask_val])
            _, vi_tri_dau_val = np.unique(du_lieu.clip_of_window[mask_val], return_index=True)
            y_val_clip = du_lieu.y[mask_val][vi_tri_dau_val]  # nhãn theo CLIP val
            w_lop = trong_so_can_bang(du_lieu.y[mask_tr_noi], so_lop) if can_bang else None

            for ten in cac_model:
                t0 = time.perf_counter()
                so_epoch = so_buoc = buoc_tot = None
                if ten in CAC_MODEL_BASELINE:
                    if ten == "rf" and can_bang:
                        model = bl.RFBaseline(class_weight="balanced")
                    else:
                        model = {
                            "majority": bl.MajorityBaseline,
                            "centroid": bl.CentroidBaseline,
                            "knn": bl.KNNBaseline,
                            "rf": bl.RFBaseline,
                        }[ten]()
                    # baseline không early stopping → fit trên TOÀN fold-train
                    model.fit(du_lieu.X[mask_tr], du_lieu.y[mask_tr])
                    proba = _proba_toan_cuc(
                        model.predict_proba(du_lieu.X[mask_te]), model.classes_, so_lop
                    )
                else:
                    nguon_X = du_lieu.X_gcn if ten == "stgcn" else du_lieu.X
                    X_te = nguon_X[mask_te]
                    if che_do_buoc:
                        proba, so_buoc, buoc_tot, n_ts = _chay_dl_ngan_sach(
                            ten, du_lieu, nguon_X, mask_tr_noi, mask_val, X_te,
                            y_val_clip, clip_val, cfg, seed, fi, thiet_bi, w_lop,
                            op_khong_deterministic,
                        )
                        gom[ten]["so_tham_so"] = n_ts
                    else:
                        model = mq.build_seq_model(ten, in_dim=du_lieu.F, n_classes=so_lop)
                        gom[ten]["so_tham_so"] = so_tham_so(model)
                        model, so_epoch, so_buoc, _ = _train_dl(
                            model,
                            torch.from_numpy(nguon_X[mask_tr_noi]),
                            torch.from_numpy(du_lieu.y[mask_tr_noi]),
                            torch.from_numpy(nguon_X[mask_val]),
                            y_val_clip,
                            du_lieu.clip_of_window[mask_val],
                            clip_val,
                            cfg,
                            seed * 1000 + fi,
                        )
                        proba = _proba_dl(model, X_te, torch.device("cpu"))
                proba_clip = _du_bao_clip(
                    proba, du_lieu.clip_of_window[mask_te], int(clip_test.max()) + 1
                )
                y_pred_clip = proba_clip[clip_test].argmax(axis=1)
                metric = _metric_clip(y_te_clip, y_pred_clip, du_lieu.cac_lop)
                y_pred_cs = proba.argmax(axis=1)
                y_te_cs = du_lieu.y[mask_te]
                f1_cs = f1_cua_so(y_te_cs, y_pred_cs)
                loi_app = ty_le_loi_khong_tap(y_te_cs, y_pred_cs, du_lieu.cac_lop)
                theo_nguon = metric_theo_nguon(
                    y_te_clip, y_pred_clip, nguon_clip_tat_ca[clip_test]
                )

                g = gom[ten]
                g["acc"].append(metric["accuracy"])
                g["f1"].append(metric["f1_macro"])
                g["f1_cua_so"].append(f1_cs)
                if loi_app["ty_le_khong_tap_bi_doan_la_tap"] is not None:
                    g["nghi_thanh_tap"].append(loi_app["ty_le_khong_tap_bi_doan_la_tap"])
                if loi_app["ty_le_tap_bi_doan_la_khong_tap"] is not None:
                    g["tap_thanh_nghi"].append(loi_app["ty_le_tap_bi_doan_la_khong_tap"])
                for nguon, q in theo_nguon.items():
                    gn = g["theo_nguon"].setdefault(nguon, {"acc": [], "f1": []})
                    gn["acc"].append(q["accuracy"])
                    gn["f1"].append(q["f1_macro"])
                if so_epoch is not None:
                    g["epochs"].append(so_epoch)
                if so_buoc is not None:
                    g["buoc"].append(so_buoc)
                if buoc_tot is not None:
                    g["buoc_tot_nhat"].append(buoc_tot)
                for lop, r in metric["recall_theo_lop"].items():
                    g["recall"].setdefault(lop, []).append(r)
                for lop, p in metric["precision_theo_lop"].items():
                    g["precision"].setdefault(lop, []).append(p)
                thoi_gian_lan = time.perf_counter() - t0
                g["thoi_gian"] += thoi_gian_lan
                g["tung_lan"].append(
                    {
                        "seed": seed,
                        "fold": fi,
                        "accuracy": round(metric["accuracy"], 6),
                        "f1_macro": round(metric["f1_macro"], 6),
                        "f1_cua_so": round(f1_cs, 6),
                        "theo_nguon": {
                            k: {"accuracy": round(v["accuracy"], 6), "f1_macro": round(v["f1_macro"], 6)}
                            for k, v in theo_nguon.items()
                        },
                        "buoc_tot_nhat": buoc_tot,
                        "tong_buoc": so_buoc,
                        "thoi_gian_giay": round(thoi_gian_lan, 3),
                    }
                )
                ma = np.asarray(metric["ma_tran_nham_lan"], dtype=np.int64)
                ma_tran_tong[ten] = ma if ma_tran_tong[ten] is None else ma_tran_tong[ten] + ma
                if in_tien_do:
                    print(
                        f"  seed {seed} fold {fi + 1}/{n_splits} {ten}: "
                        f"acc={metric['accuracy']:.3f} f1={metric['f1_macro']:.3f} "
                        f"f1_cửa_sổ={f1_cs:.3f} ({thoi_gian_lan:.1f}s)",
                        flush=True,
                    )

    # tổng hợp mean ± std + CI95 (phân phối t, df = n − 1) qua _tong_hop_n
    ket_qua_cuoi: dict[str, dict] = {}
    for ten in cac_model:
        g = gom[ten]
        ban_ghi = {
            "n_chay": len(g["acc"]),
            "accuracy": _tong_hop_n(g["acc"]),
            "f1_macro": _tong_hop_n(g["f1"]),
            "f1_macro_cua_so": _tong_hop_n(g["f1_cua_so"]),
            "recall_theo_lop_mean": {
                lop: round(float(np.mean(v)), 6) for lop, v in g["recall"].items()
            },
            "precision_theo_lop_mean": {
                lop: round(float(np.mean(v)), 6) for lop, v in g["precision"].items()
            },
            "theo_nguon": {
                nguon: {"accuracy": _tong_hop_n(v["acc"]), "f1_macro": _tong_hop_n(v["f1"])}
                for nguon, v in sorted(g["theo_nguon"].items())
            },
            "ty_le_khong_tap_bi_doan_la_tap": (
                _tong_hop_n(g["nghi_thanh_tap"]) if LOP_KHONG_TAP in du_lieu.cac_lop else None
            ),
            "ty_le_tap_bi_doan_la_khong_tap": (
                _tong_hop_n(g["tap_thanh_nghi"]) if LOP_KHONG_TAP in du_lieu.cac_lop else None
            ),
            "ma_tran_nham_lan_tong": np.asarray(ma_tran_tong[ten]).tolist(),
            "thoi_gian_giay": round(g["thoi_gian"], 3),
            "gia_tri_tung_lan": g["tung_lan"],
        }
        if ten in CAC_MODEL_DL:
            ban_ghi["so_tham_so"] = g["so_tham_so"]
            # số epoch/bước tối ưu thật (leader A04 lần 2: thiếu huấn luyện dễ bị
            # đọc thành 'model kém' — ghi min/mean/max cho từng model DL)
            for ten_chi_so in ("epochs", "buoc", "buoc_tot_nhat"):
                gia_tri = g[ten_chi_so]
                if gia_tri:
                    ban_ghi[ten_chi_so] = {
                        "min": int(min(gia_tri)),
                        "mean": round(float(np.mean(gia_tri)), 3),
                        "max": int(max(gia_tri)),
                    }
        ket_qua_cuoi[ten] = ban_ghi

    return {
        "thi_nghiem": str(cfg.get("ten", "S1")),
        "config": dict(cfg),
        "so_luong_cpu": so_luong_cpu,
        "deterministic": deterministic and not op_khong_deterministic,
        "op_khong_deterministic": sorted(set(op_khong_deterministic)),
        "thiet_bi": str(thiet_bi),
        "che_do_train_dl": "ngan_sach_buoc" if che_do_buoc else "epoch",
        "so_clip_manifest": len(records_du) + du_lieu.so_clip_bo_qua,
        "so_clip_du_dieu_kien": len(records_du),
        "so_clip_bo_qua": du_lieu.so_clip_bo_qua,
        "bo_qua_chi_tiet": du_lieu.bo_qua_chi_tiet,
        "sha256_clip_id": sha256_danh_sach_clip(records_du),
        "chia_fold": cach_chia,
        "sha256_cach_chia": sha256_cach_chia(cac_fold_da_chia),
        "cac_fold": cac_fold_da_chia,
        "so_clip_theo_nguon_lop": dict(
            sorted(Counter(f"{r.source}|{r.label}" for r in records_du).items())
        ),
        "so_nan_thay_the": du_lieu.so_nan_thay_the,
        "so_window": int(du_lieu.X.shape[0]),
        "so_window_theo_nguon_lop": dict(
            sorted(
                Counter(
                    f"{s}|{du_lieu.cac_lop[k]}" for s, k in zip(du_lieu.sources, du_lieu.y)
                ).items()
            )
        ),
        "ty_le_cua_so_dung_yen": {
            "nguong": nguong_dy,
            "theo_nguon_lop": thong_ke_dung_yen(du_lieu, nguong_dy),
        },
        "bo_cua_so_dung_yen": {
            "bat": bool(cau_hinh_dung_yen),
            "so_cua_so_bi_bo_khoi_train": dict(sorted(so_bo_dung_yen.items())),
        },
        "W": du_lieu.W,
        "F": du_lieu.F,
        "cac_lop": list(du_lieu.cac_lop),
        "so_seed": len(seed_tat_ca),
        "n_splits": n_splits,
        "ket_qua": ket_qua_cuoi,
    }


def _chay_dl_ngan_sach(
    ten, du_lieu, nguon_X, mask_tr_noi, mask_val, X_te, y_val_clip, clip_val,
    cfg, seed, fi, thiet_bi, w_lop, op_khong_deterministic,
):
    """Một lần train + dự đoán model DL theo ngân sách bước.

    Seed model đặt RIÊNG cho (seed, fold, model) để chạy một phần model
    (``--chi-model``) vẫn ra đúng kết quả như chạy đủ. Op không có bản
    deterministic → ghi tên lỗi, chuyển sang ``warn_only`` và chạy lại lần này.
    """
    so_lop = len(du_lieu.cac_lop)
    so_clip_val = int(clip_val.max()) + 1 if len(clip_val) else 1
    X_val = nguon_X[mask_val]
    cow_val = du_lieu.clip_of_window[mask_val]

    def danh_gia_val(model) -> float:
        proba_val = _proba_dl(model, X_val, thiet_bi)
        y_pred = _du_bao_clip(proba_val, cow_val, so_clip_val)[clip_val].argmax(axis=1)
        return f1_score(
            y_val_clip, y_pred, labels=sorted(set(y_val_clip.tolist())),
            average="macro", zero_division=0,
        )

    for _lan in range(2):
        torch.manual_seed(seed * 1000 + fi * 10 + CAC_MODEL_DL.index(ten))
        model = mq.build_seq_model(ten, in_dim=du_lieu.F, n_classes=so_lop)
        n_ts = so_tham_so(model)
        try:
            kq = _train_dl_ngan_sach(
                model,
                torch.from_numpy(nguon_X[mask_tr_noi]),
                torch.from_numpy(du_lieu.y[mask_tr_noi]),
                danh_gia_val,
                cfg,
                seed * 1000 + fi,
                thiet_bi,
                w_lop,
            )
            proba = _proba_dl(kq["model"], X_te, thiet_bi)
            return proba, kq["tong_buoc"], kq["buoc_tot_nhat"], n_ts
        except RuntimeError as loi:
            if not _la_loi_deterministic(loi) or _lan > 0:
                raise
            op_khong_deterministic.append(f"{ten}: {str(loi).splitlines()[0][:200]}")
            torch.use_deterministic_algorithms(True, warn_only=True)
    raise AssertionError("không tới được")  # pragma: no cover


# ------------------------------------------------------------------ md ----


def _fmt(q: dict | None, so: int = 4) -> str:
    if not q or q.get("mean") is None:
        return "—"
    return f"{q['mean']:.{so}f} ± {q['std']:.{so}f}"


def viet_md(ket_qua: dict, duong_md: str | Path) -> None:
    """Bảng markdown tổng hợp: accuracy + macro-F1 (mean ± std ± CI95) per model,
    cùng các bảng A06 (cửa sổ, theo nguồn, lỗi "không tập", bước, dữ liệu)."""
    ten = ket_qua.get("thi_nghiem", "S1")
    cac_lop = ket_qua["cac_lop"]
    dong = [
        f"# {ten} — So sánh model nhận dạng bài tập ({len(cac_lop)} lớp: {', '.join(cac_lop)})",
        "",
        f"- Số clip đủ điều kiện: {ket_qua['so_clip_du_dieu_kien']}/{ket_qua['so_clip_manifest']} "
        f"(bỏ {ket_qua['so_clip_bo_qua']} clip); cửa sổ: {ket_qua['so_window']} "
        f"(W={ket_qua['W']}, F={ket_qua['F']}).",
        f"- {ket_qua['so_seed']} seed × {ket_qua['n_splits']} fold; CPU threads: "
        f"{ket_qua['so_luong_cpu']}; thiết bị DL: {ket_qua.get('thiet_bi', 'cpu')}; "
        f"deterministic: {ket_qua['deterministic']}; "
        f"NaN thay bằng 0: {ket_qua.get('so_nan_thay_the')} giá trị (góc thiếu tin cậy).",
        f"- Train DL: {ket_qua.get('che_do_train_dl', 'epoch')}"
        + (
            f" ({ket_qua['config'].get('ngan_sach_buoc')} bước, đánh giá val mỗi "
            f"{ket_qua['config'].get('danh_gia_moi')} bước, trọng số lớp: "
            f"{ket_qua['config'].get('trong_so_lop', 'khong')})"
            if ket_qua.get("che_do_train_dl") == "ngan_sach_buoc"
            else ""
        )
        + ".",
    ]
    if ket_qua.get("sha256_clip_id"):
        dong.append(f"- sha256 danh sách clip_id: `{ket_qua['sha256_clip_id'][:16]}…`")
    if ket_qua.get("sha256_cach_chia"):
        dong.append(
            f"- Cách chia fold: `{ket_qua.get('chia_fold')}`; sha256 cách chia: "
            f"`{ket_qua['sha256_cach_chia'][:16]}…` (hai lần chạy cùng mã = cùng fold)."
        )
    if str(ket_qua.get("config", {}).get("trong_so_lop", "")).lower() == "can_bang":
        dong.append(
            "- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng "
            "`class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight)."
        )
    dong += [
        "",
        "## Kết quả mức clip",
        "",
        "| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |",
        "|---|---|---|---|",
    ]
    for ten_m, q in ket_qua["ket_qua"].items():
        a, f = q["accuracy"], q["f1_macro"]
        dong.append(
            f"| {ten_m} | {a['mean']:.4f} ± {a['std']:.4f} ± {a['ci95']:.4f} | "
            f"{f['mean']:.4f} ± {f['std']:.4f} ± {f['ci95']:.4f} | {q['thoi_gian_giay']:.1f} |"
        )

    co_khong_tap = LOP_KHONG_TAP in cac_lop
    cac_nguon = sorted(
        {n for q in ket_qua["ket_qua"].values() for n in q.get("theo_nguon", {})}
    )
    dong += [
        "",
        "## Mức cửa sổ, theo nguồn, lỗi cho app",
        "",
        "| Model | Macro-F1 cửa sổ | "
        + " | ".join(f"F1 clip {n}" for n in cac_nguon)
        + (" | khong_tap → tập | tập → khong_tap" if co_khong_tap else "")
        + " |",
        "|---|---|" + "---|" * len(cac_nguon) + ("---|---|" if co_khong_tap else ""),
    ]
    for ten_m, q in ket_qua["ket_qua"].items():
        o = [ten_m, _fmt(q.get("f1_macro_cua_so"))]
        o += [_fmt(q.get("theo_nguon", {}).get(n, {}).get("f1_macro")) for n in cac_nguon]
        if co_khong_tap:
            o += [_fmt(q.get("ty_le_khong_tap_bi_doan_la_tap")),
                  _fmt(q.get("ty_le_tap_bi_doan_la_khong_tap"))]
        dong.append("| " + " | ".join(o) + " |")

    cac_dl = [t for t in ket_qua["ket_qua"] if t in CAC_MODEL_DL]
    if cac_dl:
        dong += [
            "",
            "## Model DL: tham số và bước",
            "",
            "| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |",
            "|---|---|---|---|",
        ]
        for ten_m in cac_dl:
            q = ket_qua["ket_qua"][ten_m]

            def _mmm(k):
                v = q.get(k)
                return f"{v['min']}/{v['mean']}/{v['max']}" if v else "—"

            dong.append(
                f"| {ten_m} | {q.get('so_tham_so')} | {_mmm('buoc')} | {_mmm('buoc_tot_nhat')} |"
            )

    dy = ket_qua.get("ty_le_cua_so_dung_yen")
    if dy:
        bo = ket_qua.get("bo_cua_so_dung_yen", {})
        dong += [
            "",
            f"## Cửa sổ đứng yên (chỉ số chuyển động < {dy['nguong']})",
            "",
            f"Lọc khỏi train: {'BẬT' if bo.get('bat') else 'tắt'}.",
            "",
            "| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |",
            "|---|---|---|---|---|",
        ]
        for k, v in dy["theo_nguon_lop"].items():
            ty = "—" if v["ty_le_dung_yen"] is None else f"{v['ty_le_dung_yen']:.3f}"
            dong.append(
                f"| {k} | {v['so_cua_so']} | {v['so_cua_so_do_duoc']} | {ty} | "
                f"{bo.get('so_cua_so_bi_bo_khoi_train', {}).get(k, 0)} |"
            )
    if ket_qua.get("bo_qua_chi_tiet"):
        dong += ["", "## Clip bị bỏ", "", "| nguồn \\| lớp \\| lý do | Số clip |", "|---|---|"]
        for k, v in ket_qua["bo_qua_chi_tiet"].items():
            dong.append(f"| {k.replace('|', ' / ')} | {v} |")
    dong.append("")
    duong = Path(duong_md)
    duong.parent.mkdir(parents=True, exist_ok=True)
    duong.write_text("\n".join(dong), encoding="utf-8")
