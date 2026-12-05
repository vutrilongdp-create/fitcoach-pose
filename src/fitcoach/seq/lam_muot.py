"""Làm mượt dự đoán cửa sổ theo thời gian cho app (task A07).

Model (RF/kNN, A06) đoán từng cửa sổ 2 s, bước 0,5 s, độc lập nhau → nhãn có thể
"nháy" một vài cửa sổ sai giữa đoạn đúng (app đếm rep nhầm, báo bắt đầu tập nhầm).
Module này gộp các cửa sổ liên tiếp để giảm nháy.

Mọi cách làm mượt ở đây đều **nhân quả**: dự đoán tại cửa sổ ``t`` chỉ dùng cửa
sổ ``≤ t`` — app chạy trực tiếp, không nhìn được tương lai. Cái giá là **độ trễ**
khi người dùng thật sự đổi bài (đo bằng :func:`do_tre_chuyen`).

Ba cách:

- :func:`trung_binh_truot` — trung bình xác suất ``k`` cửa sổ gần nhất rồi argmax.
- :func:`bo_phieu_truot` — nhãn xuất hiện nhiều nhất trong ``k`` cửa sổ gần nhất;
  hoà thì chọn nhãn (trong các nhãn hoà) xuất hiện gần nhất.
- :func:`giu_trang_thai` — chỉ đổi nhãn đầu ra khi nhãn mới xuất hiện ``m``
  cửa sổ LIÊN TIẾP (trễ kiểu "hysteresis").

``k = 1`` / ``m = 1`` = không làm mượt.

Đầu vào là MỘT luồng (một buổi tập liên tục). Khi đánh giá trên nhiều clip:

- :func:`thu_tu_luong` ghép clip test theo thứ tự ngẫu nhiên — chuyển bài gần như
  ở mọi ranh giới clip (clip dài ~6 s) → phạt độ trễ nặng hơn thực tế nhiều.
- :func:`thu_tu_buoi_tap` ghép thành buổi tập giả lập: các khối cùng nhãn dài
  khoảng ``khoi_giay`` (nghỉ xen giữa các khối tập) — gần với app thật hơn.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "trung_binh_truot",
    "bo_phieu_truot",
    "giu_trang_thai",
    "lam_muot",
    "thu_tu_luong",
    "thu_tu_buoi_tap",
    "do_tre_chuyen",
    "so_doan_sai",
]


def _kiem_k(k: int, ten: str = "k") -> int:
    k = int(k)
    if k < 1:
        raise ValueError(f"{ten} phải ≥ 1, nhận {k}")
    return k


def trung_binh_truot(proba: np.ndarray, k: int) -> np.ndarray:
    """Xác suất (N, C) → nhãn (N,): argmax trung bình ``k`` hàng gần nhất (gồm hàng hiện tại).

    Đầu luồng (``t < k − 1``) dùng các hàng đã có.
    """
    k = _kiem_k(k)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2:
        raise ValueError("proba phải 2 chiều (N, số lớp)")
    if len(proba) == 0:
        return np.zeros(0, dtype=np.int64)
    tich_luy = np.cumsum(proba, axis=0)
    truoc = np.zeros_like(tich_luy)
    truoc[k:] = tich_luy[:-k]
    tong = tich_luy - truoc
    so_hang = np.minimum(np.arange(1, len(proba) + 1), k)[:, None]
    return (tong / so_hang).argmax(axis=1).astype(np.int64)


def bo_phieu_truot(nhan: np.ndarray, k: int, so_lop: int) -> np.ndarray:
    """Nhãn (N,) → nhãn (N,): đa số trong ``k`` nhãn gần nhất; hoà → nhãn hoà gần nhất."""
    k = _kiem_k(k)
    nhan = np.asarray(nhan, dtype=np.int64)
    ra = np.empty_like(nhan)
    for t in range(len(nhan)):
        cua_so = nhan[max(0, t - k + 1): t + 1]
        dem = np.bincount(cua_so, minlength=so_lop)
        hoa = np.flatnonzero(dem == dem.max())
        if len(hoa) == 1:
            ra[t] = hoa[0]
        else:
            # duyệt ngược từ hiện tại: nhãn hoà đầu tiên gặp là gần nhất
            for v in cua_so[::-1]:
                if v in hoa:
                    ra[t] = v
                    break
    return ra


def giu_trang_thai(nhan: np.ndarray, m: int) -> np.ndarray:
    """Nhãn (N,) → nhãn (N,): đổi đầu ra chỉ khi nhãn mới lặp ``m`` cửa sổ liên tiếp.

    Cửa sổ đầu tiên của luồng lấy luôn nhãn của nó (chưa có trạng thái để giữ).
    """
    m = _kiem_k(m, "m")
    nhan = np.asarray(nhan, dtype=np.int64)
    ra = np.empty_like(nhan)
    if len(nhan) == 0:
        return ra
    hien_tai = nhan[0]
    ung_vien, dem = nhan[0], 0
    for t, v in enumerate(nhan):
        if v == hien_tai:
            ung_vien, dem = v, 0
        else:
            if v == ung_vien:
                dem += 1
            else:
                ung_vien, dem = v, 1
            if dem >= m:
                hien_tai, dem = v, 0
        ra[t] = hien_tai
    return ra


def lam_muot(proba: np.ndarray, cach: str, tham_so: int) -> np.ndarray:
    """Một luồng xác suất (N, C) → nhãn (N,) theo ``cach`` ∈ {trung_binh, bo_phieu, giu}."""
    proba = np.asarray(proba)
    if cach == "trung_binh":
        return trung_binh_truot(proba, tham_so)
    nhan = proba.argmax(axis=1).astype(np.int64)
    if cach == "bo_phieu":
        return bo_phieu_truot(nhan, tham_so, proba.shape[1])
    if cach == "giu":
        return giu_trang_thai(nhan, tham_so)
    raise ValueError(f"cach={cach!r} không hợp lệ; chọn trung_binh / bo_phieu / giu")


def thu_tu_luong(clip_of_window: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số sắp lại các cửa sổ thành một luồng: clip theo thứ tự ngẫu nhiên, cửa sổ
    trong mỗi clip giữ nguyên thứ tự thời gian (thứ tự xuất hiện trong mảng)."""
    clip_of_window = np.asarray(clip_of_window)
    cac_clip = np.unique(clip_of_window)
    thu_tu_clip = rng.permutation(cac_clip)
    return np.concatenate([np.flatnonzero(clip_of_window == c) for c in thu_tu_clip])


def thu_tu_buoi_tap(
    clip_of_window: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    lop_nghi: int | None,
    khoi_cua_so: int,
) -> np.ndarray:
    """Chỉ số sắp các cửa sổ thành một buổi tập giả lập.

    Clip mỗi lớp được xáo rồi gom thành khối liên tiếp có ít nhất ``khoi_cua_so``
    cửa sổ (clip không bị cắt). Thứ tự khối: nghỉ, tập, nghỉ, tập… (khối tập lấy
    xoay vòng các lớp theo thứ tự ngẫu nhiên); hết khối nghỉ thì các khối tập nối nhau.
    ``lop_nghi=None`` → chỉ xoay vòng các lớp. Cửa sổ trong clip giữ thứ tự thời gian.
    """
    clip_of_window = np.asarray(clip_of_window)
    y = np.asarray(y)
    if khoi_cua_so < 1:
        raise ValueError("khoi_cua_so phải ≥ 1")
    cac_clip = np.unique(clip_of_window)
    vi_tri = {int(c): np.flatnonzero(clip_of_window == c) for c in cac_clip}
    nhan_clip = {c: int(y[v[0]]) for c, v in vi_tri.items()}
    khoi_theo_lop: dict[int, list[list[int]]] = {}
    for lop in sorted(set(nhan_clip.values())):
        ds = [c for c in vi_tri if nhan_clip[c] == lop]
        ds = [ds[i] for i in rng.permutation(len(ds))]
        khoi, dem, cac_khoi = [], 0, []
        for c in ds:
            khoi.append(c)
            dem += len(vi_tri[c])
            if dem >= khoi_cua_so:
                cac_khoi.append(khoi)
                khoi, dem = [], 0
        if khoi:
            cac_khoi.append(khoi)
        khoi_theo_lop[lop] = cac_khoi
    khoi_nghi = khoi_theo_lop.pop(lop_nghi, []) if lop_nghi is not None else []
    lop_tap = [int(l) for l in rng.permutation(sorted(khoi_theo_lop))]
    khoi_tap: list[list[int]] = []
    while any(khoi_theo_lop.values()):
        for lop in lop_tap:
            if khoi_theo_lop[lop]:
                khoi_tap.append(khoi_theo_lop[lop].pop(0))
    thu_tu_khoi: list[list[int]] = []
    while khoi_nghi or khoi_tap:
        if khoi_nghi:
            thu_tu_khoi.append(khoi_nghi.pop(0))
        if khoi_tap:
            thu_tu_khoi.append(khoi_tap.pop(0))
    return np.concatenate([vi_tri[c] for khoi in thu_tu_khoi for c in khoi])


def do_tre_chuyen(y_true: np.ndarray, y_pred: np.ndarray) -> list[tuple[int, bool]]:
    """Tại mỗi chỗ nhãn thật đổi (chuyển bài) → ``(số cửa sổ đến khi đoán đúng nhãn mới, có đúng được không)``.

    Đếm từ cửa sổ đầu tiên của đoạn mới; 0 = đúng ngay. Nếu cả đoạn mới không có
    cửa sổ nào đúng → trả về độ dài đoạn và ``False`` (bị cắt — độ trễ thật còn dài hơn).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ket_qua: list[tuple[int, bool]] = []
    ranh_gioi = np.flatnonzero(y_true[1:] != y_true[:-1]) + 1
    het = np.append(ranh_gioi[1:], len(y_true))
    for b, e in zip(ranh_gioi, het):
        dung = np.flatnonzero(y_pred[b:e] == y_true[b])
        ket_qua.append((int(dung[0]), True) if len(dung) else (int(e - b), False))
    return ket_qua


def so_doan_sai(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    """Số đoạn liên tiếp đoán sai (mỗi đoạn ≈ một lần app báo nhầm)."""
    sai = np.asarray(y_true) != np.asarray(y_pred)
    if not sai.any():
        return 0
    return int(sai[0]) + int(np.count_nonzero(sai[1:] & ~sai[:-1]))
