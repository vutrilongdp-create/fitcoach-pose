"""Chia tập theo group — chống rò rỉ (docs/de_xuat/02_DU_LIEU.md §3; KINH_NGHIEM.md R-19).

Mọi hàm chia đều gọi `assert_no_group_leak` trước khi trả về: một group (người / nhóm quay)
không bao giờ được nằm ở cả hai phía. Kết quả chia chỉ phụ thuộc seed → chạy lại ra đúng như cũ.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from fitcoach.data.manifest import ClipRecord

CAC_TAP = ("train", "val", "test")
SO_LUOT_THU = 200  # số lần xáo thử của train_val_test (leader chốt ở D02 lần 3)


def assert_no_group_leak(
    records: Sequence[ClipRecord], idx_a: Sequence[int], idx_b: Sequence[int]
) -> None:
    """Raise AssertionError nếu một group xuất hiện ở cả hai phía."""
    nhom_a = {records[i].group for i in idx_a}
    nhom_b = {records[i].group for i in idx_b}
    roi = nhom_a & nhom_b
    if roi:
        raise AssertionError(f"Rò rỉ group giữa hai tập: {sorted(roi)[:5]}")


def group_kfold(
    records: Sequence[ClipRecord], n_splits: int = 5, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold phân tầng theo label, chia theo group.

    Dùng sklearn StratifiedGroupKFold(shuffle=True, random_state=seed).
    Trả về list (train_idx, test_idx); mỗi fold đã kiểm tra không rò group.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits phải >= 2, nhận {n_splits}")
    so_nhom = len({r.group for r in records})
    if n_splits > so_nhom:
        raise ValueError(f"n_splits={n_splits} > số group={so_nhom} — không chia được")
    X = np.zeros((len(records), 1))  # sklearn cần X chỉ để đếm số dòng
    y = np.array([r.label for r in records])
    groups = np.array([r.group for r in records])
    bo_chia = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    ket_qua: list[tuple[np.ndarray, np.ndarray]] = []
    for idx_train, idx_test in bo_chia.split(X, y, groups):
        assert_no_group_leak(records, idx_train, idx_test)
        ket_qua.append((np.asarray(idx_train), np.asarray(idx_test)))
    return ket_qua


def group_kfold_xao(
    records: Sequence[ClipRecord], n_splits: int = 5, seed: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold theo group, phân tầng theo label, **seed thật sự đổi chỗ group to** (A06b).

    Lý do (KINH_NGHIEM mục F): ``StratifiedGroupKFold(shuffle=True)`` xếp group theo
    phân bố lớp rồi mới xáo, xáo chỉ có tác dụng khi hoà → với ít group to (8 người
    QEVD) mọi seed cho cùng một cách xếp người QEVD (đo: 1 cách / 20 seed).

    Thuật toán (chỉ dùng ``np.random.default_rng(seed)`` → cùng seed cùng kết quả,
    không phụ thuộc phiên bản sklearn):

    1. Xáo thứ tự group theo seed, rồi xếp lại ổn định theo **bậc kích thước**
       ``floor(log2(số clip))`` giảm dần: group to vẫn được gán trước (cân bằng tốt),
       nhưng các group cùng bậc đi theo thứ tự ngẫu nhiên.
    2. Gán tham lam: mỗi group vào fold làm nhỏ nhất
       ``mean_lop(std_fold(tỉ lệ clip lớp đó)) + std_fold(tỉ lệ tổng clip)``;
       hoà thì bốc ngẫu nhiên.

    Đo trên 449 clip tầng 3: 15 cách xếp người QEVD khác nhau / 20 seed, độ lệch tỉ lệ
    lớp lớn nhất 0,188, bằng sklearn (giới hạn do người VP có 75 clip).
    """
    if n_splits < 2:
        raise ValueError(f"n_splits phải >= 2, nhận {n_splits}")
    cac_nhom = sorted({r.group for r in records})
    if n_splits > len(cac_nhom):
        raise ValueError(f"n_splits={n_splits} > số group={len(cac_nhom)} — không chia được")
    cac_lop = sorted({r.label for r in records})
    vi_tri_nhom = {g: i for i, g in enumerate(cac_nhom)}
    vi_tri_lop = {lop: j for j, lop in enumerate(cac_lop)}
    dem = np.zeros((len(cac_nhom), len(cac_lop)))
    for r in records:
        dem[vi_tri_nhom[r.group], vi_tri_lop[r.label]] += 1
    tong_lop = dem.sum(axis=0)
    tong = tong_lop.sum()

    rng = np.random.default_rng(seed)
    thu_tu = rng.permutation(len(cac_nhom))
    bac = np.floor(np.log2(dem.sum(axis=1)))
    thu_tu = sorted(thu_tu.tolist(), key=lambda i: -bac[i])  # sorted ổn định → giữ thứ tự xáo trong bậc

    dem_fold = np.zeros((n_splits, len(cac_lop)))
    fold_cua_nhom = np.empty(len(cac_nhom), dtype=np.int64)
    for i in thu_tu:
        chi_phi = np.empty(n_splits)
        for f in range(n_splits):
            thu = dem_fold.copy()
            thu[f] += dem[i]
            chi_phi[f] = np.mean(np.std(thu / tong_lop, axis=0)) + np.std(thu.sum(axis=1) / tong)
        tot = np.flatnonzero(np.isclose(chi_phi, chi_phi.min()))
        f = int(tot[rng.integers(len(tot))])
        dem_fold[f] += dem[i]
        fold_cua_nhom[i] = f

    fold_clip = np.array([fold_cua_nhom[vi_tri_nhom[r.group]] for r in records])
    ket_qua: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_splits):
        idx_test = np.flatnonzero(fold_clip == f)
        idx_train = np.flatnonzero(fold_clip != f)
        if len(idx_test) == 0:
            raise ValueError(f"fold {f} rỗng — quá ít group cho n_splits={n_splits}")
        assert_no_group_leak(records, idx_train, idx_test)
        ket_qua.append((idx_train, idx_test))
    return ket_qua


CAC_CACH_CHIA_FOLD = {"sklearn": group_kfold, "xao_theo_bac": group_kfold_xao}


def _chia_mot_luot(
    thu_tu: list[str],
    lop_nhom: dict[str, frozenset[str]],
    so_clip: dict[str, int],
    n_val: int,
    n_test: int,
) -> dict[str, list[str]]:
    """Một lượt chia group vào 3 tập theo thứ tự `thu_tu` (đã xáo).

    a) Lớp hiếm trước: xếp lớp theo số group chứa lớp đó (tăng dần); lớp có ≥ 3 group thì mỗi
       tập (test, val, train) chưa có lớp đó nhận group chưa gán đầu tiên có chứa lớp đó.
    b) Group còn lại: vào test khi số clip test < n_test, rồi val khi < n_val, còn lại train.
    c) Có tập rỗng → chuyển group gán sau cùng của tập đông nhất sang (mỗi tập ≥ 1 group).
    """
    tap: dict[str, list[str]] = {t: [] for t in CAC_TAP}
    lop_tap: dict[str, set[str]] = {t: set() for t in CAC_TAP}
    clip_tap = dict.fromkeys(CAC_TAP, 0)
    da_gan: set[str] = set()

    def dua_vao(g: str, t: str) -> None:
        tap[t].append(g)
        lop_tap[t] |= lop_nhom[g]
        clip_tap[t] += so_clip[g]
        da_gan.add(g)

    dem = Counter(lop for g in thu_tu for lop in lop_nhom[g])
    for lop in sorted(dem, key=lambda x: (dem[x], x)):
        if dem[lop] < 3:
            continue
        for t in ("test", "val", "train"):
            if lop in lop_tap[t]:
                continue
            g = next((g for g in thu_tu if g not in da_gan and lop in lop_nhom[g]), None)
            if g is None:
                break
            dua_vao(g, t)
    for g in thu_tu:
        if g in da_gan:
            continue
        if clip_tap["test"] < n_test:
            dua_vao(g, "test")
        elif clip_tap["val"] < n_val:
            dua_vao(g, "val")
        else:
            dua_vao(g, "train")
    for t in CAC_TAP:
        if not tap[t]:
            nguon = max(CAC_TAP, key=lambda s: len(tap[s]))
            tap[t].append(tap[nguon].pop())
    return tap


def _lop_cua_tap(lop_nhom: dict[str, frozenset[str]], nhom: list[str]) -> set[str]:
    return set().union(*(lop_nhom[g] for g in nhom))


def train_val_test(
    records: Sequence[ClipRecord],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Chia theo group thành (train_idx, val_idx, test_idx).

    Cả group đi cùng nhau (một group chỉ nằm ở một tập). Đích: số CLIP test/val ≈
    test_frac/val_frac × tổng số clip. "Cố gắng phủ lớp" (định nghĩa của leader): thử
    `SO_LUOT_THU` lần xáo `numpy.random.default_rng([seed, k])`, mỗi lần chia bằng
    `_chia_mot_luot`; chọn phương án có nhiều cặp (tập, lớp) nhất, hoà thì lệch số clip so với
    đích ít nhất, hoà nữa thì k nhỏ nhất. Vẫn thiếu lớp → `UserWarning` nêu lớp + tập thiếu.
    Kết quả chỉ phụ thuộc seed, chạy lại ra đúng như cũ.
    """
    theo_nhom: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        theo_nhom.setdefault(r.group, []).append(i)
    so_nhom = len(theo_nhom)
    if so_nhom < 3:
        raise ValueError(f"Cần ≥ 3 group để chia train/val/test, nhận {so_nhom}")

    nhom_sap = sorted(theo_nhom)
    lop_nhom = {g: frozenset(records[i].label for i in theo_nhom[g]) for g in nhom_sap}
    so_clip = {g: len(theo_nhom[g]) for g in nhom_sap}
    tong = len(records)
    n_test, n_val = round(test_frac * tong), round(val_frac * tong)
    tat_ca_lop = _lop_cua_tap(lop_nhom, nhom_sap)
    phu_toi_da = 3 * len(tat_ca_lop)

    tot_nhat: tuple[tuple[int, int, int], dict[str, list[str]]] | None = None
    for k in range(SO_LUOT_THU):
        rng = np.random.default_rng([seed, k])
        thu_tu = [nhom_sap[j] for j in rng.permutation(so_nhom)]
        tap = _chia_mot_luot(thu_tu, lop_nhom, so_clip, n_val, n_test)
        phu = sum(len(_lop_cua_tap(lop_nhom, tap[t])) for t in CAC_TAP)
        lech = abs(sum(so_clip[g] for g in tap["test"]) - n_test) + abs(
            sum(so_clip[g] for g in tap["val"]) - n_val
        )
        diem = (-phu, lech, k)
        if tot_nhat is None or diem < tot_nhat[0]:
            tot_nhat = (diem, tap)
        if phu == phu_toi_da and lech == 0:
            break  # điểm tối ưu — các k sau chỉ có thể hoà (thua vì k lớn hơn) hoặc kém
    tap = tot_nhat[1]

    thieu = [
        f"{lop}@{t}"
        for t in CAC_TAP
        for lop in sorted(tat_ca_lop - _lop_cua_tap(lop_nhom, tap[t]))
    ]
    if thieu:
        warnings.warn(
            "train_val_test: không đủ group để mọi lớp có mặt ở cả 3 tập — thiếu "
            + ", ".join(thieu),
            UserWarning,
            stacklevel=2,
        )

    idx = {t: sorted(i for g in tap[t] for i in theo_nhom[g]) for t in CAC_TAP}
    assert_no_group_leak(records, idx["train"], idx["val"])
    assert_no_group_leak(records, idx["train"], idx["test"])
    assert_no_group_leak(records, idx["val"], idx["test"])
    return idx["train"], idx["val"], idx["test"]


def official_split(
    records: Sequence[ClipRecord],
) -> tuple[list[int], list[int]]:
    """(train_idx, test_idx) theo cột official_split; bỏ bản ghi có giá trị rỗng."""
    idx_train = [i for i, r in enumerate(records) if r.official_split == "train"]
    idx_test = [i for i, r in enumerate(records) if r.official_split == "test"]
    assert_no_group_leak(records, idx_train, idx_test)
    return idx_train, idx_test
