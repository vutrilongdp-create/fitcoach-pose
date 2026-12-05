"""Test chia tập theo group (task D02): không rò group, lặp lại theo seed, phủ lớp."""

import numpy as np
import pytest

# 4 nhãn giả lập cố định (các ca hồi quy bên dưới ghi cứng "plank"; plank vẫn là nhãn hợp lệ).
LOP_CHINH = ("squat", "pushup", "plank", "jumpingjack")
from fitcoach.data.manifest import ClipRecord
from fitcoach.data.split import (
    assert_no_group_leak,
    group_kfold,
    official_split,
    train_val_test,
)


def tao_bo(so_lop_nhom: int = 10, clip_per_group: int = 3):
    """Dữ liệu giả 4 lớp × 10 group mỗi lớp (40 group, 120 clip), mỗi group 3 clip."""
    records = []
    for ci, lop in enumerate(LOP_CHINH):
        for g in range(so_lop_nhom):
            nhom = f"ucf101:g{ci:01d}{g:02d}"
            for c in range(clip_per_group):
                records.append(
                    ClipRecord(
                        clip_id=f"{lop}_{nhom}_{c}",
                        source="ucf101",
                        label=lop,
                        group=nhom,
                        path=f"raw/ucf101/{lop}_{nhom}_{c}.avi",
                        fps=30.0,
                        n_frames=100 + c,
                        width=320,
                        height=240,
                    )
                )
    return records


def cac_nhom(records, idx):
    return {records[i].group for i in idx}


# --- group_kfold --------------------------------------------------------------


def test_group_kfold_khong_ro_va_du_hop():
    records = tao_bo()
    folds = group_kfold(records, n_splits=5, seed=0)
    assert len(folds) == 5
    tat_ca_test = np.concatenate([te for _, te in folds])
    assert sorted(tat_ca_test.tolist()) == list(range(len(records)))  # mỗi clip test đúng 1 lần
    for idx_train, idx_test in folds:
        assert_no_group_leak(records, idx_train, idx_test)  # tự nó không raise
        assert cac_nhom(records, idx_train).isdisjoint(cac_nhom(records, idx_test))


def test_group_kfold_cung_seed_cung_ket_qua():
    records = tao_bo()
    folds1 = group_kfold(records, 5, seed=123)
    folds2 = group_kfold(records, 5, seed=123)
    for (tr1, te1), (tr2, te2) in zip(folds1, folds2):
        assert np.array_equal(tr1, tr2) and np.array_equal(te1, te2)


def test_group_kfold_seed_khac_ket_qua_khac():
    records = tao_bo()
    folds1 = group_kfold(records, 5, seed=0)
    folds2 = group_kfold(records, 5, seed=999)
    khac = any(
        not np.array_equal(te1, te2)
        for (_, te1), (_, te2) in zip(folds1, folds2)
    )
    assert khac


def test_group_kfold_tham_so_sai():
    records = tao_bo()
    with pytest.raises(ValueError):
        group_kfold(records, n_splits=1)
    with pytest.raises(ValueError):
        group_kfold(records, n_splits=100)  # > số group


# --- assert_no_group_leak -----------------------------------------------------


def test_ro_group_bao_loi():
    records = tao_bo()
    idx_b = [i for i, r in enumerate(records) if i != 0 and r.group == records[0].group]
    with pytest.raises(AssertionError, match="Rò rỉ group"):
        assert_no_group_leak(records, [0], idx_b)


def test_khong_ro_khong_bao_loi():
    records = tao_bo()
    nhom_dau = records[0].group
    idx_khac = [i for i, r in enumerate(records) if r.group != nhom_dau]
    assert_no_group_leak(records, [0], idx_khac)  # không raise


# --- train_val_test -----------------------------------------------------------


def test_train_val_test_khong_ro_du_va_phu_lop():
    records = tao_bo()
    idx_train, idx_val, idx_test = train_val_test(records, seed=0)
    for idx in (idx_train, idx_val, idx_test):
        assert len(idx) > 0
    assert_no_group_leak(records, idx_train, idx_val)
    assert_no_group_leak(records, idx_train, idx_test)
    assert_no_group_leak(records, idx_val, idx_test)
    # không mất bản ghi, không trùng
    tat_ca = sorted(idx_train + idx_val + idx_test)
    assert tat_ca == list(range(len(records)))
    # mỗi lớp có mặt ở cả 3 tập
    for ten, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        lop = {records[i].label for i in idx}
        assert lop == set(LOP_CHINH), ten


def test_train_val_test_ty_le_theo_nhom():
    records = tao_bo()  # 40 group
    idx_train, idx_val, idx_test = train_val_test(records, val_frac=0.15, test_frac=0.15, seed=0)
    so_nhom = len({r.group for r in records})
    assert len(cac_nhom(records, idx_test)) == round(40 * 0.15) == 6
    assert len(cac_nhom(records, idx_val)) == round(40 * 0.15) == 6
    # train nhận phần còn lại, số nhóm cộng lại đủ
    assert (
        len(cac_nhom(records, idx_train))
        + len(cac_nhom(records, idx_val))
        + len(cac_nhom(records, idx_test))
        == so_nhom
    )


def test_train_val_test_cung_seed_cung_ket_qua():
    records = tao_bo()
    a = train_val_test(records, seed=7)
    b = train_val_test(records, seed=7)
    assert a == b


def test_train_val_test_seed_khac_ket_qua_khac():
    records = tao_bo()
    a = train_val_test(records, seed=0)
    b = train_val_test(records, seed=1)
    assert a != b


def test_train_val_test_it_nhom():
    # 4 group: mỗi tập 1–2 nhóm vẫn chia được, không rò.
    records = tao_bo(so_lop_nhom=1)  # 4 group, mỗi lớp 1 group → không thể phủ lớp → cảnh báo
    with pytest.warns(UserWarning, match="không đủ group"):
        idx_train, idx_val, idx_test = train_val_test(records, seed=0)
    tat_ca = sorted(idx_train + idx_val + idx_test)
    assert tat_ca == list(range(len(records)))
    for idx in (idx_train, idx_val, idx_test):
        assert len(idx) > 0  # mỗi tập ≥ 1 group


def bo_don_lop(so_group_theo_lop, clip_per_group=1):
    """Mỗi group một lớp; số group của từng lớp theo thứ tự LOP_CHINH."""
    records = []
    for ci, (lop, n) in enumerate(zip(LOP_CHINH, so_group_theo_lop)):
        for g in range(n):
            nhom = f"g{ci}_{g:02d}"
            for c in range(clip_per_group):
                records.append(
                    ClipRecord(
                        clip_id=f"{nhom}_{c}",
                        source="gia_lap",
                        label=lop,
                        group=nhom,
                        path=f"raw/gia_lap/{nhom}_{c}.avi",
                        fps=30.0,
                        n_frames=100,
                        width=320,
                        height=240,
                    )
                )
    return records


def test_train_val_test_moi_lop_3_group_phu_du():
    """Probe của checker lần 3: mỗi lớp đúng 3 group đơn lớp, 1 clip/group, seed=0, tỷ lệ mặc định.

    Quota cứng theo số group (bản cũ) không phủ được; thuật toán lớp-hiếm-trước phải phủ đủ.
    """
    records = bo_don_lop((3, 3, 3, 3))
    for seed in (0, 1, 2):
        idx_train, idx_val, idx_test = train_val_test(records, seed=seed)
        for ten, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
            assert {records[i].label for i in idx} == set(LOP_CHINH), (seed, ten)


def test_train_val_test_lop_chi_2_group_canh_bao_khong_loi():
    """Squat chỉ có 2 group → không thể có mặt ở cả 3 tập: không raise, có UserWarning nêu squat."""
    records = bo_don_lop((2, 3, 3, 3))
    with pytest.warns(UserWarning, match="squat@"):
        idx_train, idx_val, idx_test = train_val_test(records, seed=0)
    assert sorted(idx_train + idx_val + idx_test) == list(range(len(records)))
    # các lớp còn lại (đủ 3 group) vẫn phải có mặt ở cả 3 tập
    for idx in (idx_train, idx_val, idx_test):
        assert {records[i].label for i in idx} >= {"pushup", "plank", "jumpingjack"}


def test_train_val_test_du_lop_khong_canh_bao(recwarn):
    records = tao_bo()
    train_val_test(records, seed=3)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_train_val_test_quota_theo_so_clip():
    """Group có số clip khác nhau: số clip val/test sát đích (lệch ≤ cỡ group lớn nhất)."""
    records = []
    for ci, lop in enumerate(LOP_CHINH):
        for g in range(8):
            nhom = f"g{ci}_{g}"
            for c in range(1 + (g % 4)):  # 1..4 clip mỗi group
                records.append(
                    ClipRecord(clip_id=f"{nhom}_{c}", source="gia_lap", label=lop, group=nhom,
                               path=f"raw/{nhom}_{c}.avi", fps=30.0, n_frames=50,
                               width=320, height=240)
                )
    tong = len(records)
    idx_train, idx_val, idx_test = train_val_test(records, val_frac=0.2, test_frac=0.2, seed=5)
    assert abs(len(idx_test) - round(0.2 * tong)) <= 4
    assert abs(len(idx_val) - round(0.2 * tong)) <= 4
    assert len(idx_train) == tong - len(idx_val) - len(idx_test)


def test_train_val_test_qua_it_nhom_bao_loi():
    records = tao_bo(so_lop_nhom=0)  # rỗng → 0 group
    with pytest.raises(ValueError):
        train_val_test(records)


def test_train_val_test_hoi_lop_khong_mat_lop_tap_cho():
    """Hồi quy (phản hồi checker lần 1 — [nâng]).

    Cấu hình tái hiện lỗi của checker: 3/3/3/31 group theo 4 lớp (LOP_CHINH), mỗi group 1
    clip, tên nhóm f"g{ci}_{g:02}", seed=1, tỷ lệ mặc định. Lỗi cũ: khi tập test thiếu plank,
    hàm lấy nhóm plank DUY NHẤT của train (mất plank ở train) thay vì lấy 1 trong 2 nhóm
    plank của val. Yêu cầu: sau chia, cả train/val/test đều đủ 4 lớp.
    """
    records = []
    so_group_theo_lop = (3, 3, 3, 31)
    for ci, (lop, n) in enumerate(zip(LOP_CHINH, so_group_theo_lop)):
        for g in range(n):
            nhom = f"g{ci}_{g:02d}"
            records.append(
                ClipRecord(
                    clip_id=nhom,
                    source="gia_lap",
                    label=lop,
                    group=nhom,
                    path=f"raw/gia_lap/{nhom}.avi",
                    fps=30.0,
                    n_frames=100,
                    width=320,
                    height=240,
                )
            )
    idx_train, idx_val, idx_test = train_val_test(records, seed=1)
    for ten, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        lop = {records[i].label for i in idx}
        assert lop == set(LOP_CHINH), ten
    # số nhóm plank (lớp khan hiếm nhất) phải đủ ở cả 3 tập, không rò
    idx_tu_dienn = {"train": idx_train, "val": idx_val, "test": idx_test}
    for ten_a, idx_a in idx_tu_dienn.items():
        for ten_b, idx_b in idx_tu_dienn.items():
            if ten_a < ten_b:
                assert_no_group_leak(records, idx_a, idx_b)


def test_train_val_test_group_da_lop():
    """Hồi quy (phản hồi checker lần 2 — [nâng]): group chứa NHIỀU lớp.

    Cấu hình tái hiện lỗi của checker: 9 group, mỗi group một clip cho từng nhãn:
    g0={plank,jumpingjack}, g1={plank,jumpingjack}, g2={plank},
    g3={pushup,plank,jumpingjack}, g4={jumpingjack}, g5={plank},
    g6={squat,pushup}, g7={squat,plank,jumpingjack}, g8={squat,pushup}.
    val_frac=test_frac=1/3, seed=0. Lỗi cũ: train={g0,g4,g7} thiếu pushup; checker chỉ ra
    hoán đổi g0↔g3 giúp cả 3 tập đủ 4 lớp nhưng bị loại vì val "tạm mất jumpingjack" khi
    bỏ g3 mà chưa tính g0 bù lại. Yêu cầu: đủ 4 lớp cả 3 tập, giữ quota 3 nhóm/tập, không rò.
    """
    nhom_lop = {
        "g0": ("plank", "jumpingjack"),
        "g1": ("plank", "jumpingjack"),
        "g2": ("plank",),
        "g3": ("pushup", "plank", "jumpingjack"),
        "g4": ("jumpingjack",),
        "g5": ("plank",),
        "g6": ("squat", "pushup"),
        "g7": ("squat", "plank", "jumpingjack"),
        "g8": ("squat", "pushup"),
    }
    records = []
    for nhom, cac_lop in nhom_lop.items():
        for lop in cac_lop:  # mỗi group một clip cho từng nhãn
            records.append(
                ClipRecord(
                    clip_id=f"{nhom}_{lop}",
                    source="gia_lap",
                    label=lop,
                    group=nhom,
                    path=f"raw/gia_lap/{nhom}.avi",
                    fps=30.0,
                    n_frames=100,
                    width=320,
                    height=240,
                )
            )
    idx_train, idx_val, idx_test = train_val_test(
        records, val_frac=1 / 3, test_frac=1 / 3, seed=0
    )
    # đủ 4 lớp ở cả 3 tập
    for ten, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        lop = {records[i].label for i in idx}
        assert lop == set(LOP_CHINH), ten
    # quota theo SỐ CLIP (leader chốt ở lần 3): 17 clip × 1/3 → đích 6 clip cho val và test;
    # mỗi group ≤ 3 clip nên lệch đích không quá 2 clip mỗi tập
    tong = len(records)
    assert tong == 17
    assert abs(len(idx_val) - round(tong / 3)) <= 2
    assert abs(len(idx_test) - round(tong / 3)) <= 2
    # không rò group
    assert_no_group_leak(records, idx_train, idx_val)
    assert_no_group_leak(records, idx_train, idx_test)
    assert_no_group_leak(records, idx_val, idx_test)


# --- official_split -----------------------------------------------------------


def tao_bo_official():
    records = tao_bo()
    for i, r in enumerate(records):
        # mỗi group cùng 1 giá trị split để không rò; 1/3 test, 2/3 train, phần cuối rỗng
        g = int(r.group[-2:])
        r.official_split = ("test" if g % 3 == 0 else "train") if g < 5 else ""
    return records


def test_official_split_dung_chi_so():
    records = tao_bo_official()
    idx_train, idx_test = official_split(records)
    assert all(records[i].official_split == "train" for i in idx_train)
    assert all(records[i].official_split == "test" for i in idx_test)
    # dòng rỗng bị bỏ
    assert len(idx_train) + len(idx_test) == sum(
        1 for r in records if r.official_split in ("train", "test")
    )
    assert_no_group_leak(records, idx_train, idx_test)


def test_official_split_ro_group_bao_loi():
    records = tao_bo()
    # cố tình cho cùng một group vào cả train lẫn test
    records[0].official_split = "train"
    records[1].official_split = "test"  # cùng group với records[0]
    with pytest.raises(AssertionError, match="Rò rỉ group"):
        official_split(records)
