"""Kiểm tra khung dự án: import được package, đường dẫn dữ liệu nằm ngoài repo."""

from fitcoach import LOP_BAI_TAP, LOP_CHINH
from fitcoach.paths import REPO_ROOT, data_root


def test_bon_lop_chinh():
    # Thứ tự cũ giữ nguyên, lunge thêm vào cuối (2026-11-29: lunge thay plank trong bộ 4 bài).
    assert LOP_CHINH == ("squat", "pushup", "plank", "jumpingjack", "lunge")
    assert LOP_BAI_TAP == ("squat", "pushup", "lunge", "jumpingjack")
    assert set(LOP_BAI_TAP) <= set(LOP_CHINH)


def test_du_lieu_nam_ngoai_repo():
    goc = data_root().resolve()
    assert REPO_ROOT.resolve() not in goc.parents and goc != REPO_ROOT.resolve()
