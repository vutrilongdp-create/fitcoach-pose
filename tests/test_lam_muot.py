"""Test A07: làm mượt theo thời gian (``fitcoach.seq.lam_muot``) + script đánh giá."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fitcoach.seq import lam_muot as lm

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "tests"))
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import danh_gia_lam_muot as dg  # noqa: E402
from test_seq_s1b import _bo_du_lieu, _cfg_khoi  # noqa: E402


def _mot_nong(nhan, so_lop=3):
    return np.eye(so_lop)[np.asarray(nhan)]


def test_k1_m1_khong_doi_gi():
    nhan = np.array([0, 1, 0, 2, 2, 1, 0])
    p = _mot_nong(nhan)
    assert np.array_equal(lm.trung_binh_truot(p, 1), nhan)
    assert np.array_equal(lm.bo_phieu_truot(nhan, 1, 3), nhan)
    assert np.array_equal(lm.giu_trang_thai(nhan, 1), nhan)


def test_trung_binh_xoa_nhay_mot_cua_so():
    nhan = np.array([0, 0, 0, 1, 0, 0, 0])
    assert np.array_equal(lm.trung_binh_truot(_mot_nong(nhan), 3), np.zeros(7, int))


def test_trung_binh_la_nhan_qua():
    """Đổi tương lai không được đổi dự đoán ở hiện tại."""
    rng = np.random.default_rng(0)
    p = rng.random((20, 4))
    a = lm.trung_binh_truot(p, 5)
    p2 = p.copy()
    p2[12:] = rng.random((8, 4))
    b = lm.trung_binh_truot(p2, 5)
    assert np.array_equal(a[:12], b[:12])


def test_trung_binh_khop_cach_tinh_tham():
    rng = np.random.default_rng(1)
    p = rng.random((15, 3))
    k = 4
    mong = np.array([p[max(0, t - k + 1): t + 1].mean(axis=0).argmax() for t in range(15)])
    assert np.array_equal(lm.trung_binh_truot(p, k), mong)


def test_bo_phieu_hoa_chon_gan_nhat():
    # cửa sổ [0, 1] (k=2): hoà → chọn nhãn gần nhất là 1
    assert lm.bo_phieu_truot(np.array([0, 1]), 2, 2).tolist() == [0, 1]
    assert lm.bo_phieu_truot(np.array([0, 0, 1, 0, 0]), 3, 2).tolist() == [0, 0, 0, 0, 0]


def test_giu_trang_thai_can_m_lien_tiep():
    nhan = np.array([0, 1, 0, 1, 1, 1, 0])
    assert lm.giu_trang_thai(nhan, 2).tolist() == [0, 0, 0, 0, 1, 1, 1]
    # ứng viên đổi giữa chừng phải đếm lại từ đầu
    assert lm.giu_trang_thai(np.array([0, 1, 2, 2, 2]), 2).tolist() == [0, 0, 0, 2, 2]


def test_lam_muot_sai_cach_va_tham_so():
    with pytest.raises(ValueError):
        lm.lam_muot(np.ones((3, 2)), "khong_co", 3)
    with pytest.raises(ValueError):
        lm.trung_binh_truot(np.ones((3, 2)), 0)


def test_thu_tu_luong_giu_thu_tu_trong_clip():
    clip = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    tt = lm.thu_tu_luong(clip, np.random.default_rng(3))
    assert sorted(tt.tolist()) == list(range(9))
    for c in (0, 1, 2):
        vi_tri = tt[clip[tt] == c]
        assert vi_tri.tolist() == sorted(vi_tri.tolist())  # thứ tự thời gian giữ nguyên
        # các cửa sổ của một clip nằm liền nhau trong luồng
        trong_luong = np.flatnonzero(clip[tt] == c)
        assert trong_luong.max() - trong_luong.min() + 1 == len(trong_luong)


def test_do_tre_chuyen():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2])
    p = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    # chuyển sang 1 ở vị trí 3: đúng từ vị trí 5 → trễ 2; sang 2 ở vị trí 7: không bắt kịp → 2, False
    assert lm.do_tre_chuyen(y, p) == [(2, True), (2, False)]
    assert lm.do_tre_chuyen(np.zeros(5, int), np.zeros(5, int)) == []


def test_so_doan_sai():
    y = np.zeros(8, int)
    assert lm.so_doan_sai(y, y) == 0
    assert lm.so_doan_sai(y, np.array([1, 1, 0, 0, 2, 0, 1, 1])) == 3


def test_script_k1_khop_run_experiment(tmp_path, monkeypatch):
    """Không làm mượt + bối cảnh trong clip phải ra ĐÚNG F1 cửa sổ của run_experiment
    (cùng fold, cùng RF) — bảo đảm script lặp lại đúng vòng fold."""
    from fitcoach.seq import experiment as ex

    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "models": ["rf", "knn"], "seeds": [0, 1],
           "chia_fold": "xao_theo_bac",
           "bo_cua_so_dung_yen": {"nguong": 0.02, "nguon": ["qualcomm_fitcoach_qevd"]}}
    goc = ex.run_experiment(cfg, in_tien_do=False)
    file_yaml = tmp_path / "c.yaml"
    file_yaml.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp_path / "o" / "lm"
    assert dg.main(["--config", str(file_yaml), "--seeds", "0,1", "--out", str(out)]) == 0
    kq = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert kq["sha256_cach_chia"] == goc["sha256_cach_chia"]
    for ten in ("rf", "knn"):
        mong = {(g["seed"], g["fold"]): g["f1_cua_so"] for g in goc["ket_qua"][ten]["gia_tri_tung_lan"]}
        for lan in (l for l in kq["cac_lan"] if l["model"] == ten):
            f1 = lan["ket_qua"]["trung_binh:1"]["trong_clip"]["f1_cua_so"]
            # run_experiment làm tròn 6 chữ số
            assert f1 == pytest.approx(mong[(lan["seed"], lan["fold"])], abs=1e-6)
            # không làm mượt thì luồng và trong clip cùng F1 (chỉ đổi thứ tự cửa sổ)
            assert lan["ket_qua"]["trung_binh:1"]["luong"]["f1_cua_so"] == pytest.approx(f1)
    assert "## RF" in out.with_suffix(".md").read_text(encoding="utf-8")


def test_thu_tu_buoi_tap_khoi_dai_va_xen_nghi():
    # 12 clip × 10 cửa sổ: 4 nghỉ (lớp 0), 4 lớp 1, 4 lớp 2
    clip = np.repeat(np.arange(12), 10)
    y = np.repeat([0] * 4 + [1] * 4 + [2] * 4, 10)
    tt = lm.thu_tu_buoi_tap(clip, y, np.random.default_rng(0), lop_nghi=0, khoi_cua_so=20)
    assert sorted(tt.tolist()) == list(range(120))
    y_bt = y[tt]
    # các khối cùng nhãn dài ≥ 20 cửa sổ, khối đầu là nghỉ, nghỉ xen giữa khối tập
    ranh = np.flatnonzero(y_bt[1:] != y_bt[:-1]) + 1
    do_dai = np.diff(np.concatenate([[0], ranh, [120]]))
    assert do_dai.min() >= 20
    nhan_khoi = y_bt[np.concatenate([[0], ranh])]
    # 2 khối nghỉ + 4 khối tập → nghỉ, tập, nghỉ, tập, rồi hai khối tập còn lại nối nhau
    assert list(nhan_khoi[[0, 2]]) == [0, 0] and 0 not in nhan_khoi[[1, 3, 4, 5]]
    # clip không bị cắt, thứ tự trong clip giữ nguyên
    for c in range(12):
        v = np.flatnonzero(clip[tt] == c)
        assert v.max() - v.min() + 1 == 10 and tt[v].tolist() == sorted(tt[v].tolist())
