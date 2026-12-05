"""Test A06b: cách chia fold ``xao_theo_bac`` + ghi dấu cách chia/phiên bản thư viện.

Bối cảnh (KINH_NGHIEM mục F): ``StratifiedGroupKFold(shuffle=True)`` với ít group to cho
mọi seed cùng một cách xếp người QEVD; local và Kaggle chia fold khác nhau mà kết quả
không ghi đủ thông tin để biết.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fitcoach.data.manifest import ClipRecord
from fitcoach.data.split import CAC_CACH_CHIA_FOLD, group_kfold_xao
from fitcoach.seq import experiment as ex

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "tests"))
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import run_experiment as run_script  # noqa: E402
from test_seq_s1b import _bo_du_lieu, _cfg_khoi  # noqa: E402

LOP = ("jumpingjack", "khong_tap", "pushup", "squat")


def _rec(cid: str, lop: str, nhom: str) -> ClipRecord:
    return ClipRecord(clip_id=cid, source="gia", label=lop, group=nhom, path=f"{cid}.mp4",
                      fps=25.0, n_frames=100, width=320, height=240)


def _bo_giong_that() -> list[ClipRecord]:
    """Giống tầng 3: 8 'người' to (13–75 clip, nhiều lớp) + 25 group nhỏ (3–15 clip, 1 lớp)."""
    rng = np.random.default_rng(42)
    records = []
    for k, n in enumerate((75, 41, 21, 19, 15, 14, 14, 13)):
        for c in range(n):
            records.append(_rec(f"to{k}_{c}", LOP[int(rng.integers(4))], f"to:{k}"))
    for k in range(25):
        lop = LOP[[0, 2, 3][k % 3]]
        for c in range(int(rng.integers(3, 16))):
            records.append(_rec(f"nho{k}_{c}", lop, f"nho:{k:02d}"))
    return records


def _cach_xep_nhom_to(records, folds) -> frozenset:
    return frozenset(
        frozenset(records[i].group for i in te if records[i].group.startswith("to:"))
        for _, te in folds
    )


def test_xao_khong_ro_nhom_va_moi_clip_test_dung_mot_lan():
    records = _bo_giong_that()
    folds = group_kfold_xao(records, n_splits=5, seed=3)
    assert len(folds) == 5
    tat_ca = np.concatenate([te for _, te in folds])
    assert sorted(tat_ca.tolist()) == list(range(len(records)))
    for tr, te in folds:
        assert {records[i].group for i in tr}.isdisjoint({records[i].group for i in te})
        assert len(tr) + len(te) == len(records)


def test_xao_cung_seed_cung_ket_qua():
    records = _bo_giong_that()
    a = group_kfold_xao(records, 5, seed=7)
    b = group_kfold_xao(records, 5, seed=7)
    for (tr1, te1), (tr2, te2) in zip(a, b):
        assert np.array_equal(tr1, tr2) and np.array_equal(te1, te2)


def test_xao_doi_seed_thi_doi_cho_nhom_to():
    """Hồi quy lỗi chính: đổi seed phải đổi cách xếp các group TO (sklearn: 1 cách / 20 seed)."""
    records = _bo_giong_that()
    cach_xep = {_cach_xep_nhom_to(records, group_kfold_xao(records, 5, seed=s)) for s in range(10)}
    assert len(cach_xep) >= 5


def test_xao_moi_fold_du_lop_va_co_do_lon_hop_ly():
    records = _bo_giong_that()
    n = len(records)
    for s in range(5):
        for _, te in group_kfold_xao(records, 5, seed=s):
            assert {records[i].label for i in te} == set(LOP)
            # người to nhất có 75/≈400 clip → fold không thể đều tuyệt đối, nhưng không quá lệch
            assert 0.08 * n <= len(te) <= 0.35 * n


def test_xao_loi_khi_qua_it_nhom():
    records = [_rec(f"c{i}", "squat", f"g{i % 3}") for i in range(9)]
    with pytest.raises(ValueError):
        group_kfold_xao(records, n_splits=4, seed=0)
    with pytest.raises(ValueError):
        group_kfold_xao(records, n_splits=1, seed=0)


def test_sha256_cach_chia_khong_phu_thuoc_thu_tu_dau_vao():
    a = [{"seed": 0, "fold": 1, "nhom_test": ["b", "a"]}, {"seed": 0, "fold": 0, "nhom_test": ["c"]}]
    b = [{"seed": 0, "fold": 0, "nhom_test": ["c"]}, {"seed": 0, "fold": 1, "nhom_test": ["a", "b"]}]
    assert ex.sha256_cach_chia(a) == ex.sha256_cach_chia(b)
    c = [{"seed": 0, "fold": 0, "nhom_test": ["a"]}, {"seed": 0, "fold": 1, "nhom_test": ["b", "c"]}]
    assert ex.sha256_cach_chia(a) != ex.sha256_cach_chia(c)


def test_run_experiment_ghi_cach_chia(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "models": ["majority"], "seeds": [0, 1]}
    mac_dinh = ex.run_experiment(cfg, in_tien_do=False)
    assert mac_dinh["chia_fold"] == "sklearn"  # mặc định giữ kết quả cũ
    xao = ex.run_experiment({**cfg, "chia_fold": "xao_theo_bac"}, in_tien_do=False)
    xao2 = ex.run_experiment({**cfg, "chia_fold": "xao_theo_bac"}, in_tien_do=False)
    assert xao["chia_fold"] == "xao_theo_bac"
    assert xao["sha256_cach_chia"] == xao2["sha256_cach_chia"]
    assert len(xao["cac_fold"]) == 2 * 2  # 2 seed × 2 fold
    for d in xao["cac_fold"]:
        assert set(d) == {"seed", "fold", "so_clip_test", "nhom_test"}
    # mỗi seed: các fold phủ đủ 16 clip, không group nào ở hai fold
    for s in (0, 1):
        cua_seed = [d for d in xao["cac_fold"] if d["seed"] == s]
        assert sum(d["so_clip_test"] for d in cua_seed) == 16
        tat_ca_nhom = [g for d in cua_seed for g in d["nhom_test"]]
        assert len(tat_ca_nhom) == len(set(tat_ca_nhom))
    # sha tính lại độc lập từ cac_fold khớp
    assert ex.sha256_cach_chia(xao["cac_fold"]) == xao["sha256_cach_chia"]
    with pytest.raises(ValueError):
        ex.run_experiment({**cfg, "chia_fold": "khong_co"}, in_tien_do=False)


def test_cac_cach_chia_dang_ky():
    assert set(CAC_CACH_CHIA_FOLD) == {"sklearn", "xao_theo_bac"}


def test_run_script_ghi_phien_ban_thu_vien(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "models": ["majority"], "chia_fold": "xao_theo_bac",
           "out_json": str(tmp_path / "o" / "x.json"), "out_md": str(tmp_path / "o" / "x.md")}
    file_yaml = tmp_path / "x.yaml"
    file_yaml.write_text(json.dumps(cfg), encoding="utf-8")
    assert run_script.main(["--config", str(file_yaml)]) == 0
    kq = json.loads((tmp_path / "o" / "x.json").read_text(encoding="utf-8"))
    tv = kq["metadata"]["thu_vien"]
    assert set(tv) == {"numpy", "scikit-learn", "scipy", "torch", "pyyaml"}
    assert tv["numpy"] == np.__version__
    md = (tmp_path / "o" / "x.md").read_text(encoding="utf-8")
    assert "xao_theo_bac" in md and kq["sha256_cach_chia"][:16] in md


def test_run_script_lay_commit_truoc_khi_chay(tmp_path, monkeypatch):
    """Commit trong lúc thí nghiệm đang chạy không được ghi đè mã commit của code đã chạy."""
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "models": ["majority"],
           "out_json": str(tmp_path / "o" / "y.json"), "out_md": str(tmp_path / "o" / "y.md")}
    file_yaml = tmp_path / "y.yaml"
    file_yaml.write_text(json.dumps(cfg), encoding="utf-8")
    trang_thai = {"da_chay": False}
    chay_that = run_script.run_experiment

    def chay_gia(*a, **k):
        kq = chay_that(*a, **k)
        trang_thai["da_chay"] = True
        return kq

    monkeypatch.setattr(run_script, "run_experiment", chay_gia)
    monkeypatch.setattr(run_script, "git_commit",
                        lambda goc=None: "sau" if trang_thai["da_chay"] else "truoc")
    assert run_script.main(["--config", str(file_yaml)]) == 0
    kq = json.loads((tmp_path / "o" / "y.json").read_text(encoding="utf-8"))
    assert kq["metadata"]["git_commit"] == "truoc"


def test_git_commit_doc_file_goi_khi_khong_co_git(tmp_path):
    """Gói Kaggle không có .git: lấy mã từ GIT_COMMIT.txt (lượt S1c Kaggle ghi None)."""
    assert run_script.git_commit(tmp_path) is None
    (tmp_path / "GIT_COMMIT.txt").write_text("abc123\n", encoding="utf-8")
    assert run_script.git_commit(tmp_path) == "abc123+goi"
