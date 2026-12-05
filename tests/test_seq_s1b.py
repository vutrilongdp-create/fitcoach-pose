"""Test A06 / S1b — nhiều manifest, lọc clip, cache đối chứng, cửa sổ đứng yên,
ngân sách bước, trọng số lớp, metric mới, profiling, chạy khói. Dữ liệu giả, nhanh.

Mọi kỳ vọng số viết TAY (không gọi lại cùng công thức production).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import profile_models as pm  # noqa: E402
import run_experiment as run_script  # noqa: E402
from fitcoach.seq import experiment as ex  # noqa: E402

NGUON_QEVD = "qualcomm_fitcoach_qevd"
DAU_MANIFEST = (
    "clip_id,source,label,variant,group,path,fps,n_frames,width,height,"
    "has_keypoints,official_split,frame_start,frame_end,rotate\n"
)


# ------------------------------------------------------------ dữ liệu giả ----


def _kps_gia(T: int, bien_do: float, rng, lech_x: float = 0.0) -> np.ndarray:
    """Khung xương pixel: vai y=50, hông y=100 (thân 50 px), dao động sin biên độ ``bien_do``."""
    kps = np.zeros((T, 17, 3), dtype=np.float32)
    kps[:, :, 0] = 100.0 + lech_x + rng.normal(0, 3, 17)[None, :]
    kps[:, :, 1] = np.linspace(20, 160, 17)[None, :]
    kps[:, 5, 1] = kps[:, 6, 1] = 50.0
    kps[:, 11, 1] = kps[:, 12, 1] = 100.0
    pha = np.sin(np.arange(T) * 2 * np.pi / 12.0)[:, None]
    kps[:, :, 0] += bien_do * pha
    kps[:, :, 1] += bien_do * pha
    kps[:, :, :2] += rng.normal(0, 0.05, (T, 17, 2))
    kps[:, :, 2] = 0.9
    return kps


def _ghi_npz(thu_muc: Path, clip_id: str, kps, detected, co_hop: bool = True) -> None:
    thu_muc.mkdir(parents=True, exist_ok=True)
    T = len(kps)
    them = {}
    if co_hop:
        hop = np.zeros((T, 4), dtype=np.float32)
        hop[:, 1], hop[:, 3] = 10.0, 160.0  # chiều cao hộp 150 px
        hop[:, 0], hop[:, 2] = 50.0, 150.0
        them["boxes"] = hop
    np.savez_compressed(
        thu_muc / (ex.ten_an_toan_cache(clip_id) + ".npz"),
        kps17=kps.astype(np.float32),
        raw33=np.zeros((T, 0, 4), dtype=np.float32),
        timestamps_ms=np.arange(T, dtype=np.float32) * 40.0,
        detected=np.asarray(detected, dtype=bool),
        fps=np.asarray(25.0, dtype=np.float32),
        model_name=np.asarray("fake"),
        mediapipe_version=np.asarray(""),
        **them,
    )


def _ghi_manifest(duong: Path, hang: list[tuple]) -> None:
    """hang: (clip_id, source, label, group)."""
    duong.parent.mkdir(parents=True, exist_ok=True)
    noi = [
        f"{c},{s},{l},,{g},raw/{i}.mp4,25.0,60,320,240,False,,0,0,0"
        for i, (c, s, l, g) in enumerate(hang)
    ]
    duong.write_text(DAU_MANIFEST + "\n".join(noi) + "\n", encoding="utf-8")


def _bo_du_lieu(tmp_path: Path, monkeypatch, cache: str = "kps_a", co_hop: bool = True):
    """Hai manifest: ucf_gia (8 clip tập, chuyển động) + QEVD giả (4 khong_tap đứng yên,
    4 pushup: 2 chuyển động + 2 đứng yên). T = 60 khung @25 fps."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    rng = np.random.default_rng(0)
    thu_muc = tmp_path / "cache" / cache
    hang_ucf, hang_qevd = [], []
    for i in range(8):
        lop = "squat" if i % 2 == 0 else "pushup"
        cid = f"ucf:{i:02d}"
        hang_ucf.append((cid, "ucf_gia", lop, f"ucf:g{i}"))
        _ghi_npz(thu_muc, cid, _kps_gia(60, 10.0, rng, 5.0 if lop == "squat" else -5.0),
                 np.ones(60, bool), co_hop)
    for i in range(8):
        lop = "khong_tap" if i < 4 else "pushup"
        bien_do = 0.0 if (lop == "khong_tap" or i >= 6) else 10.0
        cid = f"qevd:{i:02d}"
        hang_qevd.append((cid, NGUON_QEVD, lop, f"qevd_nguoi:{'ABCD'[i % 4]}"))
        _ghi_npz(thu_muc, cid, _kps_gia(60, bien_do, rng), np.ones(60, bool), co_hop)
    m1, m2 = tmp_path / "manifests" / "ucf.csv", tmp_path / "manifests" / "qevd.csv"
    _ghi_manifest(m1, hang_ucf)
    _ghi_manifest(m2, hang_qevd)
    return m1, m2


def _cfg_khoi(m1: Path, m2: Path) -> dict:
    return {
        "ten": "S1b_test",
        "manifests": [str(m1), str(m2)],
        "cache_out_name": "kps_a",
        "kind": "coords+angles",
        "win_s": 1.0,
        "hop_s": 0.5,
        "n_splits": 2,
        "seeds": [0],
        "val_frac": 0.3,
        "models": ["gru", "rf"],
        "ngan_sach_buoc": 20,
        "danh_gia_moi": 5,
        "dung_som_sau_lan_danh_gia": 0,
        "batch": 8,
        "lr": 0.001,
        "trong_so_lop": "can_bang",
        "thiet_bi": "cpu",
        "so_luong_cpu": 1,
    }


# ------------------------------------------------- 1. nhiều manifest ----


def test_nap_nhieu_manifest_noi_theo_thu_tu(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    records = ex.nap_records([m1, m2])
    assert len(records) == 16
    assert records[0].clip_id == "ucf:00" and records[8].clip_id == "qevd:00"
    du, records_du = ex.nap_windows([m1, m2], "kps_a", "coords", 1.0, 0.5, in_tien_do=False)
    assert len(records_du) == 16
    assert du.cac_lop == ("khong_tap", "pushup", "squat")
    assert set(du.sources.tolist()) == {"ucf_gia", NGUON_QEVD}
    assert len(du.sources) == len(du.y) == len(du.chuyen_dong)
    # manifest đơn (chuỗi) vẫn chạy như A04
    du1, r1 = ex.nap_windows(str(m1), "kps_a", "coords", 1.0, 0.5, in_tien_do=False)
    assert len(r1) == 8


def test_clip_id_trung_giua_manifest_loi(tmp_path, monkeypatch):
    m1, _ = _bo_du_lieu(tmp_path, monkeypatch)
    m3 = tmp_path / "manifests" / "trung.csv"
    _ghi_manifest(m3, [("ucf:03", "khac", "squat", "khac:g1")])
    with pytest.raises(ValueError, match="clip_id trùng"):
        ex.nap_records([m1, m3])


def test_group_trung_khac_source_loi(tmp_path, monkeypatch):
    m1, _ = _bo_du_lieu(tmp_path, monkeypatch)
    m3 = tmp_path / "manifests" / "nhom.csv"
    _ghi_manifest(m3, [("moi:00", "bo_khac", "squat", "ucf:g1")])
    with pytest.raises(ValueError, match="hai source"):
        ex.nap_records([m1, m3])


# -------------------------------------------- 2. ty_le_nguoi_toi_thieu ----


def test_loc_clip_it_nguoi_va_dem_ly_do(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    rng = np.random.default_rng(1)
    co_nguoi = np.zeros(60, bool)
    co_nguoi[:18] = True  # 30% khung có người
    _ghi_npz(tmp_path / "cache" / "kps_a", "qevd:05", _kps_gia(60, 10.0, rng), co_nguoi)
    du, records_du = ex.nap_windows(
        [m1, m2], "kps_a", "coords", 1.0, 0.5, in_tien_do=False, ty_le_nguoi_toi_thieu=0.5
    )
    assert "qevd:05" not in {r.clip_id for r in records_du}
    assert len(records_du) == 15
    assert du.bo_qua_chi_tiet == {f"{NGUON_QEVD}|pushup|it_nguoi": 1}
    assert du.so_clip_bo_qua == 1
    # ngưỡng 0 (mặc định) → giữ
    _, r0 = ex.nap_windows([m1, m2], "kps_a", "coords", 1.0, 0.5, in_tien_do=False)
    assert len(r0) == 16


# ------------------------------------------------- 3. cache_doi_chung ----


def test_cache_doi_chung_cung_tap_clip_hai_chieu(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch, cache="kps_a")
    _bo_du_lieu(tmp_path, monkeypatch, cache="kps_b", co_hop=False)
    (tmp_path / "cache" / "kps_b" / "ucf_02.npz").unlink()  # thiếu ở B
    (tmp_path / "cache" / "kps_a" / "qevd_06.npz").unlink()  # thiếu ở A
    du_a, r_a = ex.nap_windows([m1, m2], "kps_a", "coords", 1.0, 0.5,
                               in_tien_do=False, cache_doi_chung="kps_b")
    du_b, r_b = ex.nap_windows([m1, m2], "kps_b", "coords", 1.0, 0.5,
                               in_tien_do=False, cache_doi_chung="kps_a")
    ids_a = [r.clip_id for r in r_a]
    assert ids_a == [r.clip_id for r in r_b]
    assert "ucf:02" not in ids_a and "qevd:06" not in ids_a and len(ids_a) == 14
    assert ex.sha256_danh_sach_clip(r_a) == ex.sha256_danh_sach_clip(r_b)
    assert du_a.bo_qua_chi_tiet == {
        "ucf_gia|squat|doi_chung_thieu_cache": 1,
        f"{NGUON_QEVD}|pushup|thieu_cache": 1,
    }
    assert du_b.bo_qua_chi_tiet == {
        "ucf_gia|squat|thieu_cache": 1,
        f"{NGUON_QEVD}|pushup|doi_chung_thieu_cache": 1,
    }


# ------------------------------------------------ 1b. chỉ số chuyển động ----


def test_chi_so_chuyen_dong_tinh_tay():
    # 4 khung, mọi khớp x luân phiên 0/10 → std x = 5, y không đổi → std y = 0
    kps = np.zeros((4, 17, 3))
    kps[:, :, 0] = np.array([0, 10, 0, 10])[:, None]
    kps[:, 5, 1] = kps[:, 6, 1] = 0.0
    kps[:, 11, 1] = kps[:, 12, 1] = 40.0  # thân 40 px
    hop = np.tile([0.0, 0.0, 50.0, 100.0], (4, 1))  # cao 100
    co = np.ones(4, bool)
    # mean qua (17 khớp × 2 trục) = (5 + 0)/2 = 2.5 → /100 = 0.025
    assert ex.chi_so_chuyen_dong(kps, co, hop) == pytest.approx(0.025)
    # không có hộp → chia chiều dài thân 40 → 2.5/40 = 0.0625
    assert ex.chi_so_chuyen_dong(kps, co, None) == pytest.approx(0.0625)
    # < 80% khung có người → NaN
    assert np.isnan(ex.chi_so_chuyen_dong(kps, np.array([1, 1, 1, 0], bool), hop))


def test_mask_dung_yen_chi_lop_tap_cua_nguon_chi_dinh(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    du, records_du = ex.nap_windows([m1, m2], "kps_a", "coords", 1.0, 0.5, in_tien_do=False)
    assert not ex.mask_cua_so_dung_yen(du, None).any()  # tắt
    mask = ex.mask_cua_so_dung_yen(du, {"nguong": 0.02, "nguon": [NGUON_QEVD]})
    clip_bi_bo = {records_du[c].clip_id for c in np.unique(du.clip_of_window[mask])}
    # chỉ 2 clip pushup QEVD đứng yên; khong_tap đứng yên KHÔNG bị bỏ; UCF không bị bỏ
    assert clip_bi_bo == {"qevd:06", "qevd:07"}
    tk = ex.thong_ke_dung_yen(du, 0.02)
    assert tk[f"{NGUON_QEVD}|khong_tap"]["ty_le_dung_yen"] == 1.0
    assert tk[f"{NGUON_QEVD}|pushup"]["ty_le_dung_yen"] == 0.5
    assert tk["ucf_gia|squat"]["ty_le_dung_yen"] == 0.0


# ------------------------------------------------- 4. ngân sách bước ----


class _ModelGia(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(6, 2)

    def forward(self, x):
        return self.lin(x.reshape(x.shape[0], -1))


def _du_train_gia(n: int = 10):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 2, 3, generator=g), torch.tensor([0, 1] * (n // 2))


def _dem_step(monkeypatch) -> list:
    dem = []
    goc = torch.optim.Adam.step

    def step_dem(self, *a, **k):
        dem.append(1)
        return goc(self, *a, **k)

    monkeypatch.setattr(torch.optim.Adam, "step", step_dem)
    return dem


def test_ngan_sach_dung_so_buoc_va_so_lan_danh_gia(monkeypatch):
    dem = _dem_step(monkeypatch)
    X, y = _du_train_gia()
    lan = []
    kq = ex._train_dl_ngan_sach(
        _ModelGia(), X, y, lambda m: lan.append(1) or 0.5,
        {"ngan_sach_buoc": 23, "danh_gia_moi": 5, "batch": 4}, seed=0,
    )
    assert len(dem) == 23 and kq["tong_buoc"] == 23
    assert len(lan) == 4 == kq["so_lan_danh_gia"]  # 23 // 5


def test_ngan_sach_tra_trong_so_lan_danh_gia_tot_nhat():
    X, y = _du_train_gia()
    day_f1 = iter([0.1, 0.7, 0.3, 0.7, 0.2])  # tốt nhất ở lần 2 (hoà lần 4 → giữ lần sớm)
    anh_chup = []

    def danh_gia(model):
        anh_chup.append({k: v.clone() for k, v in model.state_dict().items()})
        return next(day_f1)

    kq = ex._train_dl_ngan_sach(
        _ModelGia(), X, y, danh_gia, {"ngan_sach_buoc": 10, "danh_gia_moi": 2, "batch": 4}, 0
    )
    assert kq["buoc_tot_nhat"] == 4
    for k, v in kq["model"].state_dict().items():
        assert torch.equal(v, anh_chup[1][k])
    assert not torch.equal(kq["model"].state_dict()["lin.weight"], anh_chup[-1]["lin.weight"])


def test_dung_som_khong_truoc_buoc_toi_thieu():
    X, y = _du_train_gia()
    cfg = {"ngan_sach_buoc": 100, "danh_gia_moi": 2, "batch": 4,
           "dung_som_sau_lan_danh_gia": 1, "buoc_toi_thieu": 30}
    kq = ex._train_dl_ngan_sach(_ModelGia(), X, y, lambda m: 0.5, cfg, 0)
    # lần đánh giá 2 (bước 4) đã đủ điều kiện kiên nhẫn nhưng chỉ dừng khi ≥ 30 bước
    assert kq["tong_buoc"] == 30
    kq2 = ex._train_dl_ngan_sach(_ModelGia(), X, y, lambda m: 0.5, {**cfg, "buoc_toi_thieu": 0}, 0)
    assert kq2["tong_buoc"] == 4  # lần 1 tốt nhất, lần 2 không cải thiện → dừng


# ------------------------------------------------- 5. trọng số lớp ----


def test_trong_so_can_bang_tinh_tay():
    # [0, 0, 0, 1]: N = 4, K = 2 → w0 = 4 / (2 × 3) = 0.6667, w1 = 4 / (2 × 1) = 2
    w = ex.trong_so_can_bang(np.array([0, 0, 0, 1]), 2)
    assert w == pytest.approx([2.0 / 3.0, 2.0])
    # lớp vắng → 0; K = số lớp có mặt
    assert ex.trong_so_can_bang(np.array([0, 0, 0, 1]), 3) == pytest.approx([2.0 / 3.0, 2.0, 0.0])


# --------------------------------------- 6. lỗi khong_tap + F1 cửa sổ ----


def test_ty_le_loi_khong_tap_va_f1_cua_so_tinh_tay():
    cac_lop = ("khong_tap", "pushup", "squat")
    y_true = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 0, 2, 2])
    loi = ex.ty_le_loi_khong_tap(y_true, y_pred, cac_lop)
    assert loi["ty_le_khong_tap_bi_doan_la_tap"] == pytest.approx(2 / 4)
    assert loi["ty_le_tap_bi_doan_la_khong_tap"] == pytest.approx(1 / 4)
    # F1: lớp 0 P=2/3 R=1/2 → 4/7; lớp 1 P=1/2 R=1/2 → 1/2; lớp 2 P=2/3 R=1 → 4/5
    assert ex.f1_cua_so(y_true, y_pred) == pytest.approx((4 / 7 + 0.5 + 0.8) / 3)
    khong = ex.ty_le_loi_khong_tap(np.array([0, 1]), np.array([0, 1]), ("pushup", "squat"))
    assert khong == {"ty_le_khong_tap_bi_doan_la_tap": None, "ty_le_tap_bi_doan_la_khong_tap": None}


# ------------------------------------------------- 7. theo nguồn ----


def test_metric_theo_nguon_tinh_tay():
    q = ex.metric_theo_nguon(
        np.array([0, 1, 0, 1]), np.array([0, 1, 1, 1]), np.array(["a", "a", "b", "b"])
    )
    assert q["a"]["accuracy"] == 1.0 and q["a"]["f1_macro"] == 1.0
    assert q["b"]["accuracy"] == 0.5
    assert q["b"]["f1_macro"] == pytest.approx((0.0 + 2 / 3) / 2)
    assert q["b"]["so_clip"] == 2


def test_metric_clip_co_precision():
    m = ex._metric_clip(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ("a", "b"))
    assert m["precision_theo_lop"] == pytest.approx({"a": 1.0, "b": 2 / 3})


# ------------------------------------------------- 8. profiling ----


def test_profile_models_khoa_json(tmp_path):
    kq = pm.chay(["tcn"], so_buoc=2, khoi_dong=1, batch=4, so_luong=1,
                 dung_cuda=False, co_profiler=False)
    assert kq["F"] == 43 and kq["W"] == 50 and kq["gpu"] is None
    v = kq["models"]["tcn"]
    assert set(v) == {"so_tham_so", "cpu_det_bat", "cpu_det_tat"}
    assert v["so_tham_so"] > 0
    assert v["cpu_det_bat"]["so_buoc_do"] == 2
    assert v["cpu_det_bat"]["ms_moi_buoc_trung_vi"] > 0
    top = pm.profile_stgcn(batch=2, W=10, so_buoc=1, top=3)
    assert len(top) == 3 and set(top[0]) == {"op", "self_cpu_ms_moi_buoc", "ty_le", "so_lan_goi_moi_buoc"}
    pm.viet_md({**kq, "stgcn_top_op_cpu_det_bat": top}, tmp_path / "p.md")
    assert "| tcn |" in (tmp_path / "p.md").read_text(encoding="utf-8")


# ------------------------------------------------- 9. chạy khói ----


def test_run_experiment_khoi_ngan_sach_buoc(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    kq = ex.run_experiment(_cfg_khoi(m1, m2), in_tien_do=False)
    assert kq["thi_nghiem"] == "S1b_test" and kq["che_do_train_dl"] == "ngan_sach_buoc"
    assert kq["thiet_bi"] == "cpu" and kq["cac_lop"] == ["khong_tap", "pushup", "squat"]
    for khoa in ("bo_qua_chi_tiet", "sha256_clip_id", "ty_le_cua_so_dung_yen",
                 "bo_cua_so_dung_yen", "so_clip_theo_nguon_lop", "op_khong_deterministic"):
        assert khoa in kq
    g = kq["ket_qua"]["gru"]
    assert g["buoc"] == {"min": 20, "mean": 20.0, "max": 20}
    assert 5 <= g["buoc_tot_nhat"]["min"] <= g["buoc_tot_nhat"]["max"] <= 20
    assert g["so_tham_so"] > 0
    for ten in ("gru", "rf"):
        q = kq["ket_qua"][ten]
        assert q["n_chay"] == 2 and len(q["gia_tri_tung_lan"]) == 2
        assert {"seed", "fold", "accuracy", "f1_macro", "f1_cua_so"} <= set(q["gia_tri_tung_lan"][0])
        assert q["f1_macro_cua_so"]["n"] == 2
        assert q["ty_le_khong_tap_bi_doan_la_tap"]["n"] >= 1
        assert set(q["theo_nguon"]) <= {"ucf_gia", NGUON_QEVD}
        assert "precision_theo_lop_mean" in q
        # mọi clip test được đánh giá đúng một lần (1 seed)
        assert np.asarray(q["ma_tran_nham_lan_tong"]).sum() == 16


def test_run_experiment_khoi_lam_sach_chi_bo_train(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "bo_cua_so_dung_yen": {"nguong": 0.02, "nguon": [NGUON_QEVD]}}
    kq = ex.run_experiment(cfg, in_tien_do=False)
    assert kq["bo_cua_so_dung_yen"]["bat"] is True
    # 2 clip pushup QEVD đứng yên × 3 cửa sổ
    assert kq["bo_cua_so_dung_yen"]["so_cua_so_bi_bo_khoi_train"] == {f"{NGUON_QEVD}|pushup": 6}
    # test KHÔNG bị lọc: vẫn đủ 16 clip được đánh giá
    for q in kq["ket_qua"].values():
        assert np.asarray(q["ma_tran_nham_lan_tong"]).sum() == 16


def test_run_script_chi_model_so_seed_metadata(tmp_path, monkeypatch):
    m1, m2 = _bo_du_lieu(tmp_path, monkeypatch)
    cfg = {**_cfg_khoi(m1, m2), "seeds": [0, 1],
           "out_json": str(tmp_path / "out" / "S1b.json"), "out_md": str(tmp_path / "out" / "S1b.md")}
    file_yaml = tmp_path / "s1b.yaml"
    file_yaml.write_text(json.dumps(cfg), encoding="utf-8")  # JSON là YAML hợp lệ
    assert run_script.main(["--config", str(file_yaml), "--chi-model", "rf", "--so-seed", "1"]) == 0
    out = tmp_path / "out" / "S1b.chi_rf.seed1.json"
    kq = json.loads(out.read_text(encoding="utf-8"))
    assert list(kq["ket_qua"]) == ["rf"] and kq["so_seed"] == 1
    md = kq["metadata"]
    assert md["chi_model"] == ["rf"] and md["so_seed"] == 1
    assert "git_commit" in md and "thoi_gian_tung_model_giay" in md
    assert "S1b_test" in (tmp_path / "out" / "S1b.chi_rf.seed1.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        run_script.main(["--config", str(file_yaml), "--chi-model", "khong_co"])
