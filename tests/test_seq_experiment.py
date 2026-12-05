"""Test thí nghiệm S1 (A04) — dữ liệu giả nhỏ, chạy < 30 giây.

- Nạp windows từ cache giả (FITCOACH_DATA = tmp_path): cửa sổ kế thừa
  label + group của clip; clip thiếu cache / quá ngắn bị bỏ qua có đếm.
- Kiểm không rò group: helper raise AssertionError khi hai tập chia sẻ group.
- Metric: dự đoán hoàn hảo → accuracy = macro-F1 = 1.0; ma trận nhầm lẫn đủ
  hình; tổng của ma trận = số clip.
- CI95: giá trị đã biết (list hằng → std = 0 → CI95 = 0; list lệch → khớp công thức).
- run_experiment đầu-cuối với config nhỏ (epochs=1, 2 fold, 1 seed, 2 model).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

import run_experiment as run_script  # noqa: E402
from fitcoach.seq.experiment import (  # noqa: E402
    _du_bao_clip,
    _kiem_tra_khong_ro_nhom,
    _metric_clip,
    nap_windows,
    run_experiment,
    viet_md,
)


def _tao_cache_gia(tmp_path: Path, so_clip: int = 12, T: int = 45) -> None:
    """Cache keypoint giả: 12 clip (2 lớp × 6 group), T=45 khung.

    fps TRỘN như UCF101 thật: clip chẵn 25.0, clip lẻ 30.0 — nap_windows phải
    resample về fps_muc_tieu=25 để W cửa sổ đồng nhất (lỗi thật bắt được khi
    chạy S1: W=50 vs W=60 không nối được).
    Tên file cache khớp ``ten_an_toan_cache(clip_id)`` với clip_id không có ký
    tự lạ ("clip_00"...). Test dùng win_s=1.0 → W=25 < T sau resample (≥ 37).
    """
    thu_muc = tmp_path / "cache" / "kps_test"
    thu_muc.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(so_clip):
        lop = "squat" if i % 2 == 0 else "pushup"
        fps = 25.0 if i % 2 == 0 else 30.0
        ban = np.full((T, 17, 3), 0.0, dtype=np.float32)
        ban[:, :, 0] = rng.normal(0.5 + (0.1 if lop == "squat" else -0.1), 0.02, (T, 17))
        ban[:, :, 1] = rng.normal(0.5, 0.02, (T, 17))
        ban[:, :, 2] = 0.9
        ban[0, :, 2] = 0.1  # khung 0 thiếu tin cậy → góc NaN → experiment phải thay 0
        np.savez_compressed(
            thu_muc / f"clip_{i:02d}.npz",
            kps17=ban,
            raw33=np.zeros((T, 33, 4), dtype=np.float32),
            timestamps_ms=np.arange(T, dtype=np.float32) * 1000.0 / fps,
            detected=np.ones(T, dtype=bool),
            fps=np.asarray(fps, dtype=np.float32),
            model_name=np.asarray("fake"),
            mediapipe_version=np.asarray("0"),
        )


def _du_lieu_gia(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Cài FITCOACH_DATA = tmp_path (fixture — tự hoàn trả), tạo manifest + cache giả."""
    monkeypatch.setenv("FITCOACH_DATA", str(tmp_path))
    _tao_cache_gia(tmp_path)
    hang = []
    for i in range(12):
        fps = 25.0 if i % 2 == 0 else 30.0
        hang.append(
            f"clip_{i:02d},test,{'squat' if i % 2 == 0 else 'pushup'},,g{i:02d},"
            f"raw/v{i}.avi,{fps},45,320,240,False,"
        )
    manifest = tmp_path / "manifests" / "test.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "clip_id,source,label,variant,group,path,fps,n_frames,width,height,has_keypoints,official_split\n"
        + "\n".join(hang)
        + "\n",
        encoding="utf-8",
    )
    return {
        "manifest": str(manifest),
        "cache_out_name": "kps_test",
        "kind": "coords",
        "win_s": 1.0,
        "hop_s": 0.5,
        "n_splits": 2,
        "seeds": [0],
        "val_frac": 0.2,
        "models": ["majority", "gru"],
        "epochs": 1,
        "batch": 16,
        "lr": 0.001,
        "patience": 1,
        "so_luong_cpu": 1,
    }


# ------------------------------------------------------------- nap_windows ----


def test_nap_windows_ke_thua_label_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cửa sổ kế thừa label + group của clip; fps trộn 25/30 → resample về 25, W đồng nhất."""
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    du_lieu, records_du = nap_windows(
        cfg["manifest"], cfg["cache_out_name"], cfg["kind"], cfg["win_s"], cfg["hop_s"],
        fps_muc_tieu=25.0, in_tien_do=False,
    )
    # 12 clip đủ (T=45 @25fps; T=45 @30fps resample → ceil(45×25/30)=37 ≥ W=25) → 0 bỏ
    # mỗi clip: 1 + (T_resample-25)//12 ≥ 2 cửa sổ; W đồng nhất 25 (không nối được nếu không resample)
    assert du_lieu.so_clip_bo_qua == 0
    assert len(records_du) == 12
    assert du_lieu.X.shape[1] == 25  # W đồng nhất sau resample
    assert du_lieu.X_gcn.shape[1] == 25
    assert du_lieu.X.shape[0] == 12 * 2
    assert du_lieu.y.shape == (12 * 2,)
    # nhãn: clip chẵn (i%2==0) là squat → chỉ số 1 (sorted: pushup=0, squat=1)
    assert du_lieu.cac_lop == ("pushup", "squat")
    assert du_lieu.y[0] == 1 and du_lieu.y[-1] == 0  # clip 0 squat, clip 11 pushup
    # group theo clip: cửa sổ của cùng clip cùng group
    assert du_lieu.groups[0] == du_lieu.groups[1] == "g00"
    assert du_lieu.clip_of_window[0] == du_lieu.clip_of_window[1] == 0


def test_nap_windows_bo_clip_thieu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Clip không có cache → bị bỏ qua và ĐẾM (clip đủ T vẫn giữ)."""
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    (tmp_path / "cache" / "kps_test" / "clip_00.npz").unlink()
    du_lieu, records_du = nap_windows(
        cfg["manifest"], cfg["cache_out_name"], cfg["kind"], cfg["win_s"], cfg["hop_s"],
        in_tien_do=False,
    )
    assert du_lieu.so_clip_bo_qua == 1  # chỉ clip_00 thiếu cache
    assert len(records_du) == 11


def test_nap_windows_manifest_tuong_doi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Manifest đường dẫn TƯƠNG ĐỐI resolve qua FITCOACH_DATA (cùng gốc với cache).

    Checker lần 2: hard-code E:/ trong config làm manifest và cache có thể ra
    hai nguồn khác nhau — quy ước mới: path tương đối → data_root()/path.
    """
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    duong_tuyet = Path(cfg["manifest"])
    du_lieu, records_du = nap_windows(
        "manifests/test.csv", cfg["cache_out_name"], cfg["kind"], cfg["win_s"],
        cfg["hop_s"], in_tien_do=False,
    )
    assert len(records_du) == 12  # resolve đúng file manifest trong FITCOACH_DATA
    assert duong_tuyet.is_file()  # cùng file với đường dẫn tuyệt đối đã dùng ở test khác


# --------------------------------------------------- kiểm không rò group ----


def test_kiem_tra_khong_ro_nhom():
    """Hai tập chia sẻ group → AssertionError; tách rời → OK."""
    _kiem_tra_khong_ro_nhom({"g1", "g2"}, {"g3", "g4"}, "a", "b")  # không raise
    with pytest.raises(AssertionError):
        _kiem_tra_khong_ro_nhom({"g1", "g2"}, {"g2", "g3"}, "a", "b")


# ---------------------------------------------------------------- metric ----


def test_metric_clip_hoan_hao_va_ma_tran():
    """Dự đoán hoàn hảo: acc = F1 = 1.0, recall từng lớp 1.0; ma trận hình đúng."""
    cac_lop = ("pushup", "squat")
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    m = _metric_clip(y_true, y_pred, cac_lop)
    assert m["accuracy"] == 1.0 and m["f1_macro"] == 1.0
    assert m["recall_theo_lop"] == {"pushup": 1.0, "squat": 1.0}
    ma = np.asarray(m["ma_tran_nham_lan"])
    assert ma.shape == (2, 2)
    assert ma.sum() == 4
    # dự đoán sai hết lớp 1 → recall lớp 1 = 0
    m2 = _metric_clip(y_true, np.array([0, 0, 0, 0]), cac_lop)
    assert m2["accuracy"] == pytest.approx(0.5)
    assert m2["recall_theo_lop"]["squat"] == 0.0


def test_du_bao_clip_trung_binh_xac_suat():
    """Dự đoán clip = trung bình xác suất cửa sổ của clip đó."""
    proba = np.array([[0.9, 0.1], [0.7, 0.3], [0.2, 0.8]])
    clip_of_window = np.array([0, 0, 1])
    proba_clip = _du_bao_clip(proba, clip_of_window, so_clip=3)
    assert proba_clip[0] == pytest.approx([0.8, 0.2])  # trung bình 2 cửa sổ clip 0
    assert proba_clip[1] == pytest.approx([0.2, 0.8])


# ----------------------------------------------------------------- CI95 ----


def test_tong_hop_n_ky_vong_viet_tay():
    """_tong_hop_n với đầu vào kiểm soát — kỳ vọng tính tay + hằng số t tra bảng.

    Khác lần giao 1: không assert kết quả do chính production tính lại bằng
    scipy (self-test) — kỳ vọng viết tay độc lập.
    [0, 1, 0, 1]: mean = 0.5; std(ddof=1) = sqrt(4×0.25/3) = 0.5773502692;
    t(0.975, df=3) = 3.1824465286 (tra bảng Student) → CI95 = 3.1824465286 ×
    0.5773502692 / sqrt(4) = 0.9186929.
    """
    from fitcoach.seq.experiment import _tong_hop_n

    q = _tong_hop_n([0.0, 1.0, 0.0, 1.0])
    assert q["n"] == 4
    assert q["mean"] == pytest.approx(0.5, abs=1e-9)
    # production làm tròn 6 số → dung sai 1e-6
    assert q["std"] == pytest.approx(0.5773502692, abs=1e-6)
    assert q["ci95"] == pytest.approx(0.9186929, abs=1e-6)
    # n = 1 → std/CI95 = 0; rỗng → None
    q1 = _tong_hop_n([0.42])
    assert q1["mean"] == pytest.approx(0.42) and q1["std"] == 0.0 and q1["ci95"] == 0.0
    assert _tong_hop_n([])["mean"] is None


def test_ci95_do_run_experiment_ky_vong_doc_lap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CI95/mean/std trả về từ run_experiment phải khớp kỳ vọng tính ĐỘC LẬP.

    Majority luôn dự đoán lớp nhiều nhất trong tập train → accuracy của mỗi
    fold = tỉ lệ cửa sổ test mang lớp đó; kỳ vọng tính lại từ manifest bằng
    numpy thuần (không dùng code tổng hợp của experiment), CI95 dùng hằng số
    t(0.975, df=1) = 12.706204736432095 tra bảng.
    """
    from fitcoach.data.split import group_kfold as _gkf

    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    cfg["models"] = ["majority"]
    cfg["n_splits"] = 2
    cfg["seeds"] = [0]
    ket_qua = run_experiment(cfg, in_tien_do=False)

    du_lieu, records_du = nap_windows(
        cfg["manifest"], cfg["cache_out_name"], cfg["kind"], cfg["win_s"], cfg["hop_s"],
        in_tien_do=False,
    )
    cac_fold = _gkf(records_du, n_splits=2, seed=0)
    accs = []
    for idx_train, idx_test in cac_fold:
        y_tr = [records_du[i].label for i in idx_train]
        lop_nhieu = max(set(y_tr), key=y_tr.count)  # majority dự đoán lớp này
        y_te = [records_du[i].label for i in idx_test]
        accs.append(float(np.mean([y == lop_nhieu for y in y_te])))
    t_df1 = 12.706204736432095  # t(0.975, df=1) — bảng Student
    std = float(np.std(accs, ddof=1))
    mong_mean = float(np.mean(accs))
    mong_ci = t_df1 * std / np.sqrt(2)

    q = ket_qua["ket_qua"]["majority"]["accuracy"]
    assert q["n"] == 2
    assert q["mean"] == pytest.approx(round(mong_mean, 6), abs=1e-9)
    assert q["std"] == pytest.approx(round(std, 6), abs=1e-9)
    assert q["ci95"] == pytest.approx(round(mong_ci, 6), abs=1e-6)


# -------------------------------------------------------- run_experiment ----


def test_run_experiment_dau_cuoi_du_lieu_gia(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Đầu–cuối với config nhỏ: json có đủ model, metric trong [0,1], thời gian đo.

    kind = coords+angles để có cột góc → khung conf 0.1 cho NaN → kiểm tra
    experiment thay NaN bằng 0 (không làm DL chết — lỗi thật chạy S1 lần 1).
    """
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    cfg["kind"] = "coords+angles"  # F=43, có cột góc NaN
    ket_qua = run_experiment(cfg, in_tien_do=False)
    assert set(ket_qua["ket_qua"].keys()) == {"majority", "gru"}
    for ten, q in ket_qua["ket_qua"].items():
        assert q["n_chay"] == 2  # 1 seed × 2 fold
        assert 0.0 <= q["accuracy"]["mean"] <= 1.0
        assert 0.0 <= q["f1_macro"]["mean"] <= 1.0
        assert q["accuracy"]["std"] >= 0.0
        assert q["thoi_gian_giay"] >= 0.0
        ma = np.asarray(q["ma_tran_nham_lan_tong"])
        assert ma.shape == (2, 2)
    assert ket_qua["so_window"] == 24  # 12 clip × 2 cửa sổ
    assert ket_qua["so_clip_bo_qua"] == 0
    assert ket_qua["so_luong_cpu"] == 1
    # khung 0 conf 0.1 → góc NaN → experiment phải thay bằng 0 (không làm DL chết)
    assert ket_qua["so_nan_thay_the"] > 0
    # model DL ghi số epoch/bước tối ưu đã chạy (leader lần 2)
    q_gru = ket_qua["ket_qua"]["gru"]
    assert q_gru["epochs"]["min"] >= 1 and q_gru["epochs"]["max"] <= 25
    assert q_gru["buoc"]["min"] >= q_gru["epochs"]["min"]  # mỗi epoch ≥ 1 bước
    assert q_gru["buoc"]["min"] <= q_gru["buoc"]["mean"] <= q_gru["buoc"]["max"]
    # kết quả ghi file được (viet_md)
    file_md = tmp_path / "out" / "s1_test.md"
    viet_md(ket_qua, file_md)
    noi_dung = file_md.read_text(encoding="utf-8")
    assert "| majority |" in noi_dung and "| gru |" in noi_dung


def test_run_script_ghi_json_md(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """run_experiment.py đầu-cuối: đọc yaml tmp, ghi json + md đúng đường dẫn."""
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    file_yaml = tmp_path / "configs" / "seq" / "s1_nho.yaml"
    file_yaml.parent.mkdir(parents=True, exist_ok=True)
    file_yaml.write_text(
        "\n".join(f"{k}: {json.dumps(v)}" for k, v in cfg.items()) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "out" / "S1_test.json"
    out_md = tmp_path / "out" / "S1_test.md"
    file_yaml.write_text(
        file_yaml.read_text(encoding="utf-8")
        + f"out_json: {out_json}\nout_md: {out_md}\n",
        encoding="utf-8",
    )
    ma = run_script.main(["--config", str(file_yaml)])
    assert ma == 0
    ket_qua = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(ket_qua["ket_qua"].keys()) == {"majority", "gru"}
    assert "S1" in out_md.read_text(encoding="utf-8")


# ------------------------------------------------------ leader (A04 sau lần 3) ----


def test_proba_toan_cuc_lop_vang_khong_doc_nham():
    """Fold train chỉ có lớp 1, 2 (vắng lớp 0): cột proba phải về đúng mã lớp toàn cục."""
    from fitcoach.seq import baselines as bl
    from fitcoach.seq.experiment import _proba_toan_cuc

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5, 4)).astype(np.float32)
    y = np.array([1] * 8 + [2] * 4)  # majority = lớp 1
    m = bl.MajorityBaseline().fit(X, y)
    assert list(m.classes_) == [1, 2]
    p = _proba_toan_cuc(m.predict_proba(X[:3]), m.classes_, 3)
    assert p.shape == (3, 3)
    assert np.allclose(p[:, 0], 0.0)  # lớp vắng không bao giờ được chọn
    assert (p.argmax(axis=1) == 1).all()  # argmax theo vị trí cột cũ sẽ ra 0 (sai)


def test_nap_windows_khong_con_nan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Khung conf thấp sinh góc NaN → X, X_gcn trả về phải hữu hạn, đúng các ô đó = 0."""
    cfg = _du_lieu_gia(tmp_path, monkeypatch)
    du_lieu, _ = nap_windows(
        cfg["manifest"], cfg["cache_out_name"], "coords+angles", cfg["win_s"], cfg["hop_s"],
        fps_muc_tieu=25.0, in_tien_do=False,
    )
    assert du_lieu.so_nan_thay_the > 0
    assert np.isfinite(du_lieu.X).all()
    assert np.isfinite(du_lieu.X_gcn).all()
    # cửa sổ đầu của clip 0 chứa khung 0 (conf 0.1): 8 góc khớp (cột −9..−2) = 0 tại khung đó.
    # angle_trunk (cột cuối) KHÔNG bị NaN ở khung conf thấp — trunk_inclination chưa xét conf (ghi cho H01).
    assert np.all(du_lieu.X[0, 0, -9:-1] == 0.0)

