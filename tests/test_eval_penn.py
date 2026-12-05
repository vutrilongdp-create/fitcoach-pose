"""Kiểm thử đánh giá Penn và báo cáo E1 bằng dữ liệu giả nhỏ."""

import hashlib

import cv2
import numpy as np
import pytest
import torch

from fitcoach.pose import app
from scripts.pose import eval_penn


class PoseGia(torch.nn.Module):
    input_size = (120, 160)

    def __init__(self, khop):
        super().__init__()
        self.khop = khop

    def forward(self, anh):
        assert anh.shape == (1, 3, *self.input_size)
        assert not self.training
        assert torch.is_inference_mode_enabled()
        return self.khop[None]

    def decode(self, dau_ra):
        return dau_ra


class DetectorGia:
    def __init__(self, cac_hop):
        self.cac_hop = iter(cac_hop)

    def detect(self, _anh):
        return next(self.cac_hop)


@pytest.fixture
def chuoi_penn_gia(tmp_path, monkeypatch):
    hop = np.array([30, 30, 190, 150])
    khop = np.zeros((17, 3))
    # Trái/phải xa nhau hơn ngưỡng PCK. Hai bên gập tay/chân khác nhau để
    # MAE sai bên vẫn cao dù MAE sau ghép đúng về 0.
    khop[5:17] = [
        (55, 55, 1), (155, 50, 1), (45, 75, 1), (155, 75, 1),
        (65, 90, 1), (155, 95, 1), (60, 90, 1), (150, 85, 1),
        (60, 115, 1), (165, 105, 1), (75, 135, 1), (165, 130, 1),
    ]
    khop[0] = [105, 35, 1]
    frame = tmp_path / "khung ảnh.jpg"
    cv2.imencode(".jpg", np.zeros((180, 220, 3), dtype=np.uint8))[1].tofile(frame)
    # cat_nguoi với input 160×120 và padding 1,25 cho tỉ lệ gốc/cắt 1,25.
    khop_cat = khop.copy()
    khop_cat[:, :2] = (khop_cat[:, :2] - [10, 15]) / 1.25

    def doc_gt(row):
        so_khung = row.get("so_khung", 1)
        return {
            "gt17": np.repeat(khop[None], so_khung, axis=0),
            "bbox": np.repeat(hop[None], so_khung, axis=0),
            "frames": [frame] * so_khung,
        }

    monkeypatch.setattr(eval_penn.e0, "gt_coco17_cho_chuoi", doc_gt)
    return hop, khop_cat


@pytest.mark.parametrize("doi_cheo", [False, True])
def test_eval_penn_gt_ghep_trai_phai_va_do_toc_do(chuoi_penn_gia, doi_cheo):
    _, khop = chuoi_penn_gia
    if doi_cheo:
        # Đổi độc lập theo thứ tự 12 khớp thân trên COCO-17.
        khop[5:17] = khop[[6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    rows = [{"seq_id": "g1", "label": "squat", "fps": 30., "so_khung": 12}]
    kq = eval_penn.danh_gia(rows, PoseGia(khop), torch.device("cpu"))

    tong = kq["tong"]
    assert tong["pck_mean"] == pytest.approx(0 if doi_cheo else 1)
    assert tong["pck_lr_bat_bien"] == pytest.approx(1)
    assert tong["mae_goc_mean"] == pytest.approx(0, abs=1e-5)
    assert len(tong["mae_goc_per_angle"]) == 8
    if doi_cheo:
        assert tong["mae_goc_thang_mean"] > 5
    assert tong["so_khung"] == 12
    assert tong["so_anh_cat_do_toc_do"] == 2
    assert tong["ms_model_moi_anh_cat"] > 0
    theo_lop = kq["theo_lop"]["squat"]
    for ten in ("pck_mean", "pck_lr_bat_bien", "mae_goc_mean", "ms_model_moi_anh_cat"):
        assert theo_lop[ten] == tong[ten]


def test_eval_penn_tach_mae_conf_thap_khoi_mae_hinh_hoc(chuoi_penn_gia):
    _, khop = chuoi_penn_gia
    khop[:, 2] = 0.05  # Dự đoán đúng vị trí nhưng đỉnh softmax dưới ngưỡng E0.
    rows = [{"seq_id": "g1", "label": "squat", "fps": 30.}]
    tong = eval_penn.danh_gia(rows, PoseGia(khop), torch.device("cpu"))["tong"]
    assert tong["pck_lr_bat_bien"] == pytest.approx(1)
    assert np.isnan(tong["mae_goc_mean"])
    assert tong["so_goc_mae_co_gia_tri"] == 0
    assert tong["mae_goc_hinh_hoc_mean"] == pytest.approx(0, abs=1e-5)


def test_eval_penn_detector_reset_va_tinh_phat_khung_mat_hop(chuoi_penn_gia):
    hop, khop = chuoi_penn_gia
    # Bỏ sót cuối clip 1 được tracker giữ hộp. Sang clip 2 phải reset, nên
    # không còn hộp để giữ và khung đầu bị ép trượt cả hai PCK.
    detector = DetectorGia([[np.append(hop, 1)], [], []])
    rows = [
        {"seq_id": "g1", "label": "pushup", "fps": 30., "so_khung": 2},
        {"seq_id": "g2", "label": "squat", "fps": 30.},
    ]
    kq = eval_penn.danh_gia(rows, PoseGia(khop), torch.device("cpu"), detector=detector)
    tong = kq["tong"]
    assert tong["so_khung"] == 3
    assert tong["pck_n"] == 36
    assert tong["pck_mean"] == pytest.approx(2 / 3)
    assert tong["pck_lr_bat_bien"] == pytest.approx(2 / 3)
    assert tong["mae_goc_mean"] == pytest.approx(0, abs=1e-5)
    assert tong["ti_le_khung_chua_phat_hien"] == pytest.approx(1 / 3)
    assert tong["so_anh_cat_do_toc_do"] == 0
    assert tong["ms_model_moi_anh_cat"] is None
    assert kq["theo_lop"]["pushup"]["pck_mean"] == pytest.approx(1)
    assert kq["theo_lop"]["squat"]["pck_mean"] == pytest.approx(0)


def test_eval_penn_cli_chi_doc_test_va_ghi_sha256(chuoi_penn_gia, tmp_path, monkeypatch):
    import json

    _, khop = chuoi_penn_gia

    def tao_model(ten, **cfg):
        assert ten == "H2"
        assert cfg["pretrained"] is False
        return PoseGia(khop)

    monkeypatch.setattr(app, "PoseModel", tao_model)
    ckpt = tmp_path / "best.pth"
    torch.save({"model": {}, "cfg": {"model": {"name": "H2", "pretrained": True}}}, ckpt)
    manifest = tmp_path / "penn_action.csv"
    manifest.write_text(
        "clip_id,label,fps,official_split\npenn:0001,squat,30,train\n"
        "penn:0002,jumpingjack,30,test\npenn:0003,squat,30,test\npenn:0004,plank,30,test\n",
        encoding="utf-8",
    )
    out = tmp_path / "e1.json"
    eval_penn.main(["--manifest", str(manifest), "--ckpt", str(ckpt), "--device", "cpu",
                    "--max-seq", "3", "--out", str(out)])

    kq = json.loads(out.read_text(encoding="utf-8"))
    assert kq["so_chuoi"] == 2
    assert kq["so_chuoi_theo_lop"] == {"jumpingjack": 1, "squat": 1}
    assert kq["max_seq"] == 3
    assert kq["hop"] == "gt"
    assert kq["thiet_bi"] == "cpu"
    assert kq["ckpt_sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()


def test_bao_cao_e1_ghi_json_png_va_bang_theo_lop(tmp_path, capsys):
    import json

    from scripts.pose import bao_cao_e1

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    reports_dir = tmp_path / "reports"
    results_dir = reports_dir / "results"
    results_dir.mkdir(parents=True)
    history = [
        {
            "epoch": 0, "buoc": 4, "loss_train": 0.9, "pck_val": 0.25, "lr": 0.001,
            "thoi_gian_s": 1.2, "vram_max_mb": 1000.0,
        },
        {
            "epoch": 1, "buoc": 8, "loss_train": 0.6, "pck_val": 0.75, "lr": 0.0009,
            "thoi_gian_s": 1.1, "vram_max_mb": 1000.0,
        },
    ]
    train = {
        "pck_tot_nhat": 0.75, "epoch_tot_nhat": 1, "so_epoch": 2,
        "ly_do_dung": "gio_toi_da", "thoi_gian_s": 2.3, "vram_max_mb": 1000.0,
    }
    metrics_e0 = {"pck_lr_bat_bien": 0.7, "pck_mean": 0.6, "mae_goc_mean": 9.0}
    metrics_e1 = {
        "pck_lr_bat_bien": 0.8, "pck_mean": 0.65, "mae_goc_mean": 7.0,
        "mae_goc_thang_mean": 8.0, "mae_goc_hinh_hoc_mean": 11.0,
    }
    e0 = {
        "tong": metrics_e0, "theo_lop": {"squat": metrics_e0},
        "so_chuoi": 10, "so_chuoi_theo_lop": {"squat": 10},
    }
    e1 = {
        "tong": metrics_e1, "theo_lop": {"squat": metrics_e1}, "max_seq": 1,
        "so_chuoi": 1, "so_chuoi_theo_lop": {"squat": 1}, "ckpt_sha256": "sha-gia",
    }
    for path, noi_dung in (
        (run_dir / "history.json", history),
        (run_dir / "result.json", train),
        (results_dir / "E0_mediapipe_penn.json", e0),
        (results_dir / "E1_h2_local_penn_gt.json", e1),
    ):
        path.write_text(json.dumps(noi_dung), encoding="utf-8")

    bao_cao_e1.main(["--run-dir", str(run_dir), "--reports-dir", str(reports_dir)])

    bao_cao = json.loads((results_dir / "E1_h2_local.json").read_text(encoding="utf-8"))
    assert bao_cao["ghi_chu"] == "1 seed, chạy thử trên GTX 1650 — chưa phải số cuối"
    assert bao_cao["train"] == train
    assert bao_cao["history"] == history
    assert bao_cao["e0"] == e0
    assert bao_cao["penn"] == {"gt": e1}
    hinh = reports_dir / "hinh" / "E1_curve.png"
    assert hinh.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert hinh.stat().st_size < 300_000
    bang = capsys.readouterr().out
    assert "| E0 MediaPipe | squat | 10 | 0.7000 | 0.6000 | — | 9.00 | — |" in bang
    assert "| E1 gt | squat | 1 | 0.8000 | 0.6500 | 7.00 | 8.00 | 11.00 |" in bang
    assert "--max-seq" in bang
