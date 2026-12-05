"""Kiểm tra P13 bằng chuỗi, ảnh và logits giả lập."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from fitcoach.pose import penn_train
from fitcoach.pose.codecs import SimCCCodec
from fitcoach.pose.dataset import PoseDataset
from fitcoach.pose.models import build_pose_model
from fitcoach.pose.transforms import TopDownAugment, bbox_to_center_scale
from fitcoach.pose.train import loss_theo_head, loss_theo_head_tung_mau


def _manifest_gia():
    return [
        {"seq_id": f"{lop}_{i}", "label": lop, "official_split": tap}
        for lop, n in [("squat", 13), ("pushup", 20), ("jumpingjack", 27), ("plank", 3)]
        for tap, cac_i in [("train", range(n)), ("test", range(n, n + 2))]
        for i in cac_i
    ]


def test_chia_penn_theo_chuoi_va_doc_lai(tmp_path):
    manifest = _manifest_gia()
    chia = penn_train.chia_val_penn(manifest)
    assert chia == penn_train.chia_val_penn(manifest[::-1])
    assert set(chia["val"]).isdisjoint(chia["train"])
    mong_doi = {"squat": 2, "pushup": 3, "jumpingjack": 4}
    assert len(chia["train"]) == 13 + 20 + 27 - sum(mong_doi.values())
    assert all(row["seq_id"] not in set(chia["val"] + chia["train"])
               for row in manifest if row["official_split"] == "test" or row["label"] == "plank")
    for lop, so in mong_doi.items():
        assert sum(seq_id.startswith(f"{lop}_") for seq_id in chia["val"]) == so

    duong = tmp_path / "P13_penn_val_split.json"
    assert penn_train.ghi_hoac_doc_chia(duong, manifest) == chia
    assert penn_train.ghi_hoac_doc_chia(duong, manifest[::-1]) == chia
    with pytest.raises(ValueError, match="tham số"):
        penn_train.ghi_hoac_doc_chia(duong, manifest, ti_le=0.3)
    with pytest.raises(ValueError, match="tham số"):
        penn_train.ghi_hoac_doc_chia(duong, manifest, seed=1)

    noi_dung = json.loads(duong.read_text(encoding="utf-8"))
    i = next(i for i, seq_id in enumerate(noi_dung["train"]) if seq_id.startswith("squat_"))
    noi_dung["val"][0], noi_dung["train"][i] = noi_dung["train"][i], noi_dung["val"][0]
    duong.write_text(json.dumps(noi_dung), encoding="utf-8")
    with pytest.raises(ValueError, match="thay đổi các chuỗi val"):
        penn_train.ghi_hoac_doc_chia(duong, manifest)

    noi_dung["val"][0] = "squat_13"  # Chuỗi test chính thức.
    duong.write_text(json.dumps(noi_dung), encoding="utf-8")
    with pytest.raises(ValueError, match="test"):
        penn_train.ghi_hoac_doc_chia(duong, manifest)


def test_items_penn_lay_moi_ba_khung_va_bo_mui(monkeypatch):
    from scripts.pose import eval_mediapipe_penn

    gt = np.zeros((10, 17, 3))
    gt[:, (0, 5, 6), 2] = 1
    bbox = np.tile([1.0, 2.0, 40.0, 60.0], (10, 1))
    bbox[3, 2] = 1.0
    bbox[6, 1] = np.nan
    frames = [Path(f"{i:06}.jpg") for i in range(10)]

    def doc_gt(seq):
        assert seq == {"seq_id": "0123"}
        return {"gt17": gt, "bbox": bbox, "frames": frames}

    monkeypatch.setattr(eval_mediapipe_penn, "gt_coco17_cho_chuoi", doc_gt)
    items = penn_train.items_penn(["0123"])
    assert [item["image_path"] for item in items] == [frames[0], frames[9]]
    for item in items:
        assert item["nguon"] == "penn" and item["group"] == "penn:0123"
        assert np.array_equal(item["keypoints"][:7, 2], [0, 0, 0, 0, 0, 1, 1])
    assert (gt[:, 0, 2] == 1).all()


def test_dataset_doi_slot_sau_augment(tmp_path):
    duong = tmp_path / "anh.png"
    cv2.imencode(".png", np.zeros((40, 32, 3), dtype=np.uint8))[1].tofile(duong)
    kp = np.zeros((17, 3))
    kp[5] = (4, 7, 1)

    def augment(anh, khop, _hop, _out_wh, _rng):
        # Đổi toạ độ và độ hiện để thấy đích phụ dùng mảng SAU tăng cường.
        khop[5] = (12, 9, 0)
        khop[6] = (22, 19, 1)
        return anh, khop, {"affine_inv": np.eye(2, 3), "flip": True}

    item = {"image_path": duong, "keypoints": kp, "bbox": [0, 0, 32, 40]}
    ds = PoseDataset([item, {**item, "nguon": "penn"}], SimCCCodec(input_size=(40, 32)),
                     input_size=(40, 32), augment=augment)
    coco, penn = ds[0], ds[1]
    assert coco["bat_bien_lr"] is False and penn["bat_bien_lr"] is True
    for khoa in ("x_target", "y_target", "weight"):
        assert torch.equal(coco[khoa], coco[f"{khoa}_lr"])
        assert coco[khoa].dtype == coco[f"{khoa}_lr"].dtype
        assert penn[khoa].dtype == penn[f"{khoa}_lr"].dtype
        assert torch.equal(penn[khoa][5], penn[f"{khoa}_lr"][6])
        assert torch.equal(penn[khoa][6], penn[f"{khoa}_lr"][5])
    assert penn["weight_lr"][5] == 1 and penn["weight_lr"][6] == 0


def test_loss_tung_mau_khop_loss_cu_va_weight_rong():
    rng = torch.Generator().manual_seed(301)
    out = {"reg": torch.rand(3, 2, 2, generator=rng),
           "aux_heatmap": torch.rand(3, 2, 3, 4, generator=rng)}
    targets = {"target": torch.zeros_like(out["reg"]),
               "aux_target": torch.ones_like(out["aux_heatmap"])}
    weight = torch.tensor([[1.0, 0.0], [0.3, 0.4], [0.0, 0.0]])
    loss = loss_theo_head_tung_mau(out, targets, weight)
    for i in range(3):
        assert torch.allclose(loss[i], loss_theo_head(
            {k: v[i:i + 1] for k, v in out.items()},
            {k: v[i:i + 1] for k, v in targets.items()}, weight[i:i + 1],
        ))
    assert loss[2] == 0


def test_loss_penn_lay_min_rieng_tung_mau_coco_giu_goc():
    from scripts.pose.p13_tinh_chinh import loss_p13

    goc = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    doi = goc.flip(0)
    nhan = torch.stack([goc] * 3)
    nhan_lr = torch.stack([doi] * 3)
    logits = torch.stack([goc, doi, doi]) * 12
    out = {"x_logits": logits, "y_logits": logits}
    lot = {"x_target": nhan, "y_target": nhan, "weight": torch.ones(3, 2),
           "x_target_lr": nhan_lr, "y_target_lr": nhan_lr, "weight_lr": torch.ones(3, 2),
           "bat_bien_lr": torch.tensor([True, True, False])}
    loss = loss_p13(out, lot)
    assert loss.shape == (3,)
    assert loss[0] == pytest.approx(loss[1].item())
    assert loss[2] > 10


def test_lr_smoke_dung_lich_du_buoc():
    from scripts.pose.p13_tinh_chinh import he_so_lr

    assert he_so_lr(1, 1000) == 0.02
    assert he_so_lr(20, 1000) == 0.4
    assert he_so_lr(50, 1000) == 1.0
    assert he_so_lr(525, 1000) == pytest.approx(0.5)
    assert he_so_lr(1000, 1000) == 0.0


def test_chan_test_truoc_khi_doc_checkpoint(tmp_path, capsys):
    from scripts.pose.p13_danh_gia import main

    duong = tmp_path / "ckpt-khong-ton-tai.pth"
    cac_co = ["--tap", "test", "--ckpt", f"E1={duong}", "--tau", ""]
    with pytest.raises(SystemExit) as loi:
        main(cac_co)
    assert loi.value.code != 0
    assert "--chot" in capsys.readouterr().err

    chot = tmp_path / "P13_chot_tren_val.json"
    chot.write_text(json.dumps({"ckpt": {"E1": {"sha256": "0" * 64, "giai_ma": ["argmax"]}}}),
                    encoding="utf-8")
    with pytest.raises(SystemExit) as loi:
        main([*cac_co, "--ckpt", f"N3={duong}", "--chot", str(chot)])
    assert loi.value.code != 0
    assert "N3" in capsys.readouterr().err

    with pytest.raises(SystemExit) as loi:
        main([*cac_co[:-1], "0.5", "--chot", str(chot)])
    assert loi.value.code != 0
    assert "soft_0.5" in capsys.readouterr().err


def _nguoi_dung_gia():
    anh = np.zeros((320, 240, 3), dtype=np.uint8)
    khop = np.ones((17, 3))
    khop[:, 0] = np.linspace(94, 120, 17)
    khop[:, 1] = np.linspace(32, 285, 17)
    return anh, khop, bbox_to_center_scale([68, 30, 150, 286])


def test_xoay_90_tat_giu_chuoi_ngau_nhien():
    anh, khop, cua_so = _nguoi_dung_gia()
    rng_cu, rng_moi = (np.random.default_rng(5) for _ in range(2))
    cu = TopDownAugment()(anh, khop, cua_so, (192, 256), rng_cu)
    moi = TopDownAugment(p_xoay_90=0)(anh, khop, cua_so, (192, 256), rng_moi)
    np.testing.assert_array_equal(cu[0], moi[0])
    np.testing.assert_array_equal(cu[1], moi[1])
    assert cu[2].keys() == moi[2].keys()
    for khoa in cu[2]:
        np.testing.assert_array_equal(cu[2][khoa], moi[2][khoa])
    assert rng_cu.random() == rng_moi.random()


def test_xoay_90_giu_dau_va_chan_trong_khung():
    anh, khop, cua_so = _nguoi_dung_gia()
    aug = TopDownAugment(rot=0, scale=(1, 1), p_xoay_90=1)
    rng = np.random.default_rng(0)
    dau = set()
    for _ in range(30):
        _, khop_moi, meta = aug(anh, khop, cua_so, (192, 256), rng)
        assert meta['xoay_90'] and 70 <= abs(meta['rot_deg']) <= 110
        assert (khop_moi[:, 2] > 0).all()
        dau.add(np.sign(meta['rot_deg']))
    assert dau == {-1, 1}


def test_scale_khi_xoay_90_chi_noi_canh_thieu():
    from fitcoach.pose.transforms import scale_khi_xoay_90

    np.testing.assert_allclose(scale_khi_xoay_90((75, 100), 0.75), (100, 400 / 3))
    # So với kích thước sau khi đổi trục, cả hai cạnh đều được giữ hoặc nới.
    np.testing.assert_allclose(scale_khi_xoay_90((160, 80), 0.75), (120, 160))


def test_xoay_90_va_lat_giu_khop_trung_cham():
    anh, khop, cua_so = _nguoi_dung_gia()
    khop[5] = [96, 129, 1]
    anh[129, 96] = 255
    aug = TopDownAugment(
        scale=(1, 1), flip_p=1, color_p=0, blur_p=0, occlusion_p=0,
        p_xoay_90=1, lech_90=0,
    )
    anh_moi, khop_moi, meta = aug(anh, khop, cua_so, (192, 256), np.random.default_rng(4))
    y, x = np.unravel_index(anh_moi[..., 0].argmax(), anh_moi.shape[:2])
    assert meta['flip'] and abs(meta['rot_deg']) == 90
    assert anh_moi[y, x, 0] > 0
    assert np.linalg.norm(khop_moi[6, :2] - [x, y]) <= 1.5


def test_soft_argmax_dinh_don_hai_dinh_va_conf_cu():
    codec = SimCCCodec(input_size=(32, 32))
    x = np.full((17, 64), -100, dtype=np.float32)
    y = x.copy()
    x[:, 12] = y[:, 28] = 0
    x[1, 20] = y[1, 44] = 0
    x[-1, -1] = y[-1, -1] = 100  # Kiểm tra chặn toạ độ ở mép.
    argmax = codec.decode(x, y)
    soft = codec.decode(x, y, tau=0.5)
    np.testing.assert_array_equal(codec.decode(x, y, tau=None), argmax)
    np.testing.assert_allclose(soft[:2, :2], [[6, 14], [8, 18]])
    np.testing.assert_array_equal(argmax[1, :2], [6, 14])
    np.testing.assert_array_equal(soft[-1, :2], [31, 31])
    np.testing.assert_array_equal(soft[:, 2], argmax[:, 2])
    with pytest.raises(ValueError, match='tau'):
        codec.decode(x, y, tau=0)


def test_model_giai_ma_nhieu_cach_tu_cung_dau_ra():
    model = build_pose_model('H2', pretrained=False, input_size=(64, 64))
    rng = np.random.default_rng(2)
    out = {
        'x_logits': rng.normal(size=(1, 17, 128)),
        'y_logits': rng.normal(size=(1, 17, 128)),
    }
    ket_qua = model.decode_nhieu(out, [0.25, 0.5, 1.0])
    assert list(ket_qua) == ['argmax', 'soft_0.25', 'soft_0.5', 'soft_1.0']
    np.testing.assert_array_equal(ket_qua['argmax'], model.decode(out))
    np.testing.assert_array_equal(ket_qua['soft_0.5'], model.decode(out, tau=0.5))


def test_moi_khung_forward_mot_lan(monkeypatch):
    from scripts.pose import p13_danh_gia as dg

    class ModelGia:
        input_size = (16, 12)
        so_lan_goi = 0

        def __call__(self, batch):
            self.so_lan_goi += 1
            return {"logits": batch}

        def decode_nhieu(self, out, cac_tau):
            gt = np.full((1, 17, 3), (4, 8, 0.5))
            return {"argmax": gt, **{f"soft_{tau}": gt for tau in cac_tau}}

    monkeypatch.setattr(dg, "doc_anh_unicode", lambda _: np.zeros((100, 100, 3), dtype=np.uint8))
    gt = np.zeros((3, 17, 3))
    chuoi = {
        "label": "pushup", "fps": 30.0, "frames": [None] * 3,
        "bbox": np.tile([0, 0, 80, 80], (3, 1)), "co_hop": np.array([True, False, True]),
        "gt17": gt, "gt17_lr": gt,
    }
    model = ModelGia()
    mau = dg.chay_chuoi(chuoi, model, torch.device("cpu"), (0.5, 1.0))
    assert model.so_lan_goi == 2
    assert list(mau) == ["argmax", "soft_0.5", "soft_1.0"]
    assert mau["argmax"]["pred17"].shape == (3, 17, 3)
