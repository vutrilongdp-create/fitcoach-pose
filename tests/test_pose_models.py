"""Kiểm tra kho model pose H1–H6 (P03): forward + decode đúng shape + backward chạy.

Dùng pretrained=False (không tải weights) và input nhỏ 128×96 (H×W) — nhanh,
không cần dữ liệu, chạy CPU.
"""

import json

import numpy as np
import pytest
import torch

from fitcoach.pose.codecs import HeatmapCodec, RegressionCodec, SimCCCodec
from fitcoach.pose.models import CAU_HINH, build_pose_model

H, W = 96, 128  # input test nhỏ (H, W)
B = 2


def _du_lieu() -> torch.Tensor:
    return torch.rand(B, 3, H, W)


@pytest.mark.parametrize("ten", ["H1", "H2", "H3", "H4", "H5", "H6"])
def test_forward_decode_backward(ten):
    model = build_pose_model(ten, pretrained=False, input_size=(H, W))
    out = model(_du_lieu())
    # decode đúng shape, hữu hạn, nằm trong khung ảnh đầu vào
    kps = model.decode(out)
    assert kps.shape == (B, 17, 3)
    assert np.isfinite(kps).all()
    assert (kps[:, :, 0] >= 0 - 1e-4).all() and (kps[:, :, 0] <= W - 1 + 1e-4).all()
    assert (kps[:, :, 1] >= 0 - 1e-4).all() and (kps[:, :, 1] <= H - 1 + 1e-4).all()
    # conf của heatmap head là giá trị cực đại logit thô (không giới hạn [0,1])
    # — chỉ yêu cầu hữu hạn; conf ≤ 1 kiểm tra riêng cho head SimCC (softmax).
    # backward chạy qua cả backbone lẫn head
    loss = sum(v.sum() for v in out.values())
    loss.backward()
    co_grad = [
        p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.parameters()
    ]
    assert any(co_grad)


def test_simcc_conf_trong_0_1():
    model = build_pose_model("H2", pretrained=False, input_size=(H, W))
    out = model(_du_lieu())
    kps = model.decode(out)
    assert (kps[:, :, 2] > 0).all() and (kps[:, :, 2] <= 1.0 + 1e-6).all()


def test_cau_hinh_dung_bang_h1_h6():
    assert sorted(CAU_HINH) == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert CAU_HINH["H1"]["head"] == "simplebaseline"
    assert CAU_HINH["H3"]["head"] == "regression"
    assert {k for k, v in CAU_HINH.items() if v["head"] == "simcc"} == {"H2", "H4", "H5", "H6"}


def test_cfg_va_codec_khop_loai_head():
    m1 = build_pose_model("H1", pretrained=False, input_size=(H, W))
    assert m1.loai_head == "simplebaseline" and isinstance(m1.codec, HeatmapCodec)
    assert m1.cfg["backbone"] == "mobilenet_v3_large"
    assert m1.cfg["input_size"] == [H, W] and m1.cfg["stride"] == 32
    assert m1.cfg["heatmap_size"] == [24, 32]  # (96/32)·8, (128/32)·8
    m2 = build_pose_model("h2", pretrained=False, input_size=(H, W))  # hoa/thường không trọng
    assert m2.loai_head == "simcc" and isinstance(m2.codec, SimCCCodec)
    assert m2.codec.so_bin_x == W * 2 and m2.codec.so_bin_y == H * 2
    m3 = build_pose_model("H3", pretrained=False, input_size=(H, W))
    assert m3.loai_head == "regression" and isinstance(m3.codec, RegressionCodec)
    # cfg là dict thuần kiểu cơ bản (lưu được checkpoint json/yaml)
    json.dumps(m1.cfg)


def test_hinh_dang_dau_ra_theo_loai_head():
    out1 = build_pose_model("H1", pretrained=False, input_size=(H, W))(_du_lieu())
    assert set(out1) == {"heatmap"}
    assert tuple(out1["heatmap"].shape) == (B, 17, 24, 32)
    out2 = build_pose_model("H2", pretrained=False, input_size=(H, W))(_du_lieu())
    assert set(out2) == {"x_logits", "y_logits"}
    assert tuple(out2["x_logits"].shape) == (B, 17, 256)  # W·k = 128·2
    assert tuple(out2["y_logits"].shape) == (B, 17, 192)  # H·k = 96·2
    out3 = build_pose_model("H3", pretrained=False, input_size=(H, W))(_du_lieu())
    assert set(out3) == {"reg", "aux_heatmap"}
    assert tuple(out3["reg"].shape) == (B, 17, 2)
    assert bool((out3["reg"] > 0).all()) and bool((out3["reg"] < 1).all())  # sigmoid
    assert tuple(out3["aux_heatmap"].shape)[0:2] == (B, 17)  # 2 deconv → 1/8 ảnh
    assert tuple(out3["aux_heatmap"].shape)[-2:] == (12, 16)


def test_input_qua_nho_va_ten_sai_bao_loi():
    with pytest.raises(ValueError):
        build_pose_model("H1", pretrained=False, input_size=(16, 16))
    with pytest.raises(ValueError):
        build_pose_model("H99", pretrained=False, input_size=(H, W))


def test_so_khop_tuy_chinh():
    m = build_pose_model("H2", pretrained=False, input_size=(H, W), num_joints=13)
    out = m(_du_lieu())
    assert out["x_logits"].shape[1] == 13 and out["y_logits"].shape[1] == 13
    # decode chuẩn hoá giao diện COCO-17 → chặn rõ ràng với số khớp khác
    with pytest.raises(ValueError, match="COCO-17"):
        m.decode(out)


def test_h3_aux_heatmap_co_gradient_khi_train():
    m = build_pose_model("H3", pretrained=False, input_size=(H, W))
    out = m(_du_lieu())
    # loss = reg + aux → cả hai nhánh nhận gradient
    loss = out["reg"].sum() + out["aux_heatmap"].sum()
    loss.backward()
    grad_aux = [p.grad is not None for p in m.head.aux.parameters()]
    grad_mlp = [p.grad is not None for p in m.head.mlp.parameters()]
    assert any(grad_aux) and any(grad_mlp)
