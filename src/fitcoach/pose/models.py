"""Kho model pose H1–H6: backbone ImageNet (torchvision) + head tự thiết kế.

6 cấu hình theo ``docs/de_xuat/01_MODEL_POSE.md`` §2:
- H1 MobileNetV3-Large + SimpleBaseline (heatmap) · H2 MobileNetV3-Large + SimCC
- H3 MobileNetV3-Large + Regression (kèm nhánh heatmap phụ trợ khi train)
- H4 ResNet-18 + SimCC · H5 EfficientNet-B0 + SimCC · H6 MobileNetV3-Small + SimCC

Giao diện thống nhất (khớp codec P02 — toạ độ theo hệ ẢNH ĐẦU VÀO
``input_size = (H, W)``):
- ``model(x)`` trả dict theo loại head: ``{"heatmap": ...}`` /
  ``{"x_logits": ..., "y_logits": ...}`` / ``{"reg": ..., "aux_heatmap": ...}``.
- ``model.codec``: codec tương ứng từ ``fitcoach.pose.codecs``.
- ``model.decode(out) -> (B, num_joints, 3)`` = (x, y, conf) pixel ảnh.
- ``model.cfg``: dict thông số (tên backbone/head, kích thước...) để lưu
  checkpoint.

Toàn bộ backbone dùng stride 32 (torchvision: mobilenet_v3_*, resnet18,
efficientnet_b0) — kiểm chứng tại lúc dựng bằng forward thử, sai sẽ báo lỗi.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
import torchvision

from fitcoach.pose.codecs import HeatmapCodec, RegressionCodec, SimCCCodec

__all__ = [
    "CAU_HINH",
    "STRIDE_BACKBONE",
    "build_pose_model",
    "PoseModel",
    "SimpleBaselineHead",
    "SimCCHead",
    "RegressionHead",
]

# Bảng cấu hình H1–H6 (01_MODEL_POSE.md §2).
CAU_HINH: dict[str, dict[str, str]] = {
    "H1": {"backbone": "mobilenet_v3_large", "head": "simplebaseline"},
    "H2": {"backbone": "mobilenet_v3_large", "head": "simcc"},
    "H3": {"backbone": "mobilenet_v3_large", "head": "regression"},
    "H4": {"backbone": "resnet18", "head": "simcc"},
    "H5": {"backbone": "efficientnet_b0", "head": "simcc"},
    "H6": {"backbone": "mobilenet_v3_small", "head": "simcc"},
}

# Bước xuống cuối feature extractor của các backbone được dùng (pixel đặc trưng
# = input / 32).
STRIDE_BACKBONE = 32


def _xay_dung_backbone(ten: str, pretrained: bool) -> nn.Module:
    """Backbone torchvision; pretrained=True thì tải weights='DEFAULT'."""
    weights = "DEFAULT" if pretrained else None
    if ten == "mobilenet_v3_large":
        return torchvision.models.mobilenet_v3_large(weights=weights).features
    if ten == "mobilenet_v3_small":
        return torchvision.models.mobilenet_v3_small(weights=weights).features
    if ten == "resnet18":
        m = torchvision.models.resnet18(weights=weights)
        return nn.Sequential(*list(m.children())[:-2])  # bỏ avgpool + fc
    if ten == "efficientnet_b0":
        return torchvision.models.efficientnet_b0(weights=weights).features
    raise ValueError(f"Backbone không hỗ trợ: {ten!r}")


class SimpleBaselineHead(nn.Module):
    """3 lớp deconv 4×4 stride 2 (256 kênh, BN+ReLU) → conv 1×1 ra heatmap."""

    def __init__(self, so_kenh_vao: int, so_khop: int) -> None:
        super().__init__()
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(so_kenh_vao, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, so_khop, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.deconv(feat)


class SimCCHead(nn.Module):
    """Conv 1×1 → num_joints kênh → flatten không gian → 2 Linear ra W·k / H·k.

    ``khong_gian`` = h × w của đặc trưng (số phần tử vector cho mỗi khớp);
    hai Linear dùng chung trọng số cho mọi khớp.
    """

    def __init__(
        self, so_kenh_vao: int, so_khop: int, khong_gian: int,
        so_bin_x: int, so_bin_y: int,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(so_kenh_vao, so_khop, 1)
        self.fc_x = nn.Linear(khong_gian, so_bin_x)
        self.fc_y = nn.Linear(khong_gian, so_bin_y)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.conv(feat)  # (B, J, h, w)
        flat = z.flatten(2)  # (B, J, h*w)
        return self.fc_x(flat), self.fc_y(flat)  # (B, J, W·k), (B, J, H·k)


class RegressionHead(nn.Module):
    """GAP → MLP → num_joints×2 sigmoid (toạ độ chuẩn hoá [0,1]) + heatmap phụ trợ.

    Nhánh heatmap phụ trợ chỉ dùng khi train (mất mát phụ trợ), không dùng khi decode.
    """

    def __init__(self, so_kenh_vao: int, so_khop: int, an: int = 256) -> None:
        super().__init__()
        self.so_khop = so_khop
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(so_kenh_vao, an),
            nn.ReLU(inplace=True),
            nn.Linear(an, so_khop * 2),
        )
        self.aux = nn.Sequential(
            nn.ConvTranspose2d(so_kenh_vao, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, so_khop, 1),
        )

    def forward(
        self, feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.gap(feat)
        reg = torch.sigmoid(self.mlp(z)).view(-1, self.so_khop, 2)  # (B, J, 2) ∈ (0,1)
        aux = self.aux(feat)  # heatmap phụ trợ (B, J, h·4, w·4)
        return reg, aux


class PoseModel(nn.Module):
    """Model pose đầy đủ: backbone + head + codec + decode."""

    def __init__(
        self,
        name: str,
        num_joints: int = 17,
        input_size: tuple[int, int] = (256, 192),
        pretrained: bool = True,
        split_ratio: float = 2.0,
        sigma_heatmap: float = 2.0,
        sigma_simcc: float = 6.0,
    ) -> None:
        super().__init__()
        ten = str(name).strip().upper()
        if ten not in CAU_HINH:
            raise ValueError(
                f"Tên model không hợp lệ: {name!r} (chọn trong {sorted(CAU_HINH)})"
            )
        if min(input_size) < STRIDE_BACKBONE:
            raise ValueError(
                f"input_size {input_size} quá nhỏ (cần ≥ {STRIDE_BACKBONE} mỗi chiều)"
            )
        cau_hinh = CAU_HINH[ten]
        self.name = ten
        self.num_joints = int(num_joints)
        self.input_size = (int(input_size[0]), int(input_size[1]))  # (H, W)
        self.split_ratio = float(split_ratio)
        self.loai_head = cau_hinh["head"]
        self.backbone = _xay_dung_backbone(cau_hinh["backbone"], pretrained)
        H, W = self.input_size
        feat_h, feat_w = H // STRIDE_BACKBONE, W // STRIDE_BACKBONE
        # Kiểm chứng stride bằng forward thử; số kênh đầu ra lấy động.
        with torch.no_grad():
            feat = self.backbone(torch.zeros(1, 3, H, W))
        if tuple(feat.shape[-2:]) != (feat_h, feat_w):
            raise ValueError(
                f"Backbone {cau_hinh['backbone']} cho đặc trưng {tuple(feat.shape[-2:])}, "
                f"kỳ vọng ({feat_h}, {feat_w}) — stride khác {STRIDE_BACKBONE}"
            )
        so_kenh = int(feat.shape[1])
        self.cfg: dict = {
            "name": ten,
            "backbone": cau_hinh["backbone"],
            "head": cau_hinh["head"],
            "num_joints": self.num_joints,
            "input_size": [H, W],
            "stride": STRIDE_BACKBONE,
            "pretrained": bool(pretrained),
        }
        if self.loai_head == "simplebaseline":
            self.head = SimpleBaselineHead(so_kenh, self.num_joints)
            khong_gian_hm = (feat_h * 8, feat_w * 8)  # 3 deconv stride 2
            self.cfg["heatmap_size"] = list(khong_gian_hm)
            self.cfg["sigma_heatmap"] = float(sigma_heatmap)
            self.codec = HeatmapCodec(self.input_size, khong_gian_hm, sigma_heatmap)
        elif self.loai_head == "simcc":
            so_bin_x = int(round(W * self.split_ratio))
            so_bin_y = int(round(H * self.split_ratio))
            self.head = SimCCHead(so_kenh, self.num_joints, feat_h * feat_w, so_bin_x, so_bin_y)
            self.cfg.update(
                {
                    "split_ratio": self.split_ratio,
                    "so_bin": [so_bin_x, so_bin_y],
                    "sigma_simcc": float(sigma_simcc),
                }
            )
            self.codec = SimCCCodec(self.input_size, self.split_ratio, sigma_simcc)
        elif self.loai_head == "regression":
            self.head = RegressionHead(so_kenh, self.num_joints)
            self.cfg["an_mlp"] = 256
            self.codec = RegressionCodec(self.input_size)
        else:
            raise ValueError(f"Loại head không hỗ trợ: {self.loai_head!r}")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x)
        if self.loai_head == "simplebaseline":
            return {"heatmap": self.head(feat)}
        if self.loai_head == "simcc":
            x_logits, y_logits = self.head(feat)
            return {"x_logits": x_logits, "y_logits": y_logits}
        reg, aux_heatmap = self.head(feat)
        return {"reg": reg, "aux_heatmap": aux_heatmap}

    def decode(
        self, out: dict[str, torch.Tensor], tau: float | None = None,
        chuan_hoa_conf: bool = False,
    ) -> np.ndarray:
        """Đầu ra model → (B, 17, 3) = (x, y, conf) pixel ảnh đầu vào.

        Codec của P02 chuẩn hoá giao diện COCO-17, nên decode chỉ hỗ trợ
        ``num_joints = 17``; với số khớp khác (vd. Penn 13 khi train) hãy
        decode bằng codec riêng ở tầng train. Chỉ head SimCC có soft-argmax
        khi truyền ``tau > 0``.
        """
        if self.num_joints != 17:
            raise ValueError(
                f"decode chỉ hỗ trợ giao diện COCO-17 (num_joints=17), "
                f"model đang có {self.num_joints} khớp"
            )
        if tau is not None and self.loai_head != "simcc":
            raise ValueError("Chỉ head SimCC hỗ trợ tau cho soft-argmax")
        if chuan_hoa_conf and self.loai_head != "simcc":
            raise ValueError("Chỉ head SimCC có chuẩn hoá conf theo đỉnh nhãn Gauss")
        if "heatmap" in out:
            hm = out["heatmap"]
            kich_thuoc = (int(hm.shape[-2]), int(hm.shape[-1]))
            codec = HeatmapCodec(
                self.input_size, kich_thuoc, float(self.cfg.get("sigma_heatmap", 2.0))
            )
            return codec.decode(hm)
        if "x_logits" in out and "y_logits" in out:
            return self.codec.decode(
                out["x_logits"], out["y_logits"], tau=tau, chuan_hoa_conf=chuan_hoa_conf
            )
        if "reg" in out:
            reg = out["reg"]
            so_khung = int(reg.shape[0])
            conf = np.ones((so_khung, self.num_joints), dtype=np.float64)
            return self.codec.decode(reg, conf)
        raise ValueError(
            f"Không nhận diện được đầu ra model: các khoá {sorted(out)}"
        )

    def decode_nhieu(
        self, out: dict[str, torch.Tensor], cac_tau: Iterable[float]
    ) -> dict[str, np.ndarray]:
        """Giải mã argmax và từng soft-argmax từ cùng một lượt forward."""
        # Chuyển về CPU một lần vì mọi cách giải mã dùng cùng logits.
        out_cpu = {
            ten: gia_tri.detach().cpu() if isinstance(gia_tri, torch.Tensor) else gia_tri
            for ten, gia_tri in out.items()
        }
        ket_qua = {"argmax": self.decode(out_cpu)}
        for tau in cac_tau:
            ket_qua[f"soft_{float(tau)}"] = self.decode(out_cpu, tau=tau)
        return ket_qua


def build_pose_model(
    name: str,
    num_joints: int = 17,
    input_size: tuple[int, int] = (256, 192),
    pretrained: bool = True,
) -> PoseModel:
    """Dựng model pose theo tên cấu hình H1–H6 (không phân biệt hoa/thường)."""
    return PoseModel(
        name,
        num_joints=num_joints,
        input_size=input_size,
        pretrained=pretrained,
    )
