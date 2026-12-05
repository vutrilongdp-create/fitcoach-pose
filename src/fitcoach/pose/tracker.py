"""Chọn và bám người tập, sau đó suy ra các khớp trong hộp được chọn."""

from __future__ import annotations

import time

from math import isfinite, pi

import cv2
import numpy as np
import torch

from fitcoach.pose.dataset import MEAN_IMAGENET, STD_IMAGENET
from fitcoach.pose.detector import _dien_tich, _iou
from fitcoach.pose.transforms import affine_points, bbox_to_center_scale, get_affine
from fitcoach.video.io import iter_frames


CHINH_SACH = ("diem_cao", "to_nhat", "diem_x_dien_tich", "bam_theo")

# Cấu hình mặc định của app (P10, đo trên Penn test với detector run2c — xem reports/tasks/P10.md).
# Chọn bam_theo vì: độ đúng ngang các cách khác, ít nhảy người nhất, và lỗi của nó (bám nhầm từ đầu)
# sửa được bằng giao diện (bắt đầu buổi tập một mình / chọn lại người); còn to_nhat nhảy sang người
# đứng phía sau khi người tập nằm xuống (chống đẩy, plank) — lỗi không sửa được bằng giao diện.
CAU_HINH_APP = {
    "chinh_sach": "bam_theo", "diem_min": 0.2, "alpha": 1.0, "iou_min": 0.5,
    "giu_toi_da": 5, "muot_hop": {"min_cutoff": 1.0, "beta": 0.01},
}


def chon_hop(
    boxes, frame_wh, *, chinh_sach="bam_theo", hop_truoc=None,
    diem_min=0.3, alpha=0.5, iou_min=0.3,
) -> int | None:
    """Trả chỉ số hộp được chọn trong mảng gốc (N, 5), hoặc None."""
    if chinh_sach not in CHINH_SACH:
        raise ValueError(f"Chính sách chọn hộp không hợp lệ: {chinh_sach!r}")
    boxes = np.asarray(boxes).reshape(-1, 5)
    chi_so = np.flatnonzero(boxes[:, 4] >= diem_min)
    if not chi_so.size:
        return None
    if chi_so.size == 1:
        return int(chi_so[0])

    hop = boxes[chi_so]
    if chinh_sach == "bam_theo" and hop_truoc is not None:
        iou = _iou(np.asarray(hop_truoc), hop)
        vi_tri = int(np.argmax(iou))
        if iou[vi_tri] >= iou_min:
            return int(chi_so[vi_tri])

    # Các chỉ số đi theo thứ tự gốc nên argmax lấy chỉ số nhỏ nhất khi hoà.
    if chinh_sach == "diem_cao" or (alpha == 0 and chinh_sach != "to_nhat"):
        gia_tri = hop[:, 4]
    elif chinh_sach == "to_nhat":
        gia_tri = _dien_tich(hop)
    else:
        rong, cao = frame_wh
        gia_tri = hop[:, 4] * (_dien_tich(hop) / (rong * cao)) ** alpha
    return int(chi_so[np.argmax(gia_tri)])


class OneEuroFilter:
    """Lọc One Euro (Casiez và cộng sự, 2012) theo dấu thời gian tính bằng giây.

    ``min_cutoff`` nhỏ cho tín hiệu mượt hơn nhưng trễ hơn. ``beta`` lớn giảm
    độ trễ khi chuyển động nhanh. Mỗi phần tử được lọc riêng.
    """

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        """Xoá lịch sử để mẫu kế tiếp bắt đầu một chuỗi mới."""
        self._t_truoc = None
        self._x_loc = None
        self._toc_do_loc = None

    def __call__(self, x, t: float) -> np.ndarray:
        """Nhận một mẫu mới và trả mảng đã lọc với cùng kích thước."""
        x = np.asarray(x, dtype=np.float64)
        if self._t_truoc is None:
            self._x_loc = x.copy()
            self._toc_do_loc = np.zeros_like(x)
        else:
            dt = t - self._t_truoc
            if dt <= 0:
                raise ValueError("Dấu thời gian của bộ lọc phải tăng qua từng mẫu.")

            # Dùng mẫu đã lọc trước đó theo bản hiệu chỉnh của tác giả.
            toc_do = (x - self._x_loc) / dt
            he_so_d = 1 / (1 + 1 / (2 * pi * self.d_cutoff * dt))
            self._toc_do_loc += he_so_d * (toc_do - self._toc_do_loc)
            cutoff = self.min_cutoff + self.beta * np.abs(self._toc_do_loc)
            he_so_x = 1 / (1 + 1 / (2 * pi * cutoff * dt))
            self._x_loc += he_so_x * (x - self._x_loc)

        self._t_truoc = t
        return self._x_loc.copy()


class BamNguoi:
    """Chọn hộp theo từng khung và giữ hộp gần nhất khi phát hiện bị hụt.

    ``ty_le_doi`` (chỉ dùng với ``bam_theo``): nếu có người khác có diện tích hộp lớn hơn
    ``ty_le_doi`` lần người đang bám, liên tục ``khung_doi`` khung, thì chuyển sang người đó.
    Lý do: người tập thường đứng gần camera nhất; bám theo giúp hộp không nhảy khi có người
    đi ngang qua trong chốc lát, còn luật đổi giúp sửa khi lỡ bám nhầm từ đầu.
    """

    def __init__(
        self, *, chinh_sach="bam_theo", diem_min=0.3, alpha=0.5, iou_min=0.3,
        giu_toi_da=0, muot_hop=None, ty_le_doi=None, khung_doi=15,
    ):
        self.chinh_sach = chinh_sach
        self.diem_min = diem_min
        self.alpha = alpha
        self.iou_min = iou_min
        self.giu_toi_da = giu_toi_da
        self.ty_le_doi = ty_le_doi
        self.khung_doi = khung_doi
        self._loc_hop = OneEuroFilter(**muot_hop) if muot_hop is not None else None
        self.reset()

    def reset(self) -> None:
        """Quên người cũ và khởi tạo lại bộ lọc hộp."""
        self._hop_tho = None
        self._hop_tra_ve = None
        self._so_khung_mat = 0
        self._dem_to_hon = 0
        if self._loc_hop is not None:
            self._loc_hop.reset()

    def _xet_doi_nguoi(self, boxes, chi_so) -> int:
        """Đếm số khung liên tục có người to hơn hẳn; đủ ``khung_doi`` thì trả chỉ số người đó."""
        hop_le = np.flatnonzero(boxes[:, 4] >= self.diem_min)
        dien_tich = _dien_tich(boxes[hop_le])
        to_hon = dien_tich >= self.ty_le_doi * _dien_tich(boxes[chi_so:chi_so + 1])[0]
        if not to_hon.any():
            self._dem_to_hon = 0
            return chi_so
        self._dem_to_hon += 1
        if self._dem_to_hon < self.khung_doi:
            return chi_so
        self._dem_to_hon = 0
        return int(hop_le[to_hon][np.argmax(dien_tich[to_hon])])

    def cap_nhat(self, boxes, frame_wh, t: float) -> np.ndarray | None:
        """Cập nhật từ hộp detector và trả hộp xyxy hoặc None."""
        boxes = np.asarray(boxes).reshape(-1, 5)
        chi_so = chon_hop(
            boxes, frame_wh, chinh_sach=self.chinh_sach, hop_truoc=self._hop_tho,
            diem_min=self.diem_min, alpha=self.alpha, iou_min=self.iou_min,
        )
        if chi_so is None:
            if self._hop_tra_ve is not None and self._so_khung_mat < self.giu_toi_da:
                self._so_khung_mat += 1
                return self._hop_tra_ve.copy()
            self.reset()
            return None

        if self.ty_le_doi is not None and self.chinh_sach == "bam_theo" and self._hop_tho is not None:
            chi_so = self._xet_doi_nguoi(boxes, chi_so)

        hop_tho = boxes[chi_so, :4].copy()
        hop_chon = hop_tho
        if self._loc_hop is not None:
            # Đổi sang người khác thì bắt đầu lọc lại, để hộp không trượt dần qua khoảng giữa hai người.
            if self._hop_tho is not None and _iou(self._hop_tho, hop_tho[None])[0] < self.iou_min:
                self._loc_hop.reset()
            hop_chon = self._loc_hop(hop_tho, t)
            # Bốn toạ độ lọc riêng có thể giao nhau khi hộp co hoặc dịch nhanh.
            if hop_chon[2] <= hop_chon[0] or hop_chon[3] <= hop_chon[1]:
                self._loc_hop.reset()
                hop_chon = self._loc_hop(hop_tho, t)

        self._so_khung_mat = 0
        self._hop_tho = hop_tho
        self._hop_tra_ve = hop_chon
        return hop_chon.copy()


def cat_nguoi(frame_bgr, box, input_size=(256, 192), padding=1.25) -> tuple[torch.Tensor, np.ndarray]:
    """Trả ảnh chuẩn hoá (3, H, W) và affine đưa điểm cắt về ảnh gốc."""
    cao, rong = input_size
    kich_thuoc = (rong, cao)
    tam, ty_le = bbox_to_center_scale(box, aspect=rong / cao, padding=padding)
    affine = get_affine(tam, ty_le, 0.0, kich_thuoc)
    anh_cat = cv2.warpAffine(frame_bgr, affine.astype(np.float32), kich_thuoc, flags=cv2.INTER_LINEAR)

    anh_rgb = cv2.cvtColor(anh_cat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    anh_rgb = (anh_rgb - MEAN_IMAGENET) / STD_IMAGENET
    anh_tensor = torch.from_numpy(np.ascontiguousarray(anh_rgb.transpose(2, 0, 1)))
    affine_nghich = get_affine(tam, ty_le, 0.0, kich_thuoc, inv=True)
    return anh_tensor, affine_nghich


class PosePipeline:
    """Pipeline hai tầng gồm detector người và model pose chạy trên ảnh cắt."""

    def __init__(
        self, detector, pose_model, bam_nguoi=None, loc_khop=None, device="cpu", tau=None,
        chuan_hoa_conf=False,
    ):
        if tau is not None:
            try:
                hop_le = isfinite(tau) and tau > 0
            except (TypeError, OverflowError):
                hop_le = False
            if not hop_le:
                raise ValueError("Nhiệt độ giải mã tau phải hữu hạn và lớn hơn 0.")
        self.tau = tau
        # Tham số giải mã chỉ truyền khi khác mặc định, để model giả chỉ có decode(dau_ra) vẫn chạy.
        self._tham_so_giai_ma = {}
        if tau is not None:
            self._tham_so_giai_ma["tau"] = tau
        if chuan_hoa_conf:
            self._tham_so_giai_ma["chuan_hoa_conf"] = True
        self.detector = detector
        self.pose_model = pose_model
        self.device = torch.device(device)
        if hasattr(pose_model, "to"):
            self.pose_model.to(self.device)
        if hasattr(pose_model, "eval"):
            self.pose_model.eval()
        self.bam_nguoi = bam_nguoi if bam_nguoi is not None else BamNguoi(**CAU_HINH_APP)
        # Detector mặc định bỏ hộp dưới 0,3, nhưng P10 đo với ngưỡng lọc của BamNguoi (0,2 trong
        # CAU_HINH_APP). Hạ ngưỡng detector xuống bằng diem_min để app chạy đúng như cấu hình đã đo.
        if hasattr(detector, "score_thr"):
            detector.score_thr = min(detector.score_thr, self.bam_nguoi.diem_min)
        self._loc_khop = OneEuroFilter(**loc_khop) if loc_khop is not None else None

    def reset(self) -> None:
        """Quên trạng thái bám người và làm mượt khớp của clip trước."""
        self.bam_nguoi.reset()
        if self._loc_khop is not None:
            self._loc_khop.reset()

    @torch.inference_mode()
    def process(self, frame_bgr, t: float) -> dict:
        """Trả hộp người và 17 khớp theo toạ độ ảnh gốc tại thời điểm t (giây)."""
        cao, rong = frame_bgr.shape[:2]
        t0 = time.perf_counter()
        boxes = self.detector.detect(frame_bgr)  # trả numpy → GPU đã đồng bộ, đo đúng
        hop = self.bam_nguoi.cap_nhat(boxes, (rong, cao), t)
        t1 = time.perf_counter()
        # APP_T08: thời gian tầng 1 / tầng 2 của khung vừa xử lý (ms), để biết khâu nào là nút thắt.
        self.thoi_gian_ms_cuoi = {"tang1": (t1 - t0) * 1e3, "tang2": 0.0}
        if hop is None:
            if self._loc_khop is not None:
                self._loc_khop.reset()
            return {"box": None, "keypoints": None}

        anh_cat, affine_nghich = cat_nguoi(frame_bgr, hop, input_size=self.pose_model.input_size)
        dau_ra = self.pose_model(anh_cat.unsqueeze(0).to(self.device))
        khop = self.pose_model.decode(dau_ra, **self._tham_so_giai_ma)[0]
        if torch.is_tensor(khop):
            khop = khop.cpu().numpy()
        xy = affine_points(khop[:, :2], affine_nghich)
        if self._loc_khop is not None:
            xy = self._loc_khop(xy, t)
        self.thoi_gian_ms_cuoi["tang2"] = (time.perf_counter() - t1) * 1e3
        return {"box": hop, "keypoints": np.column_stack((xy, khop[:, 2]))}

    def process_video(self, path, target_fps=None, max_side=None):
        """Đọc video và sinh từng cặp (Frame, kết quả pose), bắt đầu với trạng thái mới."""
        self.reset()
        for khung in iter_frames(path, target_fps=target_fps, max_side=max_side):
            yield khung, self.process(khung.image, khung.timestamp_ms / 1000)
