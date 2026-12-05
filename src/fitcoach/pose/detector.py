"""Tìm người theo tâm hộp, dùng chung tiền xử lý khi train và chạy thật."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

from fitcoach.pose.dataset import MEAN_IMAGENET, STD_IMAGENET

INPUT_SIZE = 256
STRIDE = 16
SCORE_THRESHOLD = 0.3
# Khi đo AP phải giữ cả hộp điểm thấp: AP quét mọi mức ngưỡng, cắt ở 0,3 sẽ làm AP thấp giả.
EVAL_SCORE_THRESHOLD = 0.05
TOP_K = 10
# Tầng 8 là tầng cuối còn lưới 16×16 khi ảnh vào là 256×256.
STRIDE16_LAYER = 8
STRIDE16_CHANNELS = 48


def letterbox(img_bgr, size=INPUT_SIZE):
    """Co cùng tỉ lệ hai trục, đệm đối xứng màu xám 114."""
    height, width = img_bgr.shape[:2]
    scale = size / max(height, width)
    pad_x = (size - width * scale) / 2
    pad_y = (size - height * scale) / 2
    # Giữ tỉ lệ cơ thể và dùng đệm số thực để đảo được cả khi phần đệm lẻ pixel.
    # OpenCV đặt tâm pixel đầu ở 0, còn hộp đo từ mép pixel đầu.
    shift = (scale - 1) / 2
    matrix = np.array([[scale, 0, pad_x + shift], [0, scale, pad_y + shift]])
    square = cv2.warpAffine(img_bgr, matrix, (size, size), borderValue=(114, 114, 114))
    return square, scale, pad_x, pad_y


def bo_letterbox(boxes, scale, pad_x, pad_y, *, size=INPUT_SIZE):
    """Đưa hộp về ảnh gốc, kẹp tại mép ảnh. Dùng cùng size lúc letterbox."""
    result = np.array(boxes, dtype=np.float32, copy=True)
    if result.size == 0:
        return result
    width = (size - 2 * pad_x) / scale
    height = (size - 2 * pad_y) / scale
    result[..., :4] = np.clip(
        (result[..., :4] - [pad_x, pad_y, pad_x, pad_y]) / scale,
        0, [width, height, width, height],
    )
    return result


def detector_tensor(square_bgr):
    """Đổi BGR sang RGB và chuẩn hoá đúng như lúc học ImageNet."""
    rgb = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    normalized = (rgb - MEAN_IMAGENET) / STD_IMAGENET
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))


class PersonDetectorNet(nn.Module):
    """Backbone phân loại và ba nhánh dự đoán trên lưới 16×16."""

    def __init__(self, pretrained=True, neck="v1"):
        super().__init__()
        if neck not in ("v1", "v2"):
            raise ValueError(f"Neck phải là v1 hoặc v2, nhận được {neck!r}.")
        self.cfg = {"backbone": "mobilenet_v3_small", "pretrained": pretrained,
                    "input_size": INPUT_SIZE, "stride": STRIDE, "neck": neck}
        self.backbone = mobilenet_v3_small(weights="DEFAULT" if pretrained else None).features
        project_deep = (
            nn.Conv2d(576, 96, kernel_size=1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        refine = (
            nn.Conv2d(96, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        if neck == "v1":
            # Giữ nguyên các chỉ số neck.0 đến neck.4 để nạp được checkpoint run1.
            self.neck = nn.Sequential(*project_deep, *refine)
        else:
            self.neck_deep = nn.Sequential(*project_deep)
            self.neck_skip = nn.Conv2d(STRIDE16_CHANNELS, 96, kernel_size=1)
            self.neck = nn.Sequential(*refine)
        self.heatmap = nn.Conv2d(96, 1, kernel_size=1)
        self.size_head = nn.Conv2d(96, 2, kernel_size=1)
        self.offset_head = nn.Conv2d(96, 2, kernel_size=1)
        # Sigmoid(-2,19) ≈ 0,1 vì ngay lúc khởi tạo đa số ô là nền.
        nn.init.constant_(self.heatmap.bias, -2.19)

    def forward(self, x):
        if self.cfg["neck"] == "v1":
            features = self.neck(self.backbone(x))
        else:
            features = self._forward_neck_v2(x)
        return {"heatmap": self.heatmap(features), "size": self.size_head(features),
                "offset": self.offset_head(features)}

    def _forward_neck_v2(self, x):
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index == STRIDE16_LAYER:
                skip = self.neck_skip(x)
        # Ghép chi tiết vị trí từ lưới 16×16 với ngữ cảnh từ tầng cuối.
        return self.neck(self.neck_deep(x) + skip)


def encode_targets(boxes_xyxy, size=INPUT_SIZE, stride=STRIDE):
    """Tạo heatmap, hai đích hồi quy và mask tại các ô tâm."""
    if size <= 0 or stride <= 0 or size % stride:
        raise ValueError("Kích thước ảnh phải chia hết cho stride dương.")
    grid_size = size // stride
    heatmap = np.zeros((1, grid_size, grid_size), dtype=np.float32)
    sizes = np.zeros((2, grid_size, grid_size), dtype=np.float32)
    offsets = np.zeros_like(sizes)
    mask = np.zeros_like(heatmap)
    grid_y, grid_x = np.ogrid[:grid_size, :grid_size]

    for box in np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4):
        if not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = np.clip(box, 0, size)
        width, height = x2 - x1, y2 - y1
        if width <= 0 or height <= 0:
            continue
        cx, cy = (x1 + x2) / (2 * stride), (y1 + y2) / (2 * stride)
        ix, iy = min(int(cx), grid_size - 1), min(int(cy), grid_size - 1)
        # Lấy cạnh ngắn phủ khoảng 6 sigma (±3 sigma), giữ sàn 0,8 ô
        # để người nhỏ vẫn có vùng lân cận được giảm phạt trong focal loss.
        sigma = max(0.8, min(width, height) / (6 * stride))
        distance2 = (grid_x - ix) ** 2 + (grid_y - iy) ** 2
        np.maximum(heatmap[0], np.exp(-distance2 / (2 * sigma**2)), out=heatmap[0])
        norm_size = np.array([width, height], dtype=np.float32) / size
        # Một ô chỉ giữ được một hộp. Giữ người lớn hơn vì app ưu tiên người trước camera.
        if norm_size.prod() > sizes[:, iy, ix].prod():
            sizes[:, iy, ix] = norm_size
            offsets[:, iy, ix] = (cx - ix, cy - iy)
            mask[0, iy, ix] = 1
    return {"heatmap": heatmap, "size": sizes, "offset": offsets, "mask": mask}


def focal_loss(logits, target):
    """Focal loss CenterNet với alpha=2 và beta=4."""
    logits = logits.float()
    positive = target == 1
    prob = logits.sigmoid()
    # Ô nền dễ có p nhỏ nên bị giảm trọng số. Ô gần tâm có target gần 1,
    # được giảm phạt thêm để dự đoán hơi lệch tâm vẫn có tín hiệu học.
    pos_loss = -(1 - prob).square() * F.logsigmoid(logits)
    neg_loss = -prob.square() * (1 - target).pow(4) * F.logsigmoid(-logits)
    return torch.where(positive, pos_loss, neg_loss).sum() / positive.sum().clamp_min(1)


def detector_loss(out, targets):
    """Trả loss tổng cùng ba thành phần chưa gộp để ghi log."""
    mask = targets["mask"].bool()
    n_centers = mask.sum().clamp_min(1)
    parts = {"heatmap": focal_loss(out["heatmap"], targets["heatmap"])}
    for key in ("size", "offset"):
        error = out[key].float() - targets[key]
        parts[key] = torch.where(mask, error, 0).abs().sum() / n_centers
    return sum(parts.values()), parts


@torch.inference_mode()
def decode(out, score_thr=SCORE_THRESHOLD, top_k=TOP_K):
    """Giải mã mỗi ảnh thành mảng (N, 5) trong ảnh vuông, xếp điểm giảm dần."""
    prob = out["heatmap"].float().sigmoid()
    # Chỉ đọc các đỉnh cục bộ để những ô sát nhau ít sinh hộp trùng.
    peaks = prob == F.max_pool2d(prob, kernel_size=3, stride=1, padding=1)
    scores, indices = prob.masked_fill(~peaks, -1).flatten(1).topk(
        min(top_k, prob.shape[-2] * prob.shape[-1])
    )
    grid_width = prob.shape[-1]
    cells = torch.stack((indices % grid_width, indices // grid_width), dim=-1)
    gather_idx = indices[:, None].expand(-1, 2, -1)
    sizes = out["size"].float().flatten(2).gather(2, gather_idx).transpose(1, 2)
    offsets = out["offset"].float().flatten(2).gather(2, gather_idx).transpose(1, 2)
    centers = (cells + offsets) * STRIDE
    half_size = sizes.clamp_min(0) * (INPUT_SIZE / 2)
    xyxy = torch.cat((centers - half_size, centers + half_size), dim=-1).clamp(0, INPUT_SIZE)
    detections = torch.cat((xyxy, scores[..., None]), dim=-1).cpu().numpy()
    return [rows[(rows[:, 4] >= score_thr) & _valid_boxes(rows)] for rows in detections]


def _valid_boxes(rows):
    return np.isfinite(rows).all(axis=1) & (rows[:, 2:4] > rows[:, :2]).all(axis=1)


class PersonDetector:
    """Giao diện cho app, nhận một frame BGR và trả hộp theo pixel ảnh gốc."""

    def __init__(self, model, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.train_cfg = {}
        self.score_thr = SCORE_THRESHOLD  # app dùng 0,3; lúc đo AP đổi thành EVAL_SCORE_THRESHOLD

    @classmethod
    def load(cls, ckpt_path, device):
        """Nạp trọng số đã lưu, không cần lại trọng số ImageNet."""
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = PersonDetectorNet(pretrained=False, neck=state["cfg"].get("neck", "v1"))
        _apply_checkpoint(state, model)
        detector = cls(model, device)
        detector.train_cfg = state.get("train_cfg", {})
        return detector

    @torch.inference_mode()
    def detect(self, frame_bgr):
        square, scale, pad_x, pad_y = letterbox(frame_bgr)
        image = detector_tensor(square)[None].to(self.device)
        out = decode(self.model(image), score_thr=self.score_thr)[0]
        boxes = bo_letterbox(out, scale, pad_x, pad_y)
        return boxes[_valid_boxes(boxes)]

    def detect_best(self, frame_bgr):
        boxes = self.detect(frame_bgr)
        return boxes[0] if len(boxes) else None


def save_checkpoint(path, model, optimizer, epoch, best_metric, *, scaler=None, train_cfg=None):
    """Lưu nguyên trạng thái optimizer, thay file cũ sau khi ghi xong."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "epoch": epoch, "best_metric": best_metric, "cfg": model.cfg}
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if train_cfg is not None:
        state["train_cfg"] = train_cfg
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(path, model, optimizer=None):
    """Khôi phục trọng số và optimizer nếu được truyền vào."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    _apply_checkpoint(state, model, optimizer)
    return state


def _apply_checkpoint(state, model, optimizer=None):
    cfg = state["cfg"]
    checkpoint_neck = cfg.get("neck", "v1")
    model_neck = model.cfg["neck"]
    if checkpoint_neck != model_neck:
        raise ValueError(f"Checkpoint dùng neck {checkpoint_neck}, mô hình dùng neck {model_neck}. "
                         f"Hãy chọn --neck {checkpoint_neck} khi tiếp tục train.")
    model.load_state_dict(state["model"])
    model.cfg = {**cfg, "neck": checkpoint_neck}
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])


def _dien_tich(boxes):
    return np.maximum(0, boxes[..., 2:4] - boxes[..., :2]).prod(axis=-1)


def _iou(box, boxes):
    start = np.maximum(box[:2], boxes[:, :2])
    end = np.minimum(box[2:4], boxes[:, 2:4])
    intersection = np.maximum(0, end - start).prod(axis=1)
    union = _dien_tich(box) + _dien_tich(boxes) - intersection
    return np.divide(intersection, union, out=np.zeros(len(boxes)), where=union > 0)


def ap50(preds, gts):
    """AP một lớp tại IoU 0,5. Hai danh sách đi theo cùng thứ tự ảnh."""
    if len(preds) != len(gts):
        raise ValueError("Dự đoán và nhãn phải có cùng số ảnh.")
    n_gt = sum(len(boxes) for boxes in gts)
    ranked = [(image_id, pred) for image_id, boxes in enumerate(preds) for pred in boxes]
    ranked.sort(key=lambda item: float(item[1][4]), reverse=True)
    matched = [np.zeros(len(boxes), dtype=bool) for boxes in gts]
    true_positive = np.zeros(len(ranked))
    if not n_gt or not ranked:
        return 0.0
    # Ghép tham lam theo điểm giảm dần. Một GT đã ghép thì hộp sau phải tìm GT khác.
    for rank, (image_id, pred) in enumerate(ranked):
        boxes = gts[image_id]
        if len(boxes):
            ious = _iou(pred, boxes)
            ious[matched[image_id]] = -1
            best = ious.argmax()
            if ious[best] >= 0.5:
                matched[image_id][best] = True
                true_positive[rank] = 1
    cumulative = np.cumsum(true_positive)
    recall = cumulative / n_gt
    precision = cumulative / np.arange(1, len(ranked) + 1)
    # Tại mỗi mốc recall, lấy precision tốt nhất ở mốc đó hoặc bên phải.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(envelope, 0)[indices].mean())


def recall_largest(preds, gts, score_thr=SCORE_THRESHOLD):
    """Tỉ lệ ảnh có GT mà hộp điểm cao nhất bắt đúng người lớn nhất.

    Chỉ tính hộp đạt ngưỡng của app (mặc định 0,3), vì app bỏ qua hộp yếu hơn."""
    correct, positive_images = 0, 0
    for pred, boxes in zip(preds, gts, strict=True):
        pred = pred[pred[:, 4] >= score_thr] if len(pred) else pred
        if len(boxes):
            positive_images += 1
            if len(pred):
                largest = _dien_tich(boxes).argmax()
                best = pred[pred[:, 4].argmax()]
                correct += int(_iou(best, boxes[largest:largest + 1])[0] >= 0.5)
    return correct / max(1, positive_images)
