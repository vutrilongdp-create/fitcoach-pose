"""Đánh giá checkpoint pose trên Penn Action test.

Cách chạy (PowerShell)
    python -X utf8 scripts/pose/eval_penn.py --hop gt
    python -X utf8 scripts/pose/eval_penn.py --hop detector
    python -X utf8 scripts/pose/eval_penn.py --app --hop detector

PCK chính là bản bất biến trái/phải. Hai cách lấy hộp đều chuẩn hoá PCK theo
hộp nhãn Penn để so với E0. Tốc độ model đo trên từng ảnh cắt (batch 1).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np
import torch

from fitcoach.paths import REPO_ROOT, data_root, runs_dir
from fitcoach.pose.app import DETECTOR_APP, POSE_APP, kiem_tra_checkpoint, nap_pose_model
from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.detector import PersonDetector
from fitcoach.pose.tracker import CAU_HINH_APP, BamNguoi, PosePipeline, cat_nguoi
from fitcoach.pose.transforms import affine_points

if __package__:
    from . import eval_mediapipe_penn as e0
else:
    import eval_mediapipe_penn as e0


SO_ANH_KHOI_DONG = 10
nap_model = nap_pose_model


class ModelDoThoiGian:
    """Bọc forward để đo cùng một phần của model ở cả hai chế độ lấy hộp."""

    def __init__(self, model, device: torch.device):
        self.model = model.to(device).eval()
        self.input_size = model.input_size
        self.device = device
        self.so_lan_goi = 0
        self.so_anh_da_do = 0
        self.thoi_gian_s = 0.0

    def __call__(self, anh):
        self.so_lan_goi += 1
        if self.so_lan_goi <= SO_ANH_KHOI_DONG:
            return self.model(anh)

        # Đồng bộ hai đầu vì CUDA xếp lệnh bất đồng bộ. Loại cả bước chuyển ảnh
        # lên GPU, detector, cắt ảnh và giải mã để chỉ đo forward của model pose.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        bat_dau = time.perf_counter()
        dau_ra = self.model(anh)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.thoi_gian_s += time.perf_counter() - bat_dau
        self.so_anh_da_do += 1
        return dau_ra

    def decode(self, dau_ra, **tham_so):
        return self.model.decode(dau_ra, **tham_so)


def _doan_tu_hop_nhan(anh, hop, model: ModelDoThoiGian, tau=None, chuan_hoa_conf=False) -> np.ndarray | None:
    """Cắt theo nhãn GT và đưa các khớp từ ảnh cắt về ảnh gốc."""
    if not np.isfinite(hop).all() or (hop[2:] <= hop[:2]).any():
        return None
    anh_cat, affine_nghich = cat_nguoi(anh, hop, input_size=model.input_size, padding=1.25)
    dau_ra = model(anh_cat.unsqueeze(0).to(model.device))
    tham_so = {} if tau is None else {"tau": tau}
    if chuan_hoa_conf:
        tham_so["chuan_hoa_conf"] = True
    khop = model.decode(dau_ra, **tham_so)[0]
    if torch.is_tensor(khop):
        khop = khop.cpu().numpy()
    xy = affine_points(khop[:, :2], affine_nghich)
    return np.column_stack((xy, khop[:, 2]))


def _chay_chuoi(
    row: dict, model: ModelDoThoiGian, pipeline: PosePipeline | None, tau=None, chuan_hoa_conf=False,
) -> dict:
    bat_dau = time.perf_counter()
    so_anh_truoc = model.so_anh_da_do
    infer_truoc = model.thoi_gian_s
    gt = e0.gt_coco17_cho_chuoi(row)
    so_nhan = len(gt["gt17"])
    so_khung = min(so_nhan, len(gt["frames"]))
    if so_khung == 0:
        raise ValueError(f"Chuỗi {row['seq_id']} thiếu khung ảnh hoặc nhãn Penn.")
    if so_khung < so_nhan:
        print(f"Cảnh báo {row['seq_id']}: có {so_nhan} nhãn và {so_khung} khung ảnh.", flush=True)
    fps = row["fps"]
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"FPS phải hữu hạn và dương, nhận {fps} ở chuỗi {row['seq_id']}.")

    gt17 = gt["gt17"][:so_khung]
    bbox = gt["bbox"][:so_khung]
    pred = np.zeros_like(gt17, dtype=np.float64)
    co_hop = np.zeros(so_khung, dtype=bool)
    if pipeline is not None:
        pipeline.reset()  # Hộp được giữ và bộ lọc hộp chỉ có ý nghĩa trong một clip.
    for i, duong in enumerate(gt["frames"][:so_khung]):
        anh = doc_anh_unicode(duong)
        if pipeline is None:
            khop = _doan_tu_hop_nhan(anh, bbox[i], model, tau=tau, chuan_hoa_conf=chuan_hoa_conf)
        else:
            # PosePipeline dùng giây, nên (i × 1000 / fps) ms tương đương i / fps.
            khop = pipeline.process(anh, i / fps)["keypoints"]
        if khop is not None:
            pred[i] = khop
            co_hop[i] = True

    return {
        "lop": row["label"],
        "pred17": e0.ep_tru_khong_phat_hien(pred, gt17, bbox, co_hop),
        "gt17": gt17,
        "gt17_lr": e0.doi_cho_trai_phai_than(gt17),
        "bbox": bbox,
        "detected": co_hop,
        "so_anh_cat_do_toc_do": model.so_anh_da_do - so_anh_truoc,
        "thoi_gian_infer_s": model.thoi_gian_s - infer_truoc,
        "thoi_gian_dau_cuoi_s": time.perf_counter() - bat_dau,
    }


def _them_toc_do(metrics: dict, cac_mau: list[dict]) -> None:
    # FPS suy luận của E0 dùng số khung gốc. E1 đo số ảnh cắt hợp lệ sau khởi động.
    so_anh = sum(mau["so_anh_cat_do_toc_do"] for mau in cac_mau)
    infer_s = metrics["thoi_gian_infer_s"]
    metrics["fps_infer"] = so_anh / infer_s if infer_s > 0 else None
    metrics["ms_model_moi_anh_cat"] = 1000 * infer_s / so_anh if so_anh else None
    metrics["so_anh_cat_do_toc_do"] = so_anh
    metrics["so_goc_mae_co_gia_tri"] = int(np.isfinite(list(metrics["mae_goc_per_angle"].values())).sum())


@torch.inference_mode()
def danh_gia(
    rows: list[dict], pose_model, device: torch.device, *, detector=None, tau=None, chuan_hoa_conf=False,
) -> dict:
    """Chạy danh sách chuỗi đã chọn rồi chấm bằng metric chung với E0."""
    if not rows:
        raise ValueError("Không có chuỗi Penn test thuộc các lớp cần đánh giá.")
    bat_dau = time.perf_counter()
    model = ModelDoThoiGian(pose_model, device)
    pipeline = None
    if detector is not None:
        pipeline = PosePipeline(
            detector, model, bam_nguoi=BamNguoi(**CAU_HINH_APP), loc_khop=None, device=device, tau=tau,
            chuan_hoa_conf=chuan_hoa_conf,
        )

    cac_mau = []
    for i, row in enumerate(rows, 1):
        mau = _chay_chuoi(row, model, pipeline, tau=tau, chuan_hoa_conf=chuan_hoa_conf)
        cac_mau.append(mau)
        co_hop = mau["detected"]
        print(
            f"[{i}/{len(rows)}] {row['label']} {row['seq_id']} · {len(co_hop)} khung · "
            f"mất hộp {int((~co_hop).sum())}",
            flush=True,
        )

    tong = e0.tinh_metrics(cac_mau, can_chinh_lr_mae=True)
    theo_lop, so_chuoi_lop = e0.tong_hop_theo_lop(cac_mau, can_chinh_lr_mae=True)
    _them_toc_do(tong, cac_mau)
    for lop, metrics in theo_lop.items():
        _them_toc_do(metrics, [mau for mau in cac_mau if mau["lop"] == lop])
    return {
        "so_chuoi": len(cac_mau),
        "so_chuoi_theo_lop": so_chuoi_lop,
        "tong": tong,
        "theo_lop": theo_lop,
        "tong_thoi_gian_s": time.perf_counter() - bat_dau,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--hop", choices=("gt", "detector"), default="gt")
    ap.add_argument("--det-ckpt", type=Path)
    ap.add_argument("--tau", type=float, help="Nhiệt độ soft-argmax, mặc định dùng argmax")
    ap.add_argument("--ten", help="Tiền tố tên file kết quả")
    ap.add_argument("--app", action="store_true", help="Dùng cấu hình checkpoint và giải mã của app")
    ap.add_argument("--manifest", type=Path, default=data_root() / "manifests/penn_action.csv")
    ap.add_argument("--max-seq", type=int, help="Giới hạn số chuỗi test để chạy thử nhanh")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--out", type=Path, help="Đường dẫn JSON; --max-seq mặc định ghi riêng file smoke")
    args = ap.parse_args(argv)
    if args.app and (args.ckpt is not None or args.tau is not None):
        ap.error("--app không dùng cùng --ckpt hoặc --tau.")
    if args.tau is not None and (not math.isfinite(args.tau) or args.tau <= 0):
        ap.error("--tau phải hữu hạn và dương.")
    if args.max_seq is not None and args.max_seq <= 0:
        ap.error("--max-seq phải dương.")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("Đã chọn CUDA nhưng PyTorch không nhận GPU CUDA.")
    thiet_bi = args.device
    if thiet_bi == "auto":
        thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(thiet_bi)
    ckpt = args.ckpt or runs_dir("e1_h2_mnv3_simcc") / "best.pth"
    det_ckpt = args.det_ckpt or data_root() / DETECTOR_APP["ckpt"]
    tau = args.tau
    chuan_hoa_conf = False
    ten = args.ten or "E1_h2_local"
    sha256_mong_doi = None
    det_sha256 = None
    if args.app:
        ckpt, sha256_mong_doi = kiem_tra_checkpoint(None, POSE_APP)
        if args.hop == "detector":
            det_ckpt, det_sha256 = kiem_tra_checkpoint(args.det_ckpt, DETECTOR_APP)
        tau = POSE_APP["tau"]
        chuan_hoa_conf = POSE_APP["chuan_hoa_conf"]
        ten = args.ten or f"{POSE_APP['ten']}_app"
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)

    rows = [r for r in e0.doc_manifest_test(args.manifest) if r["label"] in e0.THU_TU_LOP]
    chon = e0.chon_chuoi_test(rows, args.max_seq)
    print(f"{args.manifest} · chọn {len(chon)}/{len(rows)} chuỗi test · {device}", flush=True)
    model, sha256 = nap_model(ckpt)
    if sha256_mong_doi is not None and sha256 != sha256_mong_doi:
        raise ValueError(f"SHA-256 của {ckpt} khác lúc kiểm tra. Mong đợi {sha256_mong_doi}, thực tế {sha256}.")
    detector = PersonDetector.load(det_ckpt, device) if args.hop == "detector" else None
    ket_qua = danh_gia(chon, model, device, detector=detector, tau=tau, chuan_hoa_conf=chuan_hoa_conf)
    ket_qua.update(
        {
            "ckpt": str(ckpt.resolve()),
            "ckpt_sha256": sha256,
            "det_ckpt": str(det_ckpt.resolve()) if detector is not None else None,
            "tau": tau,
            "chuan_hoa_conf": chuan_hoa_conf,
            "hop": args.hop,
            "thiet_bi": str(device),
            "ten_gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "so_luong_cpu_torch": torch.get_num_threads(),
            "so_luong_cpu_opencv": cv2.getNumThreads(),
            "manifest": str(args.manifest.resolve()),
            "max_seq": args.max_seq,
            "seq_ids": [r["seq_id"] for r in chon],
            "pck_chinh": "pck_lr_bat_bien",
            "pck_thr": 0.2,
            "mae_conf_min": 0.3,
            "mae_mo_ta": (
                "MAE chính dùng cách ghép của PCK bất biến theo khung. "
                "MAE thẳng dùng cùng ngưỡng độ tin cậy với E0. Giá trị null khi không có góc hợp lệ. "
                "MAE hình học bỏ ngưỡng tin cậy của model; vẫn loại điểm không hữu hạn, "
                "góc suy biến, khung mất hộp và khớp GT không có nhãn."
            ),
            "toc_do_mo_ta": (
                f"Forward model pose, batch 1, bỏ {SO_ANH_KHOI_DONG} ảnh cắt đầu tiên toàn lượt đo. "
                "Không gồm đọc ảnh, phát hiện/bám người, cắt, chuyển thiết bị và giải mã."
            ),
        }
    )
    if det_sha256 is not None:
        ket_qua["det_ckpt_sha256"] = det_sha256

    ten_json = f"{ten}_penn_{args.hop}.json"
    if args.max_seq is not None:
        ten_json = f"_{ten}_penn_{args.hop}_smoke.json"
    out = args.out or REPO_ROOT / "reports/results" / ten_json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(e0._so_json(ket_qua), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tong = ket_qua["tong"]
    print(
        f"PCK@0.2 bất biến {tong['pck_lr_bat_bien']:.4f} · thẳng {tong['pck_mean']:.4f} · "
        f"tỉ lệ mất hộp {tong['ti_le_khung_chua_phat_hien']:.4f}\nĐã ghi {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
