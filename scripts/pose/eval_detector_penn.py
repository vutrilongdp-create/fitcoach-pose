r"""Đo detector người trên ảnh tập luyện thật: tập test Penn Action (squat / push-up / jumping jack).

Penn Action có hộp người gán tay cho mỗi khung (x1, y1, x2, y2 — xem check_penn_bbox.py).
App chỉ lấy hộp điểm cao nhất (detect_best), nên ở đây đo đúng việc đó:
- ``ty_le_dung``: tỉ lệ khung mà hộp tốt nhất trùng hộp nhãn với IoU ≥ 0,5;
- ``iou_trung_binh``: IoU trung bình (khung không tìm thấy người tính IoU = 0);
- ``ty_le_khong_thay``: tỉ lệ khung không có hộp nào đạt ngưỡng 0,3 của app.

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\eval_detector_penn.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.penn_action import load_sequence  # noqa: E402
from fitcoach.paths import REPO_ROOT, data_root  # noqa: E402
from fitcoach.pose.dataset import doc_anh_unicode  # noqa: E402
from fitcoach.pose.detector import PersonDetector, _iou  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="Đo detector trên tập test Penn Action.")
    parser.add_argument("--ckpt", type=Path, default=data_root() / "models" / "detector" / "run1" / "best.pth")
    parser.add_argument("--moi", type=int, default=5, help="Lấy 1 khung mỗi N khung (khung liền nhau gần giống nhau).")
    args = parser.parse_args(argv)

    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    det = PersonDetector.load(args.ckpt, thiet_bi)
    penn = pd.read_csv(data_root() / "manifests" / "penn_action.csv")
    penn = penn[penn["official_split"] == "test"]

    dong = []
    for _, clip in penn.iterrows():
        seq = load_sequence(clip["path"].split("/")[-1])
        for t in range(0, len(seq["frames"]), args.moi):
            if not seq["bbox_valid"][t] or not np.isfinite(seq["bbox"][t]).all():
                continue
            hop = det.detect_best(doc_anh_unicode(seq["frames"][t]))
            iou = 0.0 if hop is None else float(_iou(hop, seq["bbox"][t][None])[0])
            dong.append({"lop": clip["label"], "iou": iou, "khong_thay": hop is None})
    bang = pd.DataFrame(dong)

    def tom_tat(b):
        return {"so_khung": len(b), "ty_le_dung": float((b["iou"] >= 0.5).mean()),
                "iou_trung_binh": float(b["iou"].mean()), "ty_le_khong_thay": float(b["khong_thay"].mean())}

    ket_qua = {"tong": tom_tat(bang), "theo_lop": {lop: tom_tat(b) for lop, b in bang.groupby("lop")},
               "ckpt": str(args.ckpt), "moi_n_khung": args.moi, "so_chuoi": len(penn),
               "nguong_app": det.score_thr, "iou_dung": 0.5}
    ten = args.ckpt.resolve().parent.name
    duong_dan = REPO_ROOT / "reports" / "results" / f"DET_{ten}_penn.json"
    duong_dan.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for lop, k in [("TỔNG", ket_qua["tong"]), *ket_qua["theo_lop"].items()]:
        print(f"{lop:12s} | {k['so_khung']:5d} khung | đúng (IoU≥0,5) {k['ty_le_dung']:.1%} | "
              f"IoU TB {k['iou_trung_binh']:.3f} | không thấy người {k['ty_le_khong_thay']:.1%}")
    print("Kết quả:", duong_dan)


if __name__ == "__main__":
    main()
