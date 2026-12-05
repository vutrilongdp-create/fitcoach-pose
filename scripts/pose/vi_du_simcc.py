r"""Minh hoạ SimCC bằng số thật: phân bố x/y của một khớp trên một chuỗi Penn test (cho bài học 06).

Cách chạy
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\vi_du_simcc.py

Mặc định: checkpoint E1, chuỗi push-up đầu tiên của Penn test, khuỷu phải (COCO 8). Chọn khung có sai số nhỏ
nhất và lớn nhất (chỉ khung có nhãn khớp đó), in số và vẽ ảnh cắt + softmax hai trục.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from fitcoach.paths import REPO_ROOT, data_root
from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.keypoints import COCO17
from fitcoach.pose.tracker import cat_nguoi
from fitcoach.pose.transforms import affine_points, bbox_to_center_scale, get_affine

if __package__:
    from . import eval_mediapipe_penn as e0
    from . import eval_penn as ep
else:
    import eval_mediapipe_penn as e0
    import eval_penn as ep


def softmax(v: np.ndarray) -> np.ndarray:
    v = v - v.max()  # trừ max để exp không tràn số
    e = np.exp(v)
    return e / e.sum()


@torch.inference_mode()
def phan_bo_moi_khung(model, gt: dict, khop: int) -> list[dict]:
    """Mỗi khung: softmax hai trục của một khớp, điểm nhãn và điểm dự đoán trong hệ ảnh cắt."""
    ket_qua = []
    for i, duong in enumerate(gt["frames"][: len(gt["gt17"])]):
        hop = gt["bbox"][i]
        if not np.isfinite(hop).all() or (hop[2:] <= hop[:2]).any():
            continue
        anh_cat, _ = cat_nguoi(doc_anh_unicode(duong), hop)
        dau_ra = model(anh_cat.unsqueeze(0))
        px = softmax(dau_ra["x_logits"][0, khop].numpy())
        py = softmax(dau_ra["y_logits"][0, khop].numpy())
        # Affine thuận (ảnh gốc → ảnh cắt) để đặt nhãn vào cùng hệ với dự đoán.
        tam, ty_le = bbox_to_center_scale(hop, aspect=192 / 256, padding=1.25)
        thuan = get_affine(tam, ty_le, 0.0, (192, 256))
        nhan = affine_points(gt["gt17"][i, khop][None, :2], thuan)[0]
        du_doan = np.array([px.argmax(), py.argmax()]) / 2.0  # ô → pixel (split_ratio = 2)
        ket_qua.append({
            "i": i, "vis": float(gt["gt17"][i, khop, 2]), "nhan": nhan, "du_doan": du_doan,
            "sai_px": float(np.linalg.norm(du_doan - nhan)), "px": px, "py": py, "thuan": thuan,
        })
    return ket_qua


def ve(gt: dict, hai_khung: dict, ten_khop: str, seq: str, ra: Path) -> None:
    hinh = Figure(figsize=(11, 7.2), dpi=110, layout="constrained")
    FigureCanvasAgg(hinh)
    luoi = hinh.add_gridspec(2, 3, width_ratios=[1, 1.6, 1.6])
    for hang, k in enumerate(hai_khung.values()):
        anh = doc_anh_unicode(gt["frames"][k["i"]])
        cat = cv2.cvtColor(cv2.warpAffine(anh, k["thuan"].astype(np.float32), (192, 256)), cv2.COLOR_BGR2RGB)
        a = hinh.add_subplot(luoi[hang, 0])
        a.imshow(cat)
        a.plot(*k["nhan"], "o", color="lime", ms=9, mec="k", label="nhãn")
        a.plot(*k["du_doan"], "x", color="red", ms=11, mew=3, label="model")
        a.set_title(f"khung {k['i']} · sai {k['sai_px']:.0f} px", fontsize=10)
        a.axis("off")
        if hang == 0:
            a.legend(loc="lower left", fontsize=8)
        for cot, (truc, p, dung) in enumerate((("x", k["px"], k["nhan"][0]), ("y", k["py"], k["nhan"][1]))):
            b = hinh.add_subplot(luoi[hang, 1 + cot])
            b.plot(np.arange(p.size), p, color="tab:blue", lw=1.2)
            b.axvline(dung * 2, color="green", ls="--", lw=1.5, label=f"ô đúng {dung * 2:.0f}")
            b.axvline(int(p.argmax()), color="red", ls=":", lw=1.5, label=f"argmax {int(p.argmax())}")
            b.set_title(f"softmax trục {truc} ({p.size} ô) · đỉnh {p.max():.3f}", fontsize=10)
            b.set_xlabel(f"ô trục {truc} (= pixel × 2)")
            b.legend(fontsize=8)
    hinh.suptitle(f"SimCC E1 — {ten_khop}, chuỗi {seq} (hàng trên: khung tốt nhất, dưới: tệ nhất)")
    ra.parent.mkdir(parents=True, exist_ok=True)
    hinh.savefig(ra)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=data_root() / "models/pose/e1_h2/best.pth")
    ap.add_argument("--manifest", type=Path, default=data_root() / "manifests/penn_action.csv")
    ap.add_argument("--lop", default="pushup")
    ap.add_argument("--khop", type=int, default=8, help="chỉ số COCO-17 (8 = khuỷu phải)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports/hinh/simcc_vi_du_pushup.png")
    args = ap.parse_args(argv)

    model, _ = ep.nap_model(args.ckpt)
    model.eval()  # CPU là đủ: chỉ một chuỗi
    rows = [r for r in e0.doc_manifest_test(args.manifest) if r["label"] == args.lop]
    row = e0.chon_chuoi_test(rows, None)[0]
    gt = e0.gt_coco17_cho_chuoi(row)
    cac_khung = [k for k in phan_bo_moi_khung(model, gt, args.khop) if k["vis"] > 0]
    if not cac_khung:
        raise SystemExit("Chuỗi không có khung nào có nhãn cho khớp này.")
    hai_khung = {"tot": min(cac_khung, key=lambda k: k["sai_px"]),
                 "te": max(cac_khung, key=lambda k: k["sai_px"])}
    sai = [k["sai_px"] for k in cac_khung]
    print(f"Chuỗi {row['seq_id']} · {COCO17[args.khop]} · {len(cac_khung)} khung có nhãn · "
          f"sai trung vị {np.median(sai):.1f} px ảnh cắt")
    for ten, k in hai_khung.items():
        top3x = np.argsort(k["px"])[::-1][:3].tolist()
        top3y = np.argsort(k["py"])[::-1][:3].tolist()
        print(f"{ten}: khung {k['i']} · nhãn {np.round(k['nhan'], 1).tolist()} · dự đoán {k['du_doan'].tolist()} · "
              f"sai {k['sai_px']:.1f} px · đỉnh x {k['px'].max():.4f}, y {k['py'].max():.4f} · "
              f"3 ô cao nhất x {top3x}, y {top3y} · "
              f"xác suất trong ±10 ô quanh ô đúng: x {_khoi_luong(k['px'], k['nhan'][0]):.3f}, "
              f"y {_khoi_luong(k['py'], k['nhan'][1]):.3f}")
    ve(gt, hai_khung, COCO17[args.khop], row["seq_id"], args.out)
    print(f"Đã ghi {args.out}")


def _khoi_luong(p: np.ndarray, toa_do_px: float, ban_kinh: int = 10) -> float:
    """Tổng xác suất model đặt vào ±ban_kinh ô quanh ô đúng (đo "model có nghĩ tới chỗ đúng không")."""
    o = int(round(toa_do_px * 2))
    return float(p[max(0, o - ban_kinh): o + ban_kinh + 1].sum())


if __name__ == "__main__":
    main()
