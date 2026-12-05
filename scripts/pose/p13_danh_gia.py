"""Đo P13 trên Penn với một lượt suy luận cho mọi cách giải mã của mỗi model.

Chốt test bằng JSON có mục "ckpt". Mỗi tên checkpoint có "giai_ma"
(ví dụ ["argmax", "soft_0.5"]) và "sha256" hoặc "path" (nếu chưa train seed).
Các trường này có sẵn trong JSON val để leader chép lựa chọn đã chốt.
Ưu tiên SHA-256 vì chỉ kiểm tra path sẽ không phát hiện tệp bị thay thế.
Mặc định test đo các cách đã chốt riêng cho từng checkpoint.
Dùng --tau "" nếu chỉ muốn yêu cầu argmax cho mọi checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import numpy as np
import torch

from fitcoach.paths import REPO_ROOT, data_root
from fitcoach.pose.dataset import doc_anh_unicode
from fitcoach.pose.penn_train import P13_PENN_VAL_SPLIT, doc_manifest_penn, ghi_hoac_doc_chia
from fitcoach.pose.train import _ghi_json_nguyen_tu
from fitcoach.pose.transforms import affine_points

sys.path.insert(0, str(REPO_ROOT))
from scripts.pose import chan_doan_pushup as cd
from scripts.pose import eval_mediapipe_penn as e0
from scripts.pose.eval_penn import nap_model


KET_QUA = REPO_ROOT / "reports/results"
P13_TEST = KET_QUA / "P13_tinh_chinh_2x2.json"
MOC_E1 = KET_QUA / "E1_chan_doan_pushup.json"
CAC_LOP = e0.THU_TU_LOP
GOC_NHOM = "mae_goc_hinh_hoc_nhom"


def doc_tau(gia_tri):
    try:
        cac_tau = tuple(dict.fromkeys(float(t.strip()) for t in gia_tri.split(","))) if gia_tri else ()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--tau cần các số cách nhau bằng dấu phẩy.") from exc
    if any(not math.isfinite(tau) or tau <= 0 for tau in cac_tau):
        raise argparse.ArgumentTypeError("Mỗi tau phải hữu hạn và dương.")
    return cac_tau


def ten_giai_ma(cac_tau):
    return ("argmax", *(f"soft_{tau}" for tau in cac_tau))


def doc_ckpt(cac_tham_so):
    ckpt = {}
    for tham_so in cac_tham_so:
        ten, _, duong = tham_so.partition("=")
        ten, duong = ten.strip(), duong.strip()
        if not ten or not duong:
            raise ValueError("--ckpt cần dạng TEN=duong_dan.")
        if ten in ckpt:
            raise ValueError(f"Tên checkpoint bị lặp: {ten}.")
        ckpt[ten] = Path(duong)
    return ckpt


def tau_tu_giai_ma(cac_giai_ma):
    cac_tau = []
    for ten in cac_giai_ma:
        if ten == "argmax":
            continue
        try:
            tau = float(ten.removeprefix("soft_"))
        except ValueError as exc:
            raise ValueError(f"Cách giải mã không hợp lệ: {ten}.") from exc
        if not math.isfinite(tau) or tau <= 0 or f"soft_{tau}" != ten:
            raise ValueError(f"Cách giải mã không hợp lệ: {ten}.")
        cac_tau.append(tau)
    return tuple(cac_tau)


def doc_chot(path, cac_ckpt, cac_giai_ma=None):
    """Kiểm tra các lựa chọn trước khi mở checkpoint và tập test."""
    chot = json.loads(path.read_text(encoding="utf-8-sig"))
    ckpt_da_chot = chot.get("ckpt") if isinstance(chot, dict) else None
    if not isinstance(ckpt_da_chot, dict):
        raise ValueError("File --chot thiếu mục ckpt (đối tượng theo tên checkpoint).")
    for ten, duong_ckpt in cac_ckpt.items():
        ban_chot = ckpt_da_chot.get(ten)
        if not isinstance(ban_chot, dict):
            raise ValueError(f"Checkpoint {ten} chưa có trong file --chot.")
        giai_ma = ban_chot.get("giai_ma")
        if not isinstance(giai_ma, list) or not giai_ma or any(not isinstance(gm, str) for gm in giai_ma):
            raise ValueError(f"Checkpoint {ten} cần danh sách giai_ma trong file --chot.")
        tau_tu_giai_ma(giai_ma)
        thieu = [gm for gm in (cac_giai_ma or ()) if gm not in giai_ma]
        if thieu:
            raise ValueError(f"Checkpoint {ten} chưa chốt cách giải mã {', '.join(thieu)}.")
        sha256 = ban_chot.get("sha256")
        if sha256 is not None:
            if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
                raise ValueError(f"Checkpoint {ten} có SHA-256 không hợp lệ trong file --chot.")
        else:
            duong_chot = ban_chot.get("path")
            if not isinstance(duong_chot, str) or not duong_chot.strip():
                raise ValueError(f"Checkpoint {ten} cần SHA-256 hoặc path trong file --chot.")
            if Path(duong_chot).resolve() != duong_ckpt.resolve():
                raise ValueError(f"Đường dẫn checkpoint {ten} không khớp file --chot.")
    return chot


def chon_val(manifest, cac_lop, max_seq):
    rows = doc_manifest_penn(manifest)
    val = set(ghi_hoac_doc_chia(P13_PENN_VAL_SPLIT, rows)["val"])
    return [
        row
        for lop in cac_lop
        for row in sorted(
            (r for r in rows if r["label"] == lop and r["seq_id"] in val),
            key=lambda r: r["seq_id"],
        )[:max_seq]
    ]


@torch.inference_mode()
def chay_chuoi(chuoi, model, device, cac_tau):
    """Giữ cách cắt gốc của P08D để so thay đổi từ train và giải mã."""
    detected = chuoi["co_hop"]
    du_doan = {
        ten: np.zeros((len(detected), 17, 3), dtype=np.float64)
        for ten in ten_giai_ma(cac_tau)
    }
    for i in np.flatnonzero(detected):
        anh = doc_anh_unicode(chuoi["frames"][i])
        anh_cat, _, nghich = cd.cat_bien_the(anh, chuoi["bbox"][i], model.input_size, 1.25, 0.0)
        logits = model(anh_cat.unsqueeze(0).to(device))
        for ten, diem in model.decode_nhieu(logits, cac_tau).items():
            pred = diem[0]
            du_doan[ten][i, :, :2] = affine_points(pred[:, :2], nghich)
            du_doan[ten][i, :, 2] = pred[:, 2]
    return {ten: cd.mau_cham(chuoi, pred, detected) for ten, pred in du_doan.items()}


def danh_gia_model(model, rows, cac_lop, device, cac_giai_ma):
    cac_tau = tau_tu_giai_ma(cac_giai_ma)
    model.to(device).eval()
    cac_mau = {ten: {lop: [] for lop in cac_lop} for ten in cac_giai_ma}
    for row in rows:
        chuoi = cd.doc_chuoi(row)
        du_doan = chay_chuoi(chuoi, model, device, cac_tau)
        for ten in cac_giai_ma:
            cac_mau[ten][row["label"]].append(du_doan[ten])
    model.cpu()

    return {
        ten: {
            lop: {
                **cd.diem_bien_the(mau),
                cd.G1: cd.do_theo_nhom(mau, cd.nhom_nghieng_gt, cd.CAC_NHOM_NGHIENG),
                cd.BIAS: cd.do_bias(mau),
                cd.G6: cd.do_doan_ngan(mau),
            }
            for lop, mau in theo_lop.items()
        }
        for ten, theo_lop in cac_mau.items()
    }


def kiem_tra_moc_e1(e1, tham_chieu, sha256, seq_ids_theo_lop):
    dung_sai = 0.01
    theo_lop = {}
    for lop in CAC_LOP:
        cu = tham_chieu["E1"]["theo_lop"].get(lop, {}).get("goc", {}).get(cd.GOC_MAE)
        moi = e1[lop][cd.GOC_MAE]
        chenh = float(moi - cu) if cu is not None and np.isfinite(cu) and np.isfinite(moi) else None
        khop_seq = sorted(tham_chieu["seq_ids_theo_lop"].get(lop, [])) == sorted(seq_ids_theo_lop[lop])
        theo_lop[lop] = {
            "khop": khop_seq and chenh is not None and abs(chenh) <= dung_sai,
            "khop_seq_ids": khop_seq, "mae_tham_chieu": cu, "mae_p13": moi, "chenh_lech_do": chenh,
        }
    khop_sha = sha256 == tham_chieu["ckpt_sha256"]
    khop = khop_sha and all(so["khop"] for so in theo_lop.values())
    if not khop:
        print(f"\n*** CẢNH BÁO: E1 argmax lệch đối chiếu {MOC_E1.name} ***", flush=True)
        for lop, so in theo_lop.items():
            print(f"{lop}: ΔMAE {cd.so_in(so['chenh_lech_do'], 4)}°, chuỗi khớp: {so['khop_seq_ids']}")
        print(f"SHA-256 checkpoint khớp: {khop_sha}", flush=True)
    return {
        "tep": str(MOC_E1), "khop": khop, "khop_sha256": khop_sha,
        "dung_sai_mae_do": dung_sai, "theo_lop": theo_lop,
    }


def thong_ke_seed(gia_tri):
    """Mỗi seed có một phiếu; vài nhóm nghiêng có thể thiếu giá trị đo."""
    x = np.asarray(gia_tri, dtype=np.float64)
    x = x[np.isfinite(x)]
    return {
        "so_seed": len(x),
        "trung_binh": float(x.mean()) if len(x) else None,
        "do_lech_chuan": float(x.std(ddof=1)) if len(x) > 1 else None,
    }


def tom_tat_seed(cac_so):
    return {
        **{k: thong_ke_seed([so[k] for so in cac_so]) for k in (cd.GOC_MAE, cd.PCK_LR)},
        **{
            k: {goc: thong_ke_seed([so[k][goc] for so in cac_so]) for goc in cac_so[0][k]}
            for k in (GOC_NHOM, cd.GOC_RIENG)
        },
        cd.G1: {
            nhom: thong_ke_seed([so[cd.G1][nhom][cd.GOC_MAE] for so in cac_so])
            for nhom in cd.CAC_NHOM_NGHIENG
        },
    }


def tong_hop_seed(ket_qua, cac_lop):
    nhom_seed = {}
    for ten in ket_qua:
        khop = re.fullmatch(r"(N[0-3])_s(0|[1-9][0-9]*)", ten)
        if khop:
            nhanh, seed = khop.groups()
            nhom_seed.setdefault(nhanh, []).append((int(seed), ten))
    theo_nhanh = {}
    for nhanh, cap in sorted(nhom_seed.items()):
        if len(cap) < 2:
            continue
        # Chỉ so những cách giải mã có số liệu ở tất cả seed của nhánh.
        chung = set.intersection(*(set(ket_qua[ten]) for _, ten in cap))
        theo_nhanh[nhanh] = {
            "seeds": sorted(seed for seed, _ in cap),
            "theo_giai_ma": {
                giai_ma: {
                    lop: tom_tat_seed([ket_qua[ten][giai_ma][lop] for _, ten in cap])
                    for lop in cac_lop
                }
                for giai_ma in sorted(chung)
            },
        }
    return theo_nhanh


def in_bang(ket_qua, cac_lop):
    print("\nMAE góc (°)")
    tieu_de = [*cac_lop, "push-up [60,90]"] if "pushup" in cac_lop else cac_lop
    print(f"{'Checkpoint':<20} {'Giải mã':<16}" + "".join(f"{lop:>18}" for lop in tieu_de))
    for ten, cac_giai_ma in ket_qua.items():
        for giai_ma, theo_lop in cac_giai_ma.items():
            so = [theo_lop[lop][cd.GOC_MAE] for lop in cac_lop]
            if "pushup" in cac_lop:
                so.append(theo_lop["pushup"][cd.G1]["[60,90]"][cd.GOC_MAE])
            print(f"{ten:<20} {giai_ma:<16}" + "".join(f"{cd.so_in(x):>18}" for x in so))


@contextmanager
def giu_cho_test(out):
    """Giữ một chỗ cho lượt test để hai lệnh không cùng mở dữ liệu."""
    khoa = out.with_suffix(".lock")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        khoa.touch(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Đã có khóa test tại {khoa}.") from exc
    try:
        if out.exists():
            raise FileExistsError(f"Kết quả test đã tồn tại tại {out}.")
        yield
    finally:
        khoa.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tap", choices=("val", "test"), required=True)
    ap.add_argument("--ckpt", action="append", required=True, metavar="TEN=DUONG_DAN")
    ap.add_argument("--tau", type=doc_tau, help="Val mặc định 0.25,0.5,1.0; test mặc định theo file chốt")
    ap.add_argument("--lop", default=",".join(CAC_LOP), help="Các lớp Penn, cách nhau bằng dấu phẩy")
    ap.add_argument("--max-seq", type=int, help="Số chuỗi val tối đa mỗi lớp khi chạy thử")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--chot", type=Path, help="File JSON chốt checkpoint và cách giải mã cho test")
    args = ap.parse_args(argv)
    cac_lop = tuple(dict.fromkeys(lop.strip() for lop in args.lop.split(",")))
    if not cac_lop or set(cac_lop) - set(CAC_LOP):
        ap.error(f"--lop cần một hoặc nhiều lớp trong {', '.join(CAC_LOP)}.")
    if args.max_seq is not None and args.max_seq <= 0:
        ap.error("--max-seq phải dương.")

    khoa = ExitStack()
    try:
        cac_ckpt = doc_ckpt(args.ckpt)
        chot = None
        out = args.out or KET_QUA / "P13_val.json"
        cac_tau = args.tau if args.tau is not None else (0.25, 0.5, 1.0)
        yeu_cau = ten_giai_ma(cac_tau)
        if args.tap == "test":
            if args.chot is None:
                raise ValueError("--tap test bắt buộc có --chot.")
            yeu_cau = None if args.tau is None else yeu_cau
            chot = doc_chot(args.chot, cac_ckpt, yeu_cau)
            if "E1" not in cac_ckpt:
                raise ValueError("--tap test cần checkpoint tên E1 để đối chiếu argmax.")
            if "argmax" not in chot["ckpt"]["E1"]["giai_ma"]:
                raise ValueError("File --chot cần cách giải mã argmax của E1 để đối chiếu.")
            if set(cac_lop) != set(CAC_LOP) or args.max_seq is not None:
                raise ValueError("Test phải đo cả ba lớp và không dùng --max-seq.")
            if args.out is not None and args.out.resolve() != P13_TEST.resolve():
                raise ValueError(f"Test chỉ ghi kết quả chính thức vào {P13_TEST}.")
            out = P13_TEST
            if out.exists():
                raise FileExistsError(f"Kết quả test đã tồn tại tại {out}.")
            tham_chieu = json.loads(MOC_E1.read_text(encoding="utf-8"))
        elif out.resolve() == P13_TEST.resolve():
            raise ValueError("--out của val trùng đường dẫn kết quả test.")
        # Đặt trước lần gọi CUDA đầu tiên để nhân ma trận có tính tất định.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Đã chọn CUDA nhưng PyTorch không nhận GPU CUDA.")
        device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        )
        torch.set_num_threads(min(torch.get_num_threads(), 6))
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True, warn_only=True)
        bat_dau = time.perf_counter()
        cac_model, thong_tin_ckpt = {}, {}

        # Chỉ mở dữ liệu test khi tất cả checkpoint khớp lựa chọn đã chốt.
        for ten, path in cac_ckpt.items():
            model, sha256 = nap_model(path)
            ban_chot = chot["ckpt"][ten] if chot is not None else {}
            sha256_chot = ban_chot.get("sha256")
            if sha256_chot is not None and sha256 != sha256_chot.lower():
                raise ValueError(f"SHA-256 của {ten} không khớp file --chot.")
            if model.loai_head != "simcc":
                raise ValueError(f"Checkpoint {ten} cần head SimCC để chạy P13.")
            cac_model[ten] = model
            giai_ma = yeu_cau if yeu_cau is not None else tuple(dict.fromkeys(ban_chot["giai_ma"]))
            thong_tin_ckpt[ten] = {"path": str(path.resolve()), "sha256": sha256, "giai_ma": giai_ma}

        manifest = data_root() / "manifests/penn_action.csv"
        if args.tap == "test":
            khoa.enter_context(giu_cho_test(out))
        rows = (cd.chon_rows(manifest, cac_lop, max_seq=None) if args.tap == "test"
                else chon_val(manifest, cac_lop, args.max_seq))
        seq_ids = {lop: [r["seq_id"] for r in rows if r["label"] == lop] for lop in cac_lop}
        if not all(seq_ids.values()):
            raise ValueError(f"Thiếu chuỗi Penn {args.tap} cho ít nhất một lớp đã chọn.")
        print(f"Penn {args.tap} · {len(rows)} chuỗi · {device}", flush=True)
        ket_qua = {}
        for ten, model in cac_model.items():
            print(f"Đang đánh giá {ten}", flush=True)
            ket_qua[ten] = danh_gia_model(model, rows, cac_lop, device, thong_tin_ckpt[ten]["giai_ma"])

        bao_cao = {
            "tap": args.tap, "bien_the": "goc", "manifest": str(manifest.resolve()),
            "penn_val_split": str(P13_PENN_VAL_SPLIT) if args.tap == "val" else None,
            "seq_ids_theo_lop": seq_ids, "max_seq_moi_lop": args.max_seq,
            "thiet_bi": str(device), "so_luong_cpu_torch": torch.get_num_threads(),
            "so_luong_cpu_opencv": cv2.getNumThreads(), "ckpt": thong_tin_ckpt,
            "ket_qua": ket_qua, "thoi_gian_chay_s": time.perf_counter() - bat_dau,
        }
        theo_nhanh = tong_hop_seed(ket_qua, cac_lop)
        if theo_nhanh:
            bao_cao["theo_nhanh"] = theo_nhanh
        if chot is not None:
            bao_cao["chot_tren_val"] = chot
            bao_cao["kiem_tra_cheo_e1"] = kiem_tra_moc_e1(
                ket_qua["E1"]["argmax"], tham_chieu, thong_tin_ckpt["E1"]["sha256"], seq_ids,
            )

        in_bang(ket_qua, cac_lop)
        out.parent.mkdir(parents=True, exist_ok=True)
        _ghi_json_nguyen_tu(out, e0._so_json(bao_cao))
        print(f"Đã ghi {out}", flush=True)
    except (OSError, ValueError, RuntimeError) as exc:
        ap.exit(2, f"Lỗi đánh giá P13: {exc}\n")
    finally:
        khoa.close()


if __name__ == "__main__":
    main()
