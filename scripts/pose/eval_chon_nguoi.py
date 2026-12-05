r"""Chọn chính sách bám người trên một nửa Penn test, rồi báo cáo trên nửa còn lại.

Vì sao không chỉnh tham số trên Penn train? Detector run2c đã được train trên chính ảnh Penn train, nên ở đó
nó đúng ~94% (test chỉ ~83%): chỉnh tham số trên tập "dễ giả" sẽ chọn sai. Vì vậy chia các chuỗi Penn test
(theo từng lớp, cố định bằng seed) thành hai nửa rời nhau:
    - nửa "chinh": thử lưới cấu hình và chọn cấu hình tốt nhất;
    - nửa "bao_cao": chỉ dùng một lần để báo cáo số cuối.
Làm mượt hộp (One Euro) được đo riêng sau khi đã chọn người, vì nó không đổi việc chọn ai mà chỉ đổi độ
rung/trễ của hộp.

Cách chạy trong PowerShell
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\eval_chon_nguoi.py
    .\.venv\Scripts\python.exe -X utf8 scripts\pose\eval_chon_nguoi.py --lam-lai
"""

import argparse
import hashlib
import json
import os
import random
import sys
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.manifest import read_manifest  # noqa: E402
from fitcoach.data.penn_action import load_sequence  # noqa: E402
from fitcoach.paths import REPO_ROOT, cache_dir, data_root  # noqa: E402
from fitcoach.pose.dataset import doc_anh_unicode  # noqa: E402
from fitcoach.pose.detector import PersonDetector, _dien_tich, _iou  # noqa: E402


CAC_LOP = ("squat", "pushup", "jumpingjack")
DIEM_CACHE = 0.05
FPS_PENN = 30
SEED = 0
SO_LUONG_CPU = 1
MOC_GOC = {"chinh_sach": "diem_cao", "diem_min": 0.3, "giu_toi_da": 0, "muot_hop": None}
SAI_LECH_TOI_DA_DIEM_PHAN_TRAM = 0.3


def dat_moi_truong():
    """Cố định seed, số luồng và thuật toán Torch cho lần đo."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(SO_LUONG_CPU)
    cv2.setNumThreads(SO_LUONG_CPU)
    torch.use_deterministic_algorithms(True)
    thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị {thiet_bi} | {SO_LUONG_CPU} luồng CPU Torch/OpenCV | seed {SEED}", flush=True)
    return thiet_bi


def doc_clip_test(manifest):
    """Lấy các chuỗi Penn test của ba lớp."""
    clips = [clip for clip in read_manifest(manifest) if clip.official_split == "test" and clip.label in CAC_LOP]
    if {clip.label for clip in clips} != set(CAC_LOP):
        raise ValueError(f"Penn test thiếu lớp cần đo trong {manifest}.")
    return clips


def chia_hai_nua(seq_ids, lop):
    """Chia chỉ số chuỗi thành nửa 'chinh' và nửa 'bao_cao'; mỗi lớp chia đôi, cố định bằng SEED."""
    rng = np.random.default_rng(SEED)
    chinh, bao_cao = [], []
    for ten_lop in CAC_LOP:
        chi_so = sorted(np.flatnonzero(np.asarray(lop) == ten_lop), key=lambda i: str(seq_ids[i]))
        chi_so = [int(chi_so[i]) for i in rng.permutation(len(chi_so))]
        nua = len(chi_so) // 2
        chinh += chi_so[:nua]
        bao_cao += chi_so[nua:]
    assert not set(chinh) & set(bao_cao)
    return sorted(chinh), sorted(bao_cao)


def bam_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def quet_phat_hien(clips, split, ckpt, thiet_bi):
    """Đọc từng khung, xếp hộp biến độ dài thành một mảng cùng các mốc cắt."""
    detector = PersonDetector.load(ckpt, thiet_bi)
    detector.score_thr = DIEM_CACHE
    seq_ids, lop, dau_chuoi = [], [], [0]
    danh_sach_hop, dau_hop = [], [0]
    chi_so_khung, frame_wh = [], []
    nhan, nhan_hop_le = [], []
    for i, clip in enumerate(clips, start=1):
        seq_id = Path(clip.path).name
        seq = load_sequence(seq_id)
        if seq["official_split"] != split or seq["label"] != clip.label:
            raise ValueError(f"Nhãn chuỗi {seq_id} không khớp manifest Penn {split}.")
        if len(seq["frames"]) != clip.n_frames or len(seq["bbox"]) != clip.n_frames:
            raise ValueError(f"Số ảnh hoặc nhãn chuỗi Penn {seq_id} không khớp manifest.")
        seq_ids.append(seq_id)
        lop.append(clip.label)
        nhan.extend(seq["bbox"])
        nhan_hop_le.extend(seq["bbox_valid"] & np.isfinite(seq["bbox"]).all(axis=1))
        for so_khung, duong_dan_anh in enumerate(seq["frames"]):
            anh = doc_anh_unicode(duong_dan_anh)
            hop = detector.detect(anh)
            danh_sach_hop.append(hop)
            dau_hop.append(dau_hop[-1] + len(hop))
            chi_so_khung.append(so_khung)
            frame_wh.append(anh.shape[:2][::-1])
        dau_chuoi.append(len(chi_so_khung))
        print(f"Phát hiện {split} [{i}/{len(clips)}] chuỗi {seq_id} ({clip.n_frames} khung)", flush=True)
    return {
        "seq_ids": np.asarray(seq_ids),
        "lop": np.asarray(lop),
        "dau_chuoi": np.asarray(dau_chuoi),
        "chi_so_khung": np.asarray(chi_so_khung),
        "frame_wh": np.asarray(frame_wh),
        "dau_hop": np.asarray(dau_hop),
        "hop": np.concatenate(danh_sach_hop),
        "nhan": np.asarray(nhan),
        "nhan_hop_le": np.asarray(nhan_hop_le),
        "thiet_bi_cache": np.asarray(thiet_bi),
    }


def lay_cache(clips, split, ckpt, dau_vet, thiet_bi, lam_lai):
    path = cache_dir("det_penn") / f"{ckpt.parent.name}_{split}.npz"
    if path.is_file() and not lam_lai:
        seq_ids = [Path(clip.path).name for clip in clips]
        lop = [clip.label for clip in clips]
        dau_chuoi = np.cumsum([0, *(clip.n_frames for clip in clips)])
        with np.load(path, allow_pickle=False) as file:
            dung_dau_vet = all(ten in file and file[ten].item() == gia_tri for ten, gia_tri in dau_vet.items())
            dung_chuoi = all(np.array_equal(file.get(ten), gia_tri) for ten, gia_tri in
                             (("seq_ids", seq_ids), ("lop", lop), ("dau_chuoi", dau_chuoi)))
            if dung_dau_vet and dung_chuoi:
                print(f"Đọc cache {split} từ {path}", flush=True)
                return {ten: file[ten] for ten in file.files}
        print(f"Cache {split} khác checkpoint, manifest, chuỗi hoặc ngưỡng phát hiện. Tạo lại.", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    cache = quet_phat_hien(clips, split, ckpt, thiet_bi)
    # Chỉ thay file đích khi đã ghi đủ để lần sau đọc được cache hoàn chỉnh.
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        tam = Path(file.name)
    try:
        np.savez_compressed(tam, **cache, **dau_vet)
        tam.replace(path)
    finally:
        tam.unlink(missing_ok=True)
    print(f"Đã ghi cache {split} tại {path}", flush=True)
    return cache


MUC_MUOT = (None, {"min_cutoff": 1.0, "beta": 0.01}, {"min_cutoff": 3.0, "beta": 0.05})


def luoi_cau_hinh():
    """Sinh lưới chọn người (chưa làm mượt) theo thứ tự cố định để xử lý hai cấu hình đồng hạng."""
    muc_alpha = (0.25, 0.5, 1.0)
    theo_chinh_sach = (
        ("diem_cao", (0.5,), (0.3,)),
        ("to_nhat", (0.5,), (0.3,)),
        ("diem_x_dien_tich", muc_alpha, (0.3,)),
        ("bam_theo", muc_alpha, (0.3, 0.5)),
    )
    for chinh_sach, cac_alpha, cac_iou in theo_chinh_sach:
        for diem, alpha, iou, giu in product((0.2, 0.3, 0.4), cac_alpha, cac_iou, (0, 5)):
            yield {
                "chinh_sach": chinh_sach,
                "diem_min": diem,
                "alpha": alpha,
                "iou_min": iou,
                "giu_toi_da": giu,
                "muot_hop": None,
            }
    # bam_theo có luật đổi sang người to hơn hẳn (thêm sau khi phân tích lỗi, xem reports/tasks/P10.md).
    for diem, alpha, iou, giu, ty_le, so_khung in product(
            (0.2, 0.3, 0.4), muc_alpha, (0.3, 0.5), (0, 5), (1.5, 2.0), (5, 15, 30)):
        yield {
            "chinh_sach": "bam_theo",
            "diem_min": diem,
            "alpha": alpha,
            "iou_min": iou,
            "giu_toi_da": giu,
            "muot_hop": None,
            "ty_le_doi": ty_le,
            "khung_doi": so_khung,
        }


def ten_cau_hinh(cau_hinh):
    """Tên nhóm để chọn một cấu hình tốt nhất cho mỗi nhóm."""
    return cau_hinh["chinh_sach"] + ("_doi" if cau_hinh.get("ty_le_doi") else "")


def iou_tung_cap(hop_a, hop_b):
    """Tính IoU giữa hai hộp ở cùng hàng, dùng cùng công thức với detector."""
    diem_dau = np.maximum(hop_a[:, :2], hop_b[:, :2])
    diem_cuoi = np.minimum(hop_a[:, 2:], hop_b[:, 2:])
    dien_tich_giao = np.maximum(0, diem_cuoi - diem_dau).prod(axis=1)
    dien_tich_hop = _dien_tich(hop_a) + _dien_tich(hop_b) - dien_tich_giao
    return np.divide(dien_tich_giao, dien_tich_hop, out=np.zeros(len(hop_a)), where=dien_tich_hop > 0)


def mo_phong_chuoi(tracker, cache, dau, cuoi):
    """Mọi khung đi qua tracker, rồi mới lọc nhãn để tính chỉ số."""
    tracker.reset()
    hop_chon = np.zeros((cuoi - dau, 4))
    co_hop = np.zeros(cuoi - dau, dtype=bool)
    dau_hop = cache["dau_hop"]
    for i in range(dau, cuoi):
        du_doan = cache["hop"][dau_hop[i]:dau_hop[i + 1]]
        t = cache["chi_so_khung"][i] / FPS_PENN
        hop = tracker.cap_nhat(du_doan, cache["frame_wh"][i], t)
        if hop is not None:
            hop_chon[i - dau] = hop
            co_hop[i - dau] = True

    nhan = cache["nhan"][dau:cuoi]
    hop_le = cache["nhan_hop_le"][dau:cuoi] & (nhan[:, 2:] > nhan[:, :2]).all(axis=1)
    iou = iou_tung_cap(hop_chon[hop_le], nhan[hop_le])
    # Chỉ so hai khung liền nhau khi cả hai đều có hộp chọn và nhãn hợp lệ.
    co_cap = hop_le & co_hop
    lien_nhau = co_cap[1:] & co_cap[:-1]
    iou_hop_truoc = iou_tung_cap(hop_chon[:-1][lien_nhau], hop_chon[1:][lien_nhau])
    iou_nhan_truoc = iou_tung_cap(nhan[:-1][lien_nhau], nhan[1:][lien_nhau])
    so_nhay = np.count_nonzero((iou_hop_truoc < 0.3) & (iou_nhan_truoc >= 0.5))
    # Độ rung: tâm hộp dịch bao nhiêu giữa hai khung liền nhau so với tâm nhãn (chia chiều cao nhãn).
    # Trừ đi chuyển động của nhãn để người thật di chuyển không bị tính là rung.
    tam = (hop_chon[:, :2] + hop_chon[:, 2:]) / 2
    tam_nhan = (nhan[:, :2] + nhan[:, 2:]) / 2
    with np.errstate(invalid="ignore"):
        cao_nhan = np.maximum(nhan[1:, 3] - nhan[1:, 1], 1.0)
        dich = np.linalg.norm(np.diff(tam, axis=0) - np.diff(tam_nhan, axis=0), axis=1) / cao_nhan
    return np.array([len(iou), np.count_nonzero(iou >= 0.5), iou.sum(),
                     np.count_nonzero(hop_le & ~co_hop), so_nhay, dich[lien_nhau].sum(), lien_nhau.sum()])


def tom_tat(dem):
    so_khung, so_dung, tong_iou, so_khong_co, so_nhay, tong_rung, so_cap = dem
    if not so_khung:
        raise ValueError("Không có khung với nhãn hợp lệ để tính chỉ số.")
    return {
        "so_khung": int(so_khung),
        "ty_le_dung": float(so_dung / so_khung),
        "iou_tb": float(tong_iou / so_khung),
        "ty_le_khong_co": float(so_khong_co / so_khung),
        "so_lan_nhay": float(1000 * so_nhay / so_khung),
        "do_rung_pt": float(100 * tong_rung / max(so_cap, 1)),
    }


def do_cau_hinh(cache, cau_hinh, cac_chuoi):
    """Chạy một cấu hình trên các chuỗi có chỉ số trong ``cac_chuoi``."""
    from fitcoach.pose.tracker import BamNguoi

    tracker = BamNguoi(**cau_hinh)
    theo_lop = {lop: np.zeros(7) for lop in CAC_LOP}
    dau_chuoi = cache["dau_chuoi"]
    for i in cac_chuoi:
        theo_lop[cache["lop"][i]] += mo_phong_chuoi(tracker, cache, dau_chuoi[i], dau_chuoi[i + 1])
    return {
        "tong": tom_tat(sum(theo_lop.values())),
        "theo_lop": {lop: tom_tat(dem) for lop, dem in theo_lop.items()},
    }


def chon_tren_nua_chinh(cache, cac_chuoi):
    luoi = list(luoi_cau_hinh())
    ket_qua, da_chon = [], {}
    for i, cau_hinh in enumerate(luoi, start=1):
        chinh_sach = ten_cau_hinh(cau_hinh)
        tong = do_cau_hinh(cache, cau_hinh, cac_chuoi)["tong"]
        hang = {"cau_hinh": cau_hinh, "tong": tong}
        ket_qua.append(hang)
        thu_hang = (tong["ty_le_dung"], -tong["so_lan_nhay"])
        if chinh_sach not in da_chon or thu_hang > da_chon[chinh_sach][0]:
            da_chon[chinh_sach] = (thu_hang, hang)
        print(f"Mô phỏng nửa chỉnh [{i}/{len(luoi)}] {chinh_sach}: đúng {tong['ty_le_dung']:.2%}", flush=True)
    tot_nhat = max(da_chon, key=lambda ten: da_chon[ten][0])
    return ket_qua, {ten: hang["cau_hinh"] for ten, (_, hang) in da_chon.items()}, tot_nhat


def doi_chieu_moc_goc(cache, file_moc):
    """Lấy từng khung thứ năm trong mỗi chuỗi, với mặt nạ nhãn của script cũ."""
    from fitcoach.pose.tracker import BamNguoi

    tracker = BamNguoi(**MOC_GOC)
    so_khung, so_dung = 0, 0
    dau_hop = cache["dau_hop"]
    dau_chuoi = cache["dau_chuoi"]
    for dau, cuoi in zip(dau_chuoi[:-1], dau_chuoi[1:]):
        tracker.reset()
        for i in range(dau, cuoi, 5):
            if not cache["nhan_hop_le"][i]:
                continue
            hop = tracker.cap_nhat(cache["hop"][dau_hop[i]:dau_hop[i + 1]], cache["frame_wh"][i],
                                  cache["chi_so_khung"][i] / FPS_PENN)
            so_khung += 1
            if hop is not None and _iou(hop, cache["nhan"][i:i + 1])[0] >= 0.5:
                so_dung += 1
    ty_le = so_dung / so_khung
    ket_qua = {"so_khung": so_khung, "ty_le_dung": ty_le, "moi_n_khung": 5, "dat": None}
    if not file_moc.is_file():
        print(f"Đối chiếu 1/5 khung test: {ty_le:.4%} ({so_khung} khung). Thiếu mốc {file_moc.name}.")
        return ket_qua

    moc = json.loads(file_moc.read_text(encoding="utf-8"))
    if moc["moi_n_khung"] != 5 or moc["nguong_app"] != MOC_GOC["diem_min"] or moc["iou_dung"] != 0.5:
        raise ValueError(f"Cấu hình trong {file_moc.name} không khớp cách lấy mốc gốc.")
    ty_le_moc = moc["tong"]["ty_le_dung"]
    so_khung_moc = moc["tong"]["so_khung"]
    sai_lech = 100 * abs(ty_le - ty_le_moc)
    dat = so_khung == so_khung_moc and sai_lech <= SAI_LECH_TOI_DA_DIEM_PHAN_TRAM
    ket_qua.update(file_moc=file_moc.name, so_khung_moc=so_khung_moc, ty_le_dung_moc=ty_le_moc,
                   sai_lech_diem_phan_tram=sai_lech, dat=dat)
    trang_thai = "đạt" if dat else "không đạt"
    print(f"Đối chiếu 1/5 khung test: {ty_le:.4%} ({so_khung} khung) | "
          f"{file_moc.name}: {ty_le_moc:.4%} ({so_khung_moc} khung) | "
          f"lệch {sai_lech:.3f} điểm phần trăm ({trang_thai}).", flush=True)
    return ket_qua


def in_bang(tieu_de, bang):
    print(f"\n{tieu_de} (nhảy: trên 1.000 khung; rung: % chiều cao người mỗi khung)")
    print(f"{'Cấu hình':24s} | {'Lớp':12s} | {'Khung':>6s} | {'Đúng':>7s} | "
          f"{'IoU TB':>6s} | {'Không hộp':>9s} | {'Nhảy':>5s} | {'Rung':>5s}")
    for ten, ket_qua in bang.items():
        for lop, dong in [("TỔNG", ket_qua["tong"]), *ket_qua["theo_lop"].items()]:
            print(f"{ten:24s} | {lop:12s} | {dong['so_khung']:6d} | {dong['ty_le_dung']:7.2%} | "
                  f"{dong['iou_tb']:6.3f} | {dong['ty_le_khong_co']:9.2%} | {dong['so_lan_nhay']:5.2f} | "
                  f"{dong['do_rung_pt']:5.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Chọn cấu hình trên nửa chỉnh của Penn test và báo cáo trên nửa còn lại.")
    parser.add_argument("--ckpt", type=Path, default=data_root() / "models" / "detector" / "run2c" / "best.pth",
                        help="Checkpoint detector. Tên run lấy từ thư mục chứa checkpoint.")
    parser.add_argument("--lam-lai", action="store_true", help="Chạy detector lại dù có cache.")
    args = parser.parse_args(argv)
    ckpt = args.ckpt.resolve()
    ten_run = ckpt.parent.name
    manifest = data_root() / "manifests" / "penn_action.csv"
    thiet_bi = dat_moi_truong()
    clips = doc_clip_test(manifest)
    dau_vet = {
        "phien_ban_cache": 1,
        "ckpt_sha256": bam_sha256(ckpt),
        "manifest_sha256": bam_sha256(manifest),
        "nguong_cache": DIEM_CACHE,
    }
    cache_test = lay_cache(clips, "test", ckpt, dau_vet, thiet_bi, args.lam_lai)
    nua_chinh, nua_bao_cao = chia_hai_nua(cache_test["seq_ids"], cache_test["lop"])
    print(f"Nửa chỉnh {len(nua_chinh)} chuỗi, nửa báo cáo {len(nua_bao_cao)} chuỗi (rời nhau).", flush=True)

    # Bước 1: chọn tham số cho từng chính sách — chỉ nhìn nửa chỉnh.
    luoi_chinh, da_chon, tot_nhat = chon_tren_nua_chinh(cache_test, nua_chinh)
    print("Cấu hình đã chọn trên nửa chỉnh:", json.dumps(da_chon, ensure_ascii=False), flush=True)
    print(f"Chính sách tốt nhất trên nửa chỉnh: {tot_nhat}", flush=True)

    # Bước 2: báo cáo trên nửa báo cáo (chạy một lần, không chọn lại).
    bang_test = {ten: do_cau_hinh(cache_test, cau_hinh, nua_bao_cao)
                 for ten, cau_hinh in {**da_chon, "moc_goc": MOC_GOC}.items()}
    in_bang("Penn test - nửa báo cáo, mọi khung", bang_test)

    # Bước 3: tác dụng của làm mượt hộp, với chính sách thắng theo quy tắc và với bam_theo (mặc định của app,
    # xem reports/tasks/P10.md). Đo trên nửa báo cáo, chỉ để mô tả, không dùng để chọn.
    bang_muot = {}
    for chinh_sach in dict.fromkeys((tot_nhat, "bam_theo")):
        for muot in MUC_MUOT:
            ten = "khong_muot" if muot is None else f"muot_{muot['min_cutoff']}_{muot['beta']}"
            bang_muot[f"{chinh_sach}+{ten}"] = do_cau_hinh(
                cache_test, {**da_chon[chinh_sach], "muot_hop": muot}, nua_bao_cao)
    in_bang("Làm mượt hộp - nửa báo cáo", bang_muot)
    thu_muc_ket_qua = REPO_ROOT / "reports" / "results"
    doi_chieu = doi_chieu_moc_goc(cache_test, thu_muc_ket_qua / f"DET_{ten_run}_penn.json")
    ket_qua = {
        "ckpt": str(ckpt),
        **dau_vet,
        "seed": SEED,
        "so_luong_cpu": SO_LUONG_CPU,
        "thiet_bi": thiet_bi,
        "thiet_bi_cache_test": cache_test["thiet_bi_cache"].item(),
        "fps_mo_phong": FPS_PENN,
        "chia_test": {"cach": f"mỗi lớp chia đôi theo chuỗi, seed {SEED}",
                      "nua_chinh": [str(cache_test["seq_ids"][i]) for i in nua_chinh],
                      "nua_bao_cao": [str(cache_test["seq_ids"][i]) for i in nua_bao_cao]},
        "luoi_nua_chinh": luoi_chinh,
        "cau_hinh_chon": da_chon,
        "chinh_sach_tot_nhat": tot_nhat,
        "cau_hinh_moc_goc": MOC_GOC,
        "test_nua_bao_cao": bang_test,
        "lam_muot_nua_bao_cao": bang_muot,
        "doi_chieu_moc_goc": doi_chieu,
    }
    file_ket_qua = thu_muc_ket_qua / f"P10_chon_nguoi_{ten_run}.json"
    file_ket_qua.write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Đã ghi kết quả tại {file_ket_qua}", flush=True)
    return int(doi_chieu["dat"] is False or (ten_run == "run2c" and doi_chieu["dat"] is None))


if __name__ == "__main__":
    raise SystemExit(main())
