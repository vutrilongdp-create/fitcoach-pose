"""Tải tập con COCO-2017 person keypoints đã cắt sẵn cho train pose local (task D07).

Cách chạy (từ thư mục worktree):

    "E:\\Đại học\\kì 1 năm 5\\FitCoach_v2\\.venv\\Scripts\\python.exe" -X utf8 ^
        scripts\\data\\fetch_coco_subset.py --n-train 30000 --workers 8

Hành vi:
1. Tải ``annotations_trainval2017.zip`` (~253 MB, D01 đo Content-Length 252,907,541 byte)
   vào ``raw/coco2017_keypoints/`` nếu hai file JSON person_keypoints chưa có; trích CHỈ
   ``person_keypoints_train2017.json`` + ``person_keypoints_val2017.json``; xoá zip sau khi
   trích thành công (không giữ file nén).
2. Chọn người: ``iscrowd == 0``, ``num_keypoints >= 8``, bbox w,h ≥ 48. Train: ngẫu nhiên
   ``--n-train`` người (``random.Random(0)`` trên danh sách sắp theo ann_id — chạy lại cùng
   kết quả). Val: TẤT CẢ người thoả điều kiện của val2017.
3. Nhóm người theo ảnh; tải ảnh từng URL ``images.cocodataset.org/{train,val}2017/<file_name>``
   (ThreadPool ``--workers``, retry 3, timeout 30 s) — KHÔNG lưu ảnh gốc; mỗi người cắt bbox
   nới 1.25 chuẩn tỉ lệ 3:4 → 240×320, lưu JPEG q90 ``cache/coco_crops/{split}/<ann_id>.jpg``.
4. Ghi ``cache/coco_crops/annotations_{split}.json``: list {file, ann_id, image_id,
   file_name_goc, keypoints (17,3) toạ độ crop, bbox_goc, affine 2×3}. Chạy lại: người đã có
   crop (kích thước > 0) bị bỏ qua — chỉ tải thiếu.
5. Kiểm ổ trống ≥ 3 GB TRƯỚC khi tải; tổng tập con kiểm ≤ 1.5 GB sau khi chạy.
6. Thống kê → ``reports/data/coco_subset_stats.json`` (trong repo).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.coco_crops import affine_person, crop_person, transform_keypoints  # noqa: E402
from fitcoach.paths import data_root  # noqa: E402

URL_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
URL_ANH = "http://images.cocodataset.org/{split}2017/{file_name}"
KICH_THUOC_ZIP = 252_907_541  # D01 đo Content-Length ngày 2026-11-18
CAN_DIA_TRONG = 3_000_000_000
NGAN_SACH_TAP_CON = 1_500_000_000
SO_LAN_THU = 3
TIMEOUT = 30
CHAT_LUONG_JPEG = 90
DIEU_KIEN_NUM_KP = 8
DIEU_KIEN_BBOX = 48.0
HEADER = {"User-Agent": "FitCoach-v2-data-task/1.0 (nghien cuu)"}


def _sha256(file: Path) -> str:
    import hashlib

    m = hashlib.sha256()
    with file.open("rb") as f:
        while khoi := f.read(8 * 1024 * 1024):
            m.update(khoi)
    return m.hexdigest()


def _kiem_tra_dia() -> None:
    trong = shutil.disk_usage(data_root()).free
    if trong < CAN_DIA_TRONG:
        raise SystemExit(
            f"Ổ {data_root()} chỉ trống {trong / 1e9:.2f} GB (< {CAN_DIA_TRONG / 1e9:.0f} GB) — dừng."
        )


def _tai_stream(url: str, dest: Path, kich_thuoc_mong: int | None = None) -> None:
    """Tải url → dest theo luồng (in tiến độ mỗi 32 MB); retry lỗi mạng ≤ 3 lần."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    loi_cuoi: Exception | None = None
    for lan in range(1, SO_LAN_THU + 1):
        try:
            tong = 0
            moc = 0
            t0 = time.time()
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADER), timeout=TIMEOUT
            ) as tl, dest.open("wb") as f:
                while khoi := tl.read(1024 * 1024):
                    f.write(khoi)
                    tong += len(khoi)
                    if tong // (32 * 1024 * 1024) > moc:
                        moc = tong // (32 * 1024 * 1024)
                        toc = tong / max(time.time() - t0, 1e-9) / 1e6
                        print(f"    {dest.name}: {tong / 1e6:.0f} MB ({toc:.1f} MB/s)...", flush=True)
            break
        except urllib.error.HTTPError as loi_http:
            if loi_http.code < 500 and loi_http.code != 429:
                raise  # lỗi protocol — không retry
            loi_cuoi = loi_http
            if lan < SO_LAN_THU:
                print(f"    HTTP {loi_http.code} lần {lan} — thử lại sau {2 * lan}s", flush=True)
                time.sleep(2 * lan)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as loi:
            loi_cuoi = loi
            if lan < SO_LAN_THU:
                print(f"    lỗi mạng lần {lan} ({loi}) — thử lại sau {2 * lan}s", flush=True)
                time.sleep(2 * lan)
    else:
        raise ValueError(f"Không tải được {url} sau {SO_LAN_THU} lần: {loi_cuoi}")
    if kich_thuoc_mong is not None and dest.stat().st_size != kich_thuoc_mong:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"{dest.name}: kích thước {dest.stat().st_size if dest.exists() else 0} "
            f"!= mong đợi {kich_thuoc_mong}"
        )


def _tai_anh(url: str) -> bytes:
    """Tải một ảnh COCO → bytes; retry ≤ 3 (5xx/429/mạng), 4xx không retry."""
    loi_cuoi: Exception | None = None
    for lan in range(1, SO_LAN_THU + 1):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=HEADER), timeout=TIMEOUT
            ) as tl:
                return tl.read()
        except urllib.error.HTTPError as loi_http:
            if loi_http.code < 500 and loi_http.code != 429:
                raise ValueError(f"{url}: HTTP {loi_http.code}") from loi_http
            loi_cuoi = loi_http
            time.sleep(2 * lan)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as loi:
            loi_cuoi = loi
            time.sleep(2 * lan)
    raise ValueError(f"Không tải được {url} sau {SO_LAN_THU} lần: {loi_cuoi}")


def chuan_bi_annotation(muc_raw: Path) -> None:
    """Tải zip annotations (nếu thiếu) và trích CHỈ 2 file person_keypoints."""
    can = [
        muc_raw / "person_keypoints_train2017.json",
        muc_raw / "person_keypoints_val2017.json",
    ]
    if all(f.exists() and f.stat().st_size > 0 for f in can):
        print("[coco] hai file person_keypoints JSON đã có — bỏ qua tải annotations")
        return
    muc_raw.mkdir(parents=True, exist_ok=True)
    _kiem_tra_dia()
    zip_tam = muc_raw / "_annotations.zip"
    print(f"[coco] tải {URL_ZIP}")
    t0 = time.time()
    _tai_stream(URL_ZIP, zip_tam, kich_thuoc_mong=KICH_THUOC_ZIP)
    print(f"[coco] zip {KICH_THUOC_ZIP} byte xong ({time.time() - t0:.1f}s) — giải nén theo thành phần...")
    muon = {"annotations/person_keypoints_train2017.json", "annotations/person_keypoints_val2017.json"}
    goc_res = muc_raw.resolve()
    with zipfile.ZipFile(zip_tam) as z:
        for thanh_vien in z.infolist():
            if thanh_vien.filename not in muon:
                continue
            dich = (muc_raw / Path(thanh_vien.filename).name).resolve()
            if not dich.is_relative_to(goc_res):
                raise ValueError(f"Zip có đường dẫn đáng ngờ: {thanh_vien.filename}")
            dich.parent.mkdir(parents=True, exist_ok=True)
            with z.open(thanh_vien) as nguon, dich.open("wb") as f:
                shutil.copyfileobj(nguon, f, 1024 * 1024)
            print(f"    trích {dich.name}: {dich.stat().st_size / 1e6:.1f} MB")
    thieu = [f.name for f in can if not f.exists() or f.stat().st_size == 0]
    if thieu:
        raise SystemExit(f"[coco] sau khi trích thiếu: {thieu}")
    zip_tam.unlink()  # xoá zip sau khi trích thành công
    print("[coco] đã xoá file zip nén")


def chon_nguoi(file_json: Path, n_train: int, split: str) -> list[dict]:
    """Đọc person_keypoints JSON → (danh_sách_người_chọn, map image_id → thông tin ảnh)."""
    print(f"[coco] đọc {file_json.name} ...")
    with file_json.open("r", encoding="utf-8") as f:
        du_lieu = json.load(f)
    cac_anh = {a["id"]: a for a in du_lieu["images"]}
    ung_cu = [
        a
        for a in du_lieu["annotations"]
        if a["iscrowd"] == 0
        and a.get("num_keypoints", 0) >= DIEU_KIEN_NUM_KP
        and a["bbox"][2] >= DIEU_KIEN_BBOX
        and a["bbox"][3] >= DIEU_KIEN_BBOX
    ]
    print(
        f"[coco] {split}: {len(du_lieu['annotations'])} person annotation → "
        f"{len(ung_cu)} thoả điều kiện (iscrowd=0, num_keypoints≥{DIEU_KIEN_NUM_KP}, bbox≥{DIEU_KIEN_BBOX:.0f})"
    )
    if split == "train":
        ung_cu.sort(key=lambda a: a["id"])  # ổn định trước khi lấy mẫu
        rng = random.Random(0)
        ung_cu = rng.sample(ung_cu, min(n_train, len(ung_cu)))
        print(f"[coco] train: lấy mẫu ngẫu nhiên {len(ung_cu)} người (seed 0)")
    else:
        print(f"[coco] val: giữ tất cả {len(ung_cu)} người")
    return ung_cu, cac_anh


def tai_va_cat(
    ten_split: str,
    ung_cu: list[dict],
    cac_anh: dict[int, dict],
    muc_crops: Path,
    workers: int,
) -> tuple[list[dict], int, float]:
    """Tải ảnh + cắt cho một split. Trả (records, so_anh_tai, thoi_gian_giay)."""
    muc_crops.mkdir(parents=True, exist_ok=True)
    # nhóm người theo ảnh; bỏ qua người đã có crop (chạy lại được)
    theo_anh: dict[int, list[dict]] = {}
    bo_qua = 0
    for a in ung_cu:
        file_crop = muc_crops / f"{a['id']}.jpg"
        if file_crop.exists() and file_crop.stat().st_size > 0:
            bo_qua += 1
            continue
        theo_anh.setdefault(a["image_id"], []).append(a)
    tong_viec = len(theo_anh)
    print(f"[coco] {ten_split}: {len(ung_cu)} người ({bo_qua} đã có crop — bỏ qua), {tong_viec} ảnh cần tải")
    if tong_viec == 0:
        return [], 0, 0.0

    thoi_gian = 0.0
    so_anh_da_tai = 0
    loi: list[str] = []
    records: list[dict] = []

    def mot_anh(viec: tuple[int, list[dict]]):
        img_id, cac_nguoi = viec
        file_name = cac_anh[img_id]["file_name"]
        url = URL_ANH.format(split=ten_split, file_name=file_name)
        du_lieu_anh = _tai_anh(url)
        img = cv2.imdecode(np.frombuffer(du_lieu_anh, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"decode lỗi: {url}")
        ra = []
        for a in cac_nguoi:
            kps_goc = np.asarray(a["keypoints"], dtype=np.float64).reshape(17, 3)
            crop, affine = crop_person(img, a["bbox"])
            kps_crop = transform_keypoints(kps_goc, affine)
            file_crop = muc_crops / f"{a['id']}.jpg"
            ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), CHAT_LUONG_JPEG])
            if not ok:
                raise ValueError(f"encode JPEG lỗi: {file_crop.name}")
            buf.tofile(file_crop)
            ra.append(
                {
                    "file": f"{ten_split}/{a['id']}.jpg",
                    "ann_id": int(a["id"]),
                    "image_id": int(img_id),
                    "file_name_goc": file_name,
                    "keypoints": [[float(x), float(y), float(v)] for x, y, v in kps_crop],
                    "bbox_goc": [float(v) for v in a["bbox"][:4]],
                    "affine": [[float(v) for v in hang] for hang in affine],
                }
            )
        return ra

    t0 = time.time()
    viec_list = sorted(theo_anh.items())  # thứ tự ổn định
    with ThreadPoolExecutor(max_workers=workers) as bo_thi:
        cac_viec = [bo_thi.submit(mot_anh, v) for v in viec_list]
        for i, viec in enumerate(as_completed(cac_viec), 1):
            try:
                records.extend(viec.result())
                so_anh_da_tai += 1
            except ValueError as e:
                loi.append(str(e))
                print(f"  LỖI: {e}", flush=True)
            if i % 200 == 0 or i == tong_viec:
                toc = i / max(time.time() - t0, 1e-9)
                print(f"  {ten_split}: {i}/{tong_viec} ảnh ({toc:.1f} ảnh/s)", flush=True)
    thoi_gian = time.time() - t0
    if loi:
        raise SystemExit(f"[coco] {len(loi)} ảnh lỗi, ví dụ: {loi[:3]}")
    print(f"[coco] {ten_split}: xong {so_anh_da_tai} ảnh / {len(records)} người trong {thoi_gian:.1f}s")
    return records, so_anh_da_tai, thoi_gian


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    bo_doc.add_argument("--n-train", type=int, default=30000, help="số người train lấy mẫu (seed 0)")
    bo_doc.add_argument("--workers", type=int, default=8, help="số luồng tải ảnh song song")
    bo_doc.add_argument(
        "--out", default=None, help="thư mục cache đích (mặc định FITCOACH_DATA/cache/coco_crops)"
    )
    lua_chon = bo_doc.parse_args(argv)

    goc = Path(lua_chon.out) if lua_chon.out else data_root() / "cache" / "coco_crops"
    muc_raw = data_root() / "raw" / "coco2017_keypoints"

    _kiem_tra_dia()
    thoi_gian_zip = 0.0
    t0 = time.time()
    chuan_bi_annotation(muc_raw)
    thoi_gian_zip = time.time() - t0

    ung_cu_train, anh_train = chon_nguoi(muc_raw / "person_keypoints_train2017.json", lua_chon.n_train, "train")
    ung_cu_val, anh_val = chon_nguoi(muc_raw / "person_keypoints_val2017.json", 0, "val")

    rec_train, anh_tai_train, t_train = tai_va_cat("train", ung_cu_train, anh_train, goc / "train", lua_chon.workers)
    rec_val, anh_tai_val, t_val = tai_va_cat("val", ung_cu_val, anh_val, goc / "val", lua_chon.workers)

    # ghi annotations: gộp record cũ (file) + record mới (lượt này) + DỰNG LẠI record
    # của người đã có crop nhưng chưa có record (lượt bị ngắt giữa chừng — affine chỉ
    # phụ thuộc bbox nên dựng lại chính xác mà không cần tải lại ảnh)
    for ten_split, ung_cu, rec_moi, anh_map in (
        ("train", ung_cu_train, rec_train, anh_train),
        ("val", ung_cu_val, rec_val, anh_val),
    ):
        file_json = goc / f"annotations_{ten_split}.json"
        cu: dict[int, dict] = {}
        if file_json.exists():
            for r in json.loads(file_json.read_text(encoding="utf-8")):
                cu[r["ann_id"]] = r
        for r in rec_moi:
            cu[r["ann_id"]] = r
        der_lai = 0
        for a in ung_cu:
            if a["id"] in cu:
                continue
            file_crop = goc / ten_split / f"{a['id']}.jpg"
            if not (file_crop.exists() and file_crop.stat().st_size > 0):
                continue  # crop chưa thật sự có — không ghi record "ma"
            kps_goc = np.asarray(a["keypoints"], dtype=np.float64).reshape(17, 3)
            affine = affine_person(a["bbox"])
            kps_crop = transform_keypoints(kps_goc, affine)
            cu[a["id"]] = {
                "file": f"{ten_split}/{a['id']}.jpg",
                "ann_id": int(a["id"]),
                "image_id": int(a["image_id"]),
                "file_name_goc": anh_map[a["image_id"]]["file_name"],
                "keypoints": [[float(x), float(y), float(v)] for x, y, v in kps_crop],
                "bbox_goc": [float(v) for v in a["bbox"][:4]],
                "affine": [[float(v) for v in hang] for hang in affine],
            }
            der_lai += 1
        ket_qua = [cu[a["id"]] for a in ung_cu if a["id"] in cu]
        file_json.write_text(json.dumps(ket_qua, ensure_ascii=False), encoding="utf-8")
        print(f"[coco] ghi {file_json.name}: {len(ket_qua)} người (dựng lại record của {der_lai} người có crop sẵn)")

    # thống kê (đếm từ annotations file ĐỌC LẠI sau ghi)
    dung_luong = sum(p.stat().st_size for p in goc.rglob("*") if p.is_file())
    from fitcoach.data.coco_crops import load_annotations

    rec_train_lai = load_annotations("train", goc)
    rec_val_lai = load_annotations("val", goc)
    so_anh_train = len({r["image_id"] for r in rec_train_lai})
    so_anh_val = len({r["image_id"] for r in rec_val_lai})
    vuot = dung_luong > NGAN_SACH_TAP_CON
    stats = {
        "ngay_chay": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train_yeu_cau": lua_chon.n_train,
        "so_nguoi_train": len(rec_train_lai),
        "so_nguoi_val": len(rec_val_lai),
        "so_anh_tai_train": so_anh_train,
        "so_anh_tai_val": so_anh_val,
        "so_anh_da_tai_lan_nay": anh_tai_train + anh_tai_val,
        "dung_luong_byte": dung_luong,
        "dung_luong_vuot_ngan_sach": vuot,
        "thoi_gian_zip_giay": round(thoi_gian_zip, 3),
        "thoi_gian_tai_anh_giay": round(t_train + t_val, 3),
        "file_annotations": {
            "train": str(goc / "annotations_train.json"),
            "val": str(goc / "annotations_val.json"),
        },
        "ghi_chu": "sinh boi scripts/data/fetch_coco_subset.py; dung luong = annotations + crops",
    }
    file_stats = Path(__file__).resolve().parents[2] / "reports" / "data" / "coco_subset_stats.json"
    file_stats.parent.mkdir(parents=True, exist_ok=True)
    file_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stats] train {stats['so_nguoi_train']} người / {so_anh_train} ảnh | "
        f"val {stats['so_nguoi_val']} người / {so_anh_val} ảnh | "
        f"dung_luong {dung_luong / 1e9:.3f} GB (≤1.5 GB: {not vuot}) → {file_stats}"
    )
    if vuot:
        print("[stats] CẢNH BÁO: tập con vượt ngân sách 1.5 GB — giảm --n-train và xoá bớt crop!")
    print("FETCH COCO SUBSET HOAN TAT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
