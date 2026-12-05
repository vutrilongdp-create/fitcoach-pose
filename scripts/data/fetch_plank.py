"""Tải nguồn plank công khai (task D05) — Sana Pose Landmarks + Qualcomm QEVD.

Cách chạy (từ thư mục worktree):

    "E:\\Đại học\\kì 1 năm 5\\FitCoach_v2\\.venv\\Scripts\\python.exe" -X utf8 ^
        scripts\\data\\fetch_plank.py --nguon all --song-song 8

Hành vi:
- Kiểm ổ trống TRƯỚC khi tải: cần >= tổng kích thước nguồn + 1.5 GB dự trữ;
  thiếu → dừng với thông báo (không tải dở).
- File tải về kiểm kích thước + sha256 (QEVD: đối với LFS oid trả về bởi HF API;
  Sana zip: đối với kích thước 29,232,738 byte đo lần đầu 2026-11-18).
- File đã đúng sha/kích thước → bỏ qua (chạy lại an toàn, tải tiếp được); sai → tải lại.
- Lỗi HTTP (403/404...) là lỗi protocol → KHÔNG retry; lỗi mạng tạm (timeout,
  URLError) → retry tối đa 3 lần với nghỉ 2s/4s.
- Sana: zip tải về → giải nén theo thành phần (zipfile.open luồng) → xoá zip,
  không giữ file nén. QEVD: samples.json + metadata.json + 74 video mp4 (không nén).
- Xong tải: build_records + validate → manifest FITCOACH_DATA/manifests/<nguon>.csv
  → thống kê từ manifest ĐỌC LẠI → reports/data/<nguon>_stats.json (trong repo).
- Checksum/kích thước ghi ở FITCOACH_DATA/raw/<nguon>/checksums.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data import plank
from fitcoach.data.manifest import read_manifest, validate, write_manifest
from fitcoach.data.registry import load_registry
from fitcoach.paths import data_root

REPO_HF = "Voxel51/qualcomm-exercise-video-dataset-benchmark"
URL_CAY = f"https://huggingface.co/api/datasets/{REPO_HF}/tree/main/data"
URL_GIAI = f"https://huggingface.co/datasets/{REPO_HF}/resolve/main"

# Kích thước zip Sana đo bằng Content-Length HEAD ngày 2026-11-18 (khớp byte khi tải).
KICH_THUOC_ZIP_SANA = 29_232_738
# Ngân sách tải của phiếu D05: ≤ 1 GB cho nguồn plank (kiểm TRƯỚC khi tải —
# phản hồi checker: chỉ kiểm ổ trống thì không chặn được nguồn quá cỡ).
NGAN_SACH_TOI_DA = 1_000_000_000
DU_TRU_DIA = 1_500_000_000  # dự trữ giải nén/xử lý sau khi tải
GIA_DOAN = 1024 * 1024
SO_LAN_THU = 3
HEADER = {"User-Agent": "FitCoach-v2-data-task/1.0 (nghien cuu)"}  # không chứa khoá/token


def _sha256(file: Path) -> str:
    """sha256 hex của file (đọc theo khối 8 MB)."""
    m = hashlib.sha256()
    with file.open("rb") as f:
        while khoi := f.read(8 * 1024 * 1024):
            m.update(khoi)
    return m.hexdigest()


def _kiem_tra_dia(can_byte: int) -> None:
    """Ổ chứa FITCOACH_DATA phải trống >= can_byte + DU_TRU_DIA; thiếu → SystemExit."""
    trong = shutil.disk_usage(data_root()).free
    if trong < can_byte + DU_TRU_DIA:
        raise SystemExit(
            f"Ổ {data_root()} chỉ trống {trong / 1e9:.2f} GB "
            f"(cần >= {(can_byte + DU_TRU_DIA) / 1e9:.2f} GB gồm dự trữ "
            f"{DU_TRU_DIA / 1e9:.1f} GB) — dừng trước khi tải."
        )


def _goi(url: str) -> bytes:
    """Mở URL trả về bytes body (timeout 60s); HTTPError = lỗi protocol, không retry."""
    yeu_cau = urllib.request.Request(url, headers=HEADER)
    with urllib.request.urlopen(yeu_cau, timeout=60) as tra_loi:
        return tra_loi.read()


def _tai_file(
    url: str,
    dest: Path,
    kich_thuoc_mong: int | None = None,
    sha_mong: str | None = None,
    ten_hien: str | None = None,
) -> str:
    """Tải url → dest theo luồng (in tiến độ mỗi 32 MB); trả sha256 hex của file.

    Lỗi mạng tạm → retry tối đa SO_LAN_THU (nghỉ 2s, 4s). HTTPError → ném ngay.
    Kiểm kích thước (nếu kich_thuoc_mong) và sha256 (nếu sha_mong) sau khi tải;
    sai → xoá file dở và raise ValueError (chạy lại sẽ tải lại từ đầu).
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    ten = ten_hien or dest.name
    loi_cuoi: Exception | None = None
    for lan in range(1, SO_LAN_THU + 1):
        try:
            yeu_cau = urllib.request.Request(url, headers=HEADER)
            tong_doc = 0
            moc_in = 0
            with urllib.request.urlopen(yeu_cau, timeout=60) as tra_loi, dest.open("wb") as f:
                while khoi := tra_loi.read(GIA_DOAN):
                    f.write(khoi)
                    tong_doc += len(khoi)
                    if tong_doc // (32 * GIA_DOAN) > moc_in:
                        moc_in = tong_doc // (32 * GIA_DOAN)
                        print(f"    {ten}: {tong_doc / 1e6:.0f} MB...", flush=True)
            break
        except urllib.error.HTTPError as loi_http:
            if loi_http.code < 500 and loi_http.code != 429:
                raise  # lỗi protocol (403/404...) — không retry
            loi_cuoi = loi_http  # 5xx/429 là lỗi tạm phía server — retry như lỗi mạng
            if lan < SO_LAN_THU:
                print(f"    {ten}: lỗi HTTP {loi_http.code} lần {lan} — thử lại sau {2 * lan}s", flush=True)
                time.sleep(2 * lan)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as loi:
            loi_cuoi = loi
            if lan < SO_LAN_THU:
                print(f"    {ten}: lỗi mạng lần {lan} ({loi}) — thử lại sau {2 * lan}s", flush=True)
                time.sleep(2 * lan)
    else:
        raise ValueError(f"Không tải được {ten} sau {SO_LAN_THU} lần: {loi_cuoi}")

    kich_thuoc = dest.stat().st_size
    if kich_thuoc_mong is not None and kich_thuoc != kich_thuoc_mong:
        dest.unlink(missing_ok=True)
        raise ValueError(f"{ten}: kích thước {kich_thuoc} != mong đợi {kich_thuoc_mong}")
    sha = _sha256(dest)
    if sha_mong is not None and sha != sha_mong:
        dest.unlink(missing_ok=True)
        raise ValueError(f"{ten}: sha256 {sha[:12]}… != mong đợi {sha_mong[:12]}…")
    return sha


def kiem_ngan_sach_tong(kich_thuoc_theo_nguon: dict[str, int]) -> int:
    """TỔNG byte của các nguồn được chọn phải ≤ ngân sách phiếu D05 (1 GB); vượt →
    dừng TRƯỚC lượt tải đầu tiên. Kiểm MỘT lần trên TỔNG (chỉ đạo leader D05 lần 3
    mục 2: kiểm riêng từng nguồn thì 990 MB + 29 MB = 1.02 GB vẫn đi qua).
    Trả về tổng byte."""
    tong = sum(kich_thuoc_theo_nguon.values())
    if tong > NGAN_SACH_TOI_DA:
        chi_tiet = ", ".join(f"{k}={v}" for k, v in sorted(kich_thuoc_theo_nguon.items()))
        raise SystemExit(
            f"Tổng nguồn {tong} byte = {tong / 1e9:.2f} GB vượt ngân sách tải của phiếu "
            f"{NGAN_SACH_TOI_DA / 1e9:.0f} GB [{chi_tiet}] — dừng trước khi tải."
        )
    return tong


def sana_da_du(muc_raw: Path) -> bool:
    """True CHỈ khi checksums.json có danh sách thành viên zip (``_members``) và
    MỌI thành viên có mục checksum khớp (tồn tại trên đĩa + kích thước + sha256 đúng).
    Đối chiếu theo danh sách thành viên (chỉ đạo leader D05 lần 3 mục 3) — một danh
    sách checksum thiếu mục nào đó phải trả False dù các mục còn lại đúng.
    """
    file_ck = muc_raw / "checksums.json"
    if not file_ck.exists():
        return False
    try:
        du_lieu = json.loads(file_ck.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    muc = du_lieu.get(plank.NGUON_SANA) or {}
    thanh_vien = muc.get("_members")
    if not isinstance(thanh_vien, list) or not thanh_vien:
        return False  # cũ hơn quy tắc _members → coi là chưa xác nhận đủ
    for duong in thanh_vien:
        thong_tin = muc.get(duong)
        if not isinstance(thong_tin, dict):
            return False  # thiếu mục checksum của một thành viên
        file = muc_raw / duong
        if not file.is_file() or file.stat().st_size != thong_tin.get("size"):
            return False
        if _sha256(file) != thong_tin.get("sha256"):
            return False
    return True


def _ghi_checksum(muc_raw: Path, nguon: str, muc_vao: dict[str, dict]) -> None:
    """Ghi checksums.json (gộp với nội dung cũ nếu có)."""
    file_ck = muc_raw / "checksums.json"
    cu: dict = {}
    if file_ck.exists():
        cu = json.loads(file_ck.read_text(encoding="utf-8"))
    muc_nguon = cu.get(nguon, {})
    muc_nguon.update(muc_vao)
    cu[nguon] = muc_nguon
    file_ck.write_text(json.dumps(cu, ensure_ascii=False, indent=2), encoding="utf-8")


def _kiem_tra_zip_slip(zip_file: zipfile.ZipFile, goc: Path) -> None:
    """Chặn path traversal khi giải nén (thành phần thoát ra ngoài goc)."""
    goc_res = goc.resolve()
    for thanh_vien in zip_file.infolist():
        dich = (goc / thanh_vien.filename).resolve()
        if not dich.is_relative_to(goc_res):
            raise ValueError(f"Zip có đường dẫn đáng ngờ: {thanh_vien.filename}")


def tai_sana(muc_raw: Path) -> None:
    """Tải zip Sana từ Zenodo → giải nén theo thành phần → xoá zip."""
    registry = load_registry()
    url = registry[plank.NGUON_SANA].url_tai
    if not url:
        raise SystemExit("configs/datasets.yaml thiếu url_tai cho sana_pose_landmarks")
    muc_raw.mkdir(parents=True, exist_ok=True)
    zip_tam = muc_raw / "_sana.zip"

    # Chạy lại an toàn: chỉ bỏ qua khi _members + checksum khớp đầy đủ
    # (phản hồi checker: có README/CSV plank chưa đủ để bỏ qua).
    if sana_da_du(muc_raw):
        print("[sana] dữ liệu đã giải nén và checksum khớp đầy đủ — bỏ qua tải")
        return

    if zip_tam.exists() and zip_tam.stat().st_size == KICH_THUOC_ZIP_SANA:
        print(f"[sana] zip đã có đúng kích thước {KICH_THUOC_ZIP_SANA} byte — ghi checksum rồi giải nén")
        # ghi checksum zip TRƯỚC khi giải nén/xoá (phản hồi checker: bản dùng lại
        # từ lần chạy trước cũng phải có checksum trong checksums.json)
        _ghi_checksum(
            muc_raw,
            plank.NGUON_SANA,
            {"_sana.zip": {"size": KICH_THUOC_ZIP_SANA, "sha256": _sha256(zip_tam)}},
        )
    else:
        _kiem_tra_dia(KICH_THUOC_ZIP_SANA)
        print(f"[sana] tải {url}")
        t0 = time.time()
        sha = _tai_file(
            url, zip_tam, kich_thuoc_mong=KICH_THUOC_ZIP_SANA, ten_hien="_sana.zip"
        )
        print(
            f"[sana] xong {KICH_THUOC_ZIP_SANA} byte "
            f"({(time.time() - t0):.1f}s) sha256={sha[:16]}…"
        )
        _ghi_checksum(muc_raw, plank.NGUON_SANA, {"_sana.zip": {"size": KICH_THUOC_ZIP_SANA, "sha256": sha}})

    print("[sana] giải nén theo thành phần...")
    with zipfile.ZipFile(zip_tam) as zip_file:
        _kiem_tra_zip_slip(zip_file, muc_raw)
        checksums: dict[str, dict] = {}
        for thanh_vien in zip_file.infolist():
            if thanh_vien.is_dir():
                continue
            dich = muc_raw / thanh_vien.filename
            dich.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(thanh_vien) as nguon, dich.open("wb") as f:
                shutil.copyfileobj(nguon, f, GIA_DOAN)
            checksums[thanh_vien.filename] = {
                "size": dich.stat().st_size,
                "sha256": _sha256(dich),
            }
    # danh sách thành viên zip — cơ sở đối chiếu "đã đủ" khi chạy lại (leader lần 3 mục 3)
    checksums["_members"] = sorted(checksums)
    _ghi_checksum(muc_raw, plank.NGUON_SANA, checksums)
    # Kiểm cấu trúc tối thiểu TRƯỚC khi xoá zip (thất bại thì giữ zip để chạy lại)
    thu_plank = muc_raw / "sana-csv" / "plank"
    so_csv = len(list(thu_plank.glob("*.csv"))) if thu_plank.is_dir() else 0
    if so_csv == 0:
        raise SystemExit("[sana] giải nén xong nhưng không thấy CSV plank — dữ liệu bất thường")
    zip_tam.unlink()  # không giữ file nén — xoá sau khi kiểm tra thành công
    print(f"[sana] ok: {len(checksums)} file, sana-csv/plank có {so_csv} CSV")


def doc_cay_qevd() -> tuple[list[dict], list[dict]]:
    """Đọc cây file QEVD từ HF API (gốc + data/) — trả (file_goc, video).
    Tách riêng để main tính TỔNG ngân sách trước mọi lượt tải (leader lần 3 mục 2)."""
    cay_goc = json.loads(
        _goi(URL_CAY.replace("/tree/main/data", "/tree/main")).decode("utf-8")
    )
    cac_file_goc = [e for e in cay_goc if e["type"] == "file"]  # samples.json, metadata.json...
    cay_data = json.loads(_goi(URL_CAY).decode("utf-8"))
    video = [e for e in cay_data if e["type"] == "file" and e["path"].startswith("data/")]
    return cac_file_goc, video


def tai_qevd(
    muc_raw: Path, song_song: int, cac_file_goc: list[dict], video: list[dict]
) -> None:
    """Tải samples.json + metadata.json + 74 video QEVD (song song, kiểm sha256).
    Cây file đã đọc trước ở main để kiểm ngân sách tổng một lần."""
    muc_raw.mkdir(parents=True, exist_ok=True)
    print("[qevd] dùng cây file đã đọc ở bước kiểm ngân sách")
    tong_byte = (
        sum(e["size"] for e in cac_file_goc) + sum(e["size"] for e in video)
    )
    _kiem_tra_dia(tong_byte)
    print(
        f"[qevd] {len(video)} video + {len(cac_file_goc)} file metadata, "
        f"tổng {tong_byte / 1e9:.2f} GB — ổ trống đủ"
    )

    # metadata nhỏ trước (cần samples.json cho manifest)
    muc_ck: dict[str, dict] = {}
    for duong in ("samples.json", "metadata.json"):
        entry = next((e for e in cac_file_goc if e["path"] == duong), None)
        if entry is None:
            raise SystemExit(f"[qevd] HF API không thấy {duong}")
        dest = muc_raw / duong
        sha = _tai_file(
            f"{URL_GIAI}/{duong}",
            dest,
            kich_thuoc_mong=entry["size"],
            ten_hien=duong,
        )
        muc_ck[duong] = {"size": entry["size"], "sha256": sha}
        print(f"[qevd] {duong}: {entry['size']} byte ok")
    try:
        json.loads((muc_raw / "samples.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as loi:
        raise SystemExit(f"[qevd] samples.json không đọc được JSON: {loi}")

    print(f"[qevd] tải {len(video)} video ({sum(e['size'] for e in video) / 1e9:.2f} GB, {song_song} luồng)")

    loi_gom: list[str] = []

    def mot_file(entry: dict) -> str:
        duong = entry["path"]
        dest = muc_raw / duong
        sha_mong = (entry.get("lfs") or {}).get("oid")
        if dest.exists() and sha_mong and _sha256(dest) == sha_mong:
            return f"{duong}: đã có — bỏ qua"
        url = f"{URL_GIAI}/{duong}"
        t0 = time.time()
        sha = _tai_file(url, dest, kich_thuoc_mong=entry["size"], sha_mong=sha_mong, ten_hien=duong)
        toc = entry["size"] / max(time.time() - t0, 0.001) / 1e6
        return f"{duong}: {entry['size'] / 1e6:.1f} MB ({toc:.1f} MB/s) sha256={sha[:12]}…"

    with ThreadPoolExecutor(max_workers=song_song) as bo_thi:
        cac_viec = [bo_thi.submit(mot_file, e) for e in video]
        for i, viec in enumerate(as_completed(cac_viec), 1):
            try:
                print(f"  [{i}/{len(video)}] {viec.result()}", flush=True)
            except ValueError as loi:
                loi_gom.append(str(loi))
                print(f"  [{i}/{len(video)}] LỖI: {loi}", flush=True)
    if loi_gom:
        raise SystemExit(f"[qevd] {len(loi_gom)} file lỗi: " + "; ".join(loi_gom[:5]))

    # checksum videos
    for entry in video:
        dest = muc_raw / entry["path"]
        muc_ck[entry["path"]] = {
            "size": dest.stat().st_size,
            "sha256": _sha256(dest),
            "nguon_oid": (entry.get("lfs") or {}).get("oid"),
        }
    _ghi_checksum(muc_raw, plank.NGUON_QEVD, muc_ck)
    print(f"[qevd] ok: {len(video)} video, checksum ghi vào checksums.json")


def thong_ke_bo_tach_qevd(muc_raw: Path) -> dict:
    """Thống kê bộ tách QEVD: số đoạn dẫn xuất (mọi tên bài), bị bỏ theo lý do,
    độ dài min/trung vị/max của đoạn giữ, số buổi thiếu câu chốt (chỉ đạo leader
    D05 lần 3 mục 5 — mọi số trong báo cáo từ CÙNG lệnh này)."""
    samples = json.loads((muc_raw / "samples.json").read_text(encoding="utf-8"))["samples"]
    tong_truoc = 0
    bi_bo: dict[str, int] = {}
    do_dai: list[int] = []
    thieu_chot = 0
    so_buoi = 0
    for mau in samples:
        meta = mau.get("metadata") or {}
        fps = float(meta.get("frame_rate") or 30.0)
        tk = int(meta.get("total_frame_count") or 0)
        doan, tt = plank.tach_doan_chi_tiet(
            ((mau.get("transitions") or {}).get("detections")) or [],
            tk,
            ((mau.get("feedback_events") or {}).get("detections")) or [],
            fps=fps,
        )
        so_buoi += 1
        tong_truoc += tt["so_doan_truoc_loc"]
        for ly_do, n in tt["doan_bi_bo"].items():
            bi_bo[ly_do] = bi_bo.get(ly_do, 0) + n
        do_dai.extend(kt - bd for _ten, bd, kt in doan)
        if not tt["co_cau_chot"]:
            thieu_chot += 1
    do_dai.sort()
    trung_vi = do_dai[len(do_dai) // 2] if do_dai else None
    return {
        "so_buoi": so_buoi,
        "so_doan_dan_xuat": tong_truoc,
        "doan_bi_bo_theo_ly_do": bi_bo,
        "so_doan_giu": len(do_dai),
        "do_dai_doan_giu_khung": {
            "min": do_dai[0] if do_dai else None,
            "trung_vi": trung_vi,
            "max": do_dai[-1] if do_dai else None,
        },
        "so_buoi_thieu_cau_chot": thieu_chot,
    }


def xay_manifest(nguon_list: list[str]) -> None:
    """build_records + validate → manifest CSV + stats json (thống kê từ manifest đọc lại)."""
    for nguon in nguon_list:
        records = plank.build_records(nguon)
        validate(records)
        file_csv = data_root() / "manifests" / f"{nguon}.csv"
        write_manifest(records, file_csv)
        da_lai = read_manifest(file_csv)  # thống kê từ file ĐỌC LẠI, không phải bản ghi RAM
        theo_lop: dict[str, int] = {}
        theo_variant: dict[str, int] = {}
        for r in da_lai:
            theo_lop[r.label] = theo_lop.get(r.label, 0) + 1
            khoa_vt = f"{r.label}/{r.variant}" if r.variant else r.label
            theo_variant[khoa_vt] = theo_variant.get(khoa_vt, 0) + 1
        goc = data_root() / "raw" / nguon
        dung_luong = sum(
            p.stat().st_size for p in goc.rglob("*") if p.is_file() and p.name != "_sana.zip"
        )
        stats = {
            "nguon": nguon,
            "ngay_chay": time.strftime("%Y-%m-%d %H:%M:%S"),
            "so_clip": len(da_lai),
            "theo_lop": dict(sorted(theo_lop.items())),
            "theo_lop_variant": dict(sorted(theo_variant.items())),
            "tong_khung": sum(r.n_frames for r in da_lai),
            "fps": sorted({r.fps for r in da_lai}),
            "width_height": sorted({(r.width, r.height) for r in da_lai}),
            "dung_luong_raw_byte": dung_luong,
            "file_manifest": str(file_csv),
            "ghi_chu": "sinh boi scripts/data/fetch_plank.py; thong ke tu manifest DOC LAI",
        }
        print(
            f"[stats] {nguon}: so_clip={len(da_lai)} theo_lop={json.dumps(stats['theo_lop'], ensure_ascii=False)} "
            f"tong_khung={stats['tong_khung']} dung_luong_raw_byte={dung_luong}"
        )
        if nguon == plank.NGUON_QEVD:
            stats["bo_tach"] = thong_ke_bo_tach_qevd(goc)
            bt = stats["bo_tach"]
            dd = bt["do_dai_doan_giu_khung"]
            print(
                f"[stats] bo_tach {nguon}: doan_dan_xuat={bt['so_doan_dan_xuat']} "
                f"doan_bi_bo={json.dumps(bt['doan_bi_bo_theo_ly_do'], ensure_ascii=False)} "
                f"do_dai_min/trung_vi/max={dd['min']}/{dd['trung_vi']}/{dd['max']} "
                f"buoi={bt['so_buoi']} buoi_thieu_chot={bt['so_buoi_thieu_cau_chot']}"
            )
        file_stats = Path(__file__).resolve().parents[2] / "reports" / "data" / f"{nguon}_stats.json"
        file_stats.parent.mkdir(parents=True, exist_ok=True)
        file_stats.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[manifest] {nguon}: {len(da_lai)} clip → {file_csv} | stats → {file_stats}")


def main() -> None:
    bo_phan_tich = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    bo_phan_tich.add_argument(
        "--nguon",
        choices=["all", plank.NGUON_QEVD, plank.NGUON_SANA],
        default="all",
        help="nguồn cần tải (mặc định: all — cả hai)",
    )
    bo_phan_tich.add_argument(
        "--song-song", type=int, default=8, help="số luồng tải video QEVD song song"
    )
    bo_phan_tich.add_argument(
        "--bo-tai",
        action="store_true",
        help="không tải/giải nén — chỉ dựng lại manifest + stats từ dữ liệu có sẵn",
    )
    lua_chon = bo_phan_tich.parse_args()

    cac_nguon = (
        [plank.NGUON_SANA, plank.NGUON_QEVD]
        if lua_chon.nguon == "all"
        else [lua_chon.nguon]
    )
    if not lua_chon.bo_tai:
        # Kiểm ngân sách MỘT lần trên TỔNG các nguồn được chọn, TRƯỚC lượt tải đầu
        # (chỉ đạo leader D05 lần 3 mục 2 — QEVD giả 990 MB + Sana 29 MB phải dừng).
        kich_thuoc_theo_nguon: dict[str, int] = {}
        cay_qevd: tuple[list[dict], list[dict]] | None = None
        if plank.NGUON_QEVD in cac_nguon:
            cay_qevd = doc_cay_qevd()
            kich_thuoc_theo_nguon[plank.NGUON_QEVD] = sum(
                e["size"] for e in cay_qevd[0]
            ) + sum(e["size"] for e in cay_qevd[1])
        if plank.NGUON_SANA in cac_nguon:
            kich_thuoc_theo_nguon[plank.NGUON_SANA] = KICH_THUOC_ZIP_SANA
        kiem_ngan_sach_tong(kich_thuoc_theo_nguon)
        for nguon in cac_nguon:
            muc_raw = data_root() / "raw" / nguon
            if nguon == plank.NGUON_SANA:
                tai_sana(muc_raw)
            else:
                assert cay_qevd is not None
                tai_qevd(muc_raw, lua_chon.song_song, cay_qevd[0], cay_qevd[1])
    xay_manifest(cac_nguon)
    print("FETCH PLANK HOAN TAT")


if __name__ == "__main__":
    main()
