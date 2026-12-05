"""Tải Penn Action (3 lớp) — segment HTTP Range có resume + giải nén streaming r|gz.

Chỉ đạo leader (lần 2 — ưu tiên hơn mô tả đầu của phiếu nơi mâu thuẫn): server chậm
(0.13–0.19 MB/s mỗi kết nối — đo 2026-11-18) phải resume nhiều lần nên CHO PHÉP tải theo
segment HTTP Range vào file archive tạm, với điều kiện:
  a. state resume gắn với (url, tổng kích thước nguồn, chunk_byte); state không khớp hoặc
     file archive tạm thiếu/sai kích thước → bỏ state, tải lại từ đầu;
  b. mỗi segment kiểm tra HTTP 206 + Content-Range đúng offset/độ dài; sai → lỗi rõ ràng;
  c. kiểm ổ trống TRƯỚC khi tải ≥ kích thước archive + 1.5 GB (đủ cho phần giải nén);
     thiếu thì dừng có thông báo;
  d. giải nén MỘT lượt bằng ``tarfile.open(fileobj=f, mode="r|gz")`` trên file archive tạm,
     lọc 3 lớp theo đúng quy tắc nhiệm vụ 1 (frames tạm theo chuỗi; xoá ngay khi biết
     label không thuộc 3 lớp; cuối cùng xoá mọi chuỗi không thuộc 3 lớp); xong xoá archive.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.data.manifest import read_manifest, validate, write_manifest  # noqa: E402
from fitcoach.data.penn_action import (  # noqa: E402
    MAP_LOP_PENN,
    build_records,
    dem_theo_lop,
    doc_nhan,
)
from fitcoach.paths import REPO_ROOT, data_root  # noqa: E402

URL_MAC_DINH = "https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz"
NGUONG_TRONG_GB = 3.0  # phiếu yêu cầu: kiểm ổ trống ≥ 3 GB, thấp hơn thì dừng
TEN_TAR = "_penn.tar.gz"
TEN_TRANG_THAI = "_tai_trangthai.json"


def _in(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class LoiProtocol(Exception):
    """Lỗi protocol tải segment (không 206 / Content-Range sai) — không retry."""


def _urlopen(yeu_cau: urllib.request.Request, timeout: int = 180):
    """Điểm nối HTTP — tách hàm để test giả (monkeypatch) được."""
    return urllib.request.urlopen(yeu_cau, timeout=timeout)


def tai_segment(url: str, bat_dau: int, do_dai: int, file_tar: Path, thu_tu: int) -> None:
    """Tải một segment Range, KIỂM 206 + Content-Range đúng offset/độ dài rồi ghi vào
    vị trí offset của file tạm (2 lần thử cho lỗi mạng; lỗi protocol không retry)."""
    ky_vong_cr = f"bytes {bat_dau}-{bat_dau + do_dai - 1}"
    loi_cuoi = None
    for _lan_thu in range(2):
        try:
            yeu_cau = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (fitcoach-D04)",
                         "Range": f"bytes={bat_dau}-{bat_dau + do_dai - 1}"},
            )
            with _urlopen(yeu_cau, timeout=180) as phan_hoi:
                status = getattr(phan_hoi, "status", 200)
                if status != 206:
                    raise LoiProtocol(
                        f"Segment {thu_tu}: server không trả 206 (status={status}) — "
                        "có thể server bỏ qua Range"
                    )
                content_range = phan_hoi.headers.get("Content-Range", "")
                if not content_range.strip().startswith(ky_vong_cr):
                    raise LoiProtocol(
                        f"Segment {thu_tu}: Content-Range sai — nhận "
                        f"{content_range!r}, kỳ vọng {ky_vong_cr!r}"
                    )
                con_lai = do_dai
                with file_tar.open("r+b") as f:
                    f.seek(bat_dau)
                    while con_lai > 0:
                        moc = phan_hoi.read(min(65536, con_lai))
                        if not moc:
                            break
                        f.write(moc)
                        con_lai -= len(moc)
                if con_lai != 0:
                    raise LoiProtocol(f"Segment {thu_tu} thiếu {con_lai} byte so với Content-Range")
            return
        except LoiProtocol:
            raise  # sai protocol — không retry
        except Exception as loi:  # noqa: BLE001 — lỗi mạng tạm thì thử lại
            loi_cuoi = loi
            time.sleep(2)
    raise IOError(f"Segment {thu_tu} (offset {bat_dau}) thất bại sau 2 lần: {loi_cuoi}")


def _doc_state(
    file_trang_thai: Path, url: str, tong_byte: int, chunk_byte: int, file_tar: Path
) -> set[int]:
    """Đọc state resume; chỉ tin khi (url, tong_byte, chunk_byte) khớp VÀ file archive
    tạm tồn tại đúng kích thước. Không khớp → trả tập rỗng (tải lại từ đầu)."""
    if not file_trang_thai.exists():
        return set()
    if not file_tar.exists() or file_tar.stat().st_size != tong_byte:
        return set()
    try:
        st = json.loads(file_trang_thai.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return set()
    if st.get("url") != url or st.get("tong_byte") != tong_byte or st.get("chunk_byte") != chunk_byte:
        return set()
    return set(int(i) for i in st.get("da_xong", []))


def tai_file(url: str, file_tar: Path, so_ket_noi: int, chunk_mb: float) -> None:
    """Tải toàn bộ url bằng segment song song, có resume; trả về tổng byte nguồn."""
    yeu_cau = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0 (fitcoach-D04)"})
    with _urlopen(yeu_cau, timeout=60) as phan_hoi:
        tong_byte_raw = phan_hoi.headers.get("Content-Length")
    if tong_byte_raw is None:
        raise IOError(f"HEAD không trả Content-Length cho {url}")
    tong_byte = int(tong_byte_raw)
    _in(f"Tổng dung lượng: {tong_byte / 1e9:.2f} GB ({url})")

    chunk_byte = int(chunk_mb * 1e6)
    so_segment = (tong_byte + chunk_byte - 1) // chunk_byte
    file_trang_thai = file_tar.parent / TEN_TRANG_THAI
    da_xong = _doc_state(file_trang_thai, url, tong_byte, chunk_byte, file_tar)
    if da_xong:
        _in(f"Resume: {len(da_xong)}/{so_segment} segment đã có (state khớp url/size/chunk)")
    else:
        _in("Không có state hợp lệ — tải lại từ đầu")
        if file_tar.exists() and file_tar.stat().st_size != tong_byte:
            file_tar.unlink()
        with file_tar.open("wb") as f:
            f.truncate(tong_byte)  # phân bổ chỗ để ghi theo offset

    khoa = threading.Lock()
    trang_thai_da_luu = len(da_xong)

    def mot_segment(thu_tu: int) -> None:
        bat_dau = thu_tu * chunk_byte
        do_dai = min(chunk_byte, tong_byte - bat_dau)
        tai_segment(url, bat_dau, do_dai, file_tar, thu_tu)
        with khoa:
            da_xong.add(thu_tu)
            nonlocal trang_thai_da_luu
            if len(da_xong) - trang_thai_da_luu >= 3 or len(da_xong) == so_segment:
                file_trang_thai.write_text(
                    json.dumps({"url": url, "tong_byte": tong_byte,
                                "chunk_byte": chunk_byte, "da_xong": sorted(da_xong)}),
                    encoding="utf-8",
                )
                trang_thai_da_luu = len(da_xong)
            _in(f"Segment {thu_tu + 1}/{so_segment} xong — "
                f"tổng ~{len(da_xong) * chunk_mb:.0f}/{so_segment * chunk_mb:.0f} MB")

    con_lai_list = [i for i in range(so_segment) if i not in da_xong]
    if con_lai_list:
        with ThreadPoolExecutor(max_workers=so_ket_noi) as bo:
            for _ket_qua in bo.map(mot_segment, con_lai_list):
                pass  # lỗi nảy tại đây
    file_trang_thai.write_text(
        json.dumps({"url": url, "tong_byte": tong_byte,
                    "chunk_byte": chunk_byte, "da_xong": sorted(da_xong)}),
        encoding="utf-8",
    )
    if len(da_xong) != so_segment:
        raise IOError(f"Thiếu {so_segment - len(da_xong)} segment sau khi tải")
    _in(f"Tải xong {tong_byte} byte — kích thước file tạm: {file_tar.stat().st_size}")


def extract_giu_3_lop(file_tar: Path, goc: Path) -> dict:
    """Giải nén MỘT lượt streaming (r|gz) — lọc 3 lớp đúng quy tắc nhiệm vụ 1:
    frames gặp trước labels → giữ tạm ``_tam/<seq>``; biết label không thuộc 3 lớp →
    xoá ngay frames tạm của chuỗi đó; cuối cùng xoá mọi chuỗi không thuộc 3 lớp."""
    thu_tam = goc / "_tam"
    thu_tam.mkdir(parents=True, exist_ok=True)
    thu_muc_labels = goc / "labels"
    thu_muc_frames = goc / "frames"
    thu_muc_labels.mkdir(exist_ok=True)
    thu_muc_frames.mkdir(exist_ok=True)
    trang_thai: dict[str, str] = {}  # seq → "giu" | "loai"
    thong_ke = {"labels_doc": 0, "frames_ghi": 0, "seq_giu": 0, "seq_loai": 0}

    def xu_ly_label(seq: str, member) -> None:
        file_nhan = thu_muc_labels / f"{seq}.mat"
        with tf.extractfile(member) as nguon, file_nhan.open("wb") as dich:
            shutil.copyfileobj(nguon, dich)
        thong_ke["labels_doc"] += 1
        nhan = doc_nhan(file_nhan)
        if nhan["action"] in MAP_LOP_PENN:
            trang_thai[seq] = "giu"
            tam_seq = thu_tam / seq
            if tam_seq.is_dir():
                dich_seq = thu_muc_frames / seq
                dich_seq.mkdir(parents=True, exist_ok=True)
                for f in sorted(tam_seq.iterdir()):
                    f.replace(dich_seq / f.name)
                tam_seq.rmdir()
            thong_ke["seq_giu"] += 1
        else:
            trang_thai[seq] = "loai"
            file_nhan.unlink()  # chỉ giữ label của 3 lớp
            thu_tam_seq = thu_tam / seq
            if thu_tam_seq.is_dir():
                shutil.rmtree(thu_tam_seq)
            thong_ke["seq_loai"] += 1
            _in(f"Bỏ chuỗi {seq} (action={nhan['action']!r})")

    def xu_ly_frame(member) -> None:
        phan = member.name.replace("\\", "/").split("/")
        i_frames = phan.index("frames")
        if len(phan) < i_frames + 3 or phan[i_frames + 2] == "":
            return
        seq, ten_file = phan[i_frames + 1], phan[i_frames + 2]
        trang = trang_thai.get(seq, "chua_biet")
        if trang == "loai":
            return  # đã biết bị loại — không ghi
        dich = (thu_muc_frames / seq) if trang == "giu" else (thu_tam / seq)
        dich.mkdir(parents=True, exist_ok=True)
        with tf.extractfile(member) as nguon, (dich / ten_file).open("wb") as dich_f:
            shutil.copyfileobj(nguon, dich_f)
        thong_ke["frames_ghi"] += 1

    with file_tar.open("rb") as f:
        with tarfile.open(fileobj=f, mode="r|gz") as tf:
            so_member = 0
            for member in tf:
                so_member += 1
                if so_member % 500 == 0:
                    _in(f"Đã xử lý {so_member} member tar ...")
                ten = member.name.replace("\\", "/")
                phan = ten.split("/")
                if member.isdir():
                    continue
                if "labels" in phan[:2] and phan[-1].endswith(".mat"):
                    xu_ly_label(Path(phan[-1]).stem, member)
                elif "frames" in phan[:2]:
                    xu_ly_frame(member)
            _in(f"Hết tar: {so_member} member.")

    # Cuối cùng: xoá mọi chuỗi không thuộc 3 lớp (không có label = không thuộc 3 lớp)
    for thu_seq in sorted(thu_tam.iterdir()):
        if thu_seq.is_dir() and trang_thai.get(thu_seq.name) != "giu":
            shutil.rmtree(thu_seq)
            _in(f"Cuối cùng xoá frames tạm chuỗi {thu_seq.name}")
    if thu_tam.is_dir() and not any(thu_tam.iterdir()):
        thu_tam.rmdir()
    for thu_seq in sorted(thu_muc_frames.iterdir()):
        if thu_seq.is_dir() and trang_thai.get(thu_seq.name) != "giu":
            shutil.rmtree(thu_seq)
            _in(f"Cuối cùng xoá frames chuỗi {thu_seq.name}")
    return thong_ke


def main() -> None:
    bo_phan_tich = argparse.ArgumentParser(
        description="Tải Penn Action (3 lớp) — segment song song, resume, xoá file nén."
    )
    bo_phan_tich.add_argument("--url", default=URL_MAC_DINH)
    bo_phan_tich.add_argument("--ket-noi", type=int, default=12)
    bo_phan_tich.add_argument("--chunk-mb", type=float, default=32.0)
    tham_so = bo_phan_tich.parse_args()

    goc_du_lieu = data_root()
    goc = goc_du_lieu / "raw" / "penn_action"
    goc.mkdir(parents=True, exist_ok=True)

    # Đc: tổng ngân sách đĩa TRƯỚC khi tải = archive + 1.5 GB dự trữ giải nén.
    yeu_cau_head = urllib.request.Request(tham_so.url, method="HEAD",
                                          headers={"User-Agent": "Mozilla/5.0 (fitcoach-D04)"})
    with _urlopen(yeu_cau_head, timeout=60) as phan_hoi:
        tong_byte = int(phan_hoi.headers["Content-Length"])
    trong_gb = shutil.disk_usage(goc_du_lieu).free / 1e9
    can_gb = (tong_byte + int(1.5e9)) / 1e9
    _in(f"Đĩa {goc_du_lieu} còn trống {trong_gb:.2f} GB — cần ≥ {can_gb:.2f} GB "
        f"(archive {tong_byte / 1e9:.2f} GB + 1.5 GB giải nén)")
    if trong_gb < can_gb:
        raise SystemExit(
            f"Đĩa còn trống {trong_gb:.2f} GB < {can_gb:.2f} GB cần thiết — dừng."
        )

    file_tar = goc / TEN_TAR
    tai_file(tham_so.url, file_tar, tham_so.ket_noi, tham_so.chunk_mb)

    thong_ke = extract_giu_3_lop(file_tar, goc)
    file_tar.unlink()  # không giữ file nén
    trang_thai_file = goc / TEN_TRANG_THAI
    if trang_thai_file.exists():
        trang_thai_file.unlink()
    _in(f"Đã xoá file nén tạm. Thống kê extract: {thong_ke}")

    dung_luong = sum(f.stat().st_size for f in goc.rglob("*") if f.is_file()) / 1e9
    _in(f"Dung lượng đã giữ: {dung_luong:.2f} GB")

    records = build_records(goc)
    validate(records)
    out = goc_du_lieu / "manifests" / "penn_action.csv"
    write_manifest(records, out)
    _in(f"validate OK {len(records)} bản ghi — manifest: {out}")

    records_da_ghi = read_manifest(out)
    stats = dem_theo_lop(records_da_ghi)
    stats_json = {
        "ngay_chay": time.strftime("%Y-%m-%d %H:%M:%S"),
        "manifest": out.as_posix(),
        "nguon": tham_so.url,
        "tong_chuoi": len(records_da_ghi),
        "tong_khung": sum(r.n_frames for r in records_da_ghi),
        "dung_luong_gb_giu": round(dung_luong, 3),
        "theo_lop": stats,
    }
    file_stats = REPO_ROOT / "reports" / "data" / "penn_action_stats.json"
    file_stats.parent.mkdir(parents=True, exist_ok=True)
    file_stats.write_text(json.dumps(stats_json, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    _in(f"Đã ghi stats: {file_stats}")
    for lop, so in sorted(stats.items()):
        _in(f"  {lop}: train {so['so_train']} / test {so['so_test']}, {so['tong_khung']} khung")


if __name__ == "__main__":
    main()
