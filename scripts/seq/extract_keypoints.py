"""Trích keypoint cho các clip trong manifest → cache .npz (task A02).

Cách dùng (chạy với python -X utf8):

    python scripts/seq/extract_keypoints.py --manifest E:/fitcoach_data/manifests/ucf101.csv \
        --backend mediapipe --out-name kps_mediapipe

- Đọc manifest (csv: clip_id, label, path, fps, ...); ``path`` là tương đối với
  ``FITCOACH_DATA``.
- Manifest có cột frame_start/frame_end (D05 — QEVD cắt đoạn theo câu chuyển bài):
  (0,0) hoặc thiếu cột = trích cả video; (bắt, kết) = CHỈ trích khung trong khoảng
  [bắt, kết) — hai dòng khác nhãn cùng một video nhận chuỗi khung khác nhau.
- Manifest có cột ``rotate`` (A06 — 45/74 buổi QEVD lưu nằm ngang, không có metadata
  xoay): xoay MỖI khung theo chiều kim đồng hồ trước khi trích → keypoint nằm trong
  khung đã xoay (người đứng thẳng). Thiếu cột = 0. Góc được ghi vào npz và cache chỉ
  dùng lại khi góc khớp.
- Với mỗi clip: file ra ``FITCOACH_DATA/cache/<out_name>/<clip_id an toàn>.npz``;
  cache chỉ được dùng lại khi ``cache_dung_duoc`` (khoảng khung trong npz khớp dòng
  manifest, số khung không vượt khoảng) → bỏ qua; ngược lại trích lại; in tiến độ.
- npz chứa: kps17 (T,17,3) toạ độ pixel, raw33 (T,33,4) với MediaPipe,
  timestamps_ms (T,),
  detected (T,) bool, fps, model_name, mediapipe_version, frame_start, frame_end
  (khoảng đã trích; (0,0) = cả video). ĐỌC LẠI LUÔN dùng
  ``doc_npz`` (``with np.load`` — KINH_NGHIEM B: không giữ handle file).
  Backend FitCoach ghi raw33 (T,0,4), boxes (T,4), SHA256 của hai checkpoint và tau.
- Ghi thống kê (json): số clip theo lớp, tổng khung, tỉ lệ khung có người theo
  lớp, tỉ lệ khớp có độ tin cậy dưới 0,3, thời gian và FPS trích lần này.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fitcoach.paths import cache_dir, data_root  # noqa: E402
from fitcoach.pose.app import tao_pipeline_app  # noqa: E402
from fitcoach.pose.keypoints import COCO17  # noqa: E402
from fitcoach.pose.mediapipe_backend import (  # noqa: E402
    MODEL_NAME,
    mediapipe_version,
    run_clip,
    tai_model,
    ten_an_toan,
)
from fitcoach.video.io import iter_frames  # noqa: E402

REPO_GOC = Path(__file__).resolve().parents[2]


def doc_manifest(duong: str | Path) -> list[dict]:
    """Đọc manifest csv → danh sách dict dòng; thiếu cột bắt buộc → lỗi."""
    duong = Path(duong)
    if not duong.is_file():
        raise FileNotFoundError(f"Không có manifest: {duong}")
    with open(duong, "r", encoding="utf-8-sig", newline="") as f:
        cac_dong = list(csv.DictReader(f))
    bat_buoc = ("clip_id", "label", "path", "fps")
    if cac_dong:
        thieu = [c for c in bat_buoc if c not in cac_dong[0]]
        if thieu:
            raise ValueError(f"manifest thiếu cột: {thieu}")
    return cac_dong


def khoang_khung(dong: dict) -> tuple[int, int]:
    """Khoảng khung cần trích của một dòng manifest: (frame_start, frame_end).

    Thiếu cột / (0, 0) → (0, 0) = dùng TOÀN BỘ video (manifest cũ trước D05).
    Cột có giá trị nhưng không phải số → ValueError nêu clip_id (không im lặng).
    """
    try:
        bat_dau = int(dong.get("frame_start") or 0)
        ket_thuc = int(dong.get("frame_end") or 0)
    except (TypeError, ValueError) as loi:
        raise ValueError(
            f"clip_id {dong.get('clip_id')!r}: frame_start/frame_end không đọc được: {loi}"
        ) from loi
    return bat_dau, ket_thuc


# góc (độ, chiều kim đồng hồ) → mã xoay OpenCV
_MA_XOAY = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def goc_xoay(dong: dict) -> int:
    """Góc xoay của dòng manifest (thiếu cột/rỗng = 0); góc lạ → ValueError."""
    try:
        goc = int(dong.get("rotate") or 0)
    except (TypeError, ValueError) as loi:
        raise ValueError(f"clip_id {dong.get('clip_id')!r}: rotate không đọc được: {loi}") from loi
    if goc != 0 and goc not in _MA_XOAY:
        raise ValueError(f"clip_id {dong.get('clip_id')!r}: rotate phải là 0/90/180/270, nhận {goc}")
    return goc


def xoay_anh(anh: np.ndarray, goc: int) -> np.ndarray:
    """Xoay ảnh ``goc`` độ theo chiều kim đồng hồ (0 = giữ nguyên, không copy)."""
    return anh if goc == 0 else cv2.rotate(anh, _MA_XOAY[goc])


def gom_ket_qua_fitcoach(cac_ket_qua) -> dict:
    """Đóng gói các cặp (dấu thời gian ms, kết quả pipeline) cho bộ cache."""
    timestamps_ms = []
    kps17 = []
    detected = []
    boxes = []
    khop_rong = np.zeros((len(COCO17), 3), dtype=np.float32)
    hop_rong = np.full(4, np.nan, dtype=np.float32)
    for ts_ms, kq in cac_ket_qua:
        khop, hop = kq["keypoints"], kq["box"]
        timestamps_ms.append(ts_ms)
        detected.append(khop is not None)
        kps17.append(khop_rong if khop is None else khop)
        boxes.append(hop_rong if hop is None else hop)
    if not timestamps_ms:
        raise ValueError("clip rỗng (0 khung)")
    return {
        "kps17": np.asarray(kps17, dtype=np.float32),
        "raw33": np.empty((len(timestamps_ms), 0, 4), dtype=np.float32),
        "timestamps_ms": np.asarray(timestamps_ms, dtype=np.float32),
        "detected": np.asarray(detected, dtype=bool),
        "boxes": np.asarray(boxes, dtype=np.float32),
    }


def run_clip_fitcoach(frames_iter, fps: float, pipeline) -> dict:
    """Trích COCO-17 bằng pipeline của app và reset trạng thái ở đầu clip."""
    if not (math.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    pipeline.reset()
    return gom_ket_qua_fitcoach(
        (i * 1000 / fps, pipeline.process(anh, i / fps))
        for i, anh in enumerate(frames_iter)
    )


def luu_npz(
    duong: Path, kq: dict, fps: float, khoang: tuple[int, int] = (0, 0), *,
    thong_tin: dict | None = None, rotate: int = 0,
) -> None:
    """Lưu kết quả 1 clip ra .npz nén + metadata model + khoảng khung đã trích.

    ``khoang`` = (frame_start, frame_end) của dòng manifest; (0, 0) = cả video.
    Được ghi vào npz để ``cache_dung_duoc`` kiểm khi chạy lại (leader sửa D05).
    ``thong_tin`` là metadata của pipeline FitCoach nếu dùng backend này.
    """
    if thong_tin is None:
        ten_model = MODEL_NAME
        phien_ban_mp = mediapipe_version()
        metadata = {}
    else:
        ten_model = f"fitcoach:{thong_tin['ten_pose']}+{thong_tin['ten_detector']}"
        phien_ban_mp = ""
        metadata = {
            "pose_sha256": np.asarray(thong_tin["pose_sha256"]),
            "det_sha256": np.asarray(thong_tin["det_sha256"]),
            "tau": np.asarray(thong_tin["tau"], dtype=np.float64),
            "chuan_hoa_conf": np.asarray(bool(thong_tin.get("chuan_hoa_conf", False))),
            "boxes": np.asarray(kq["boxes"], dtype=np.float32),
        }
    np.savez_compressed(
        duong,
        kps17=np.asarray(kq["kps17"], dtype=np.float32),
        raw33=np.asarray(kq["raw33"], dtype=np.float32),
        timestamps_ms=np.asarray(kq["timestamps_ms"], dtype=np.float32),
        detected=np.asarray(kq["detected"], dtype=bool),
        fps=np.asarray(float(fps), dtype=np.float32),
        model_name=np.asarray(ten_model),
        mediapipe_version=np.asarray(phien_ban_mp),
        frame_start=np.asarray(int(khoang[0]), dtype=np.int64),
        frame_end=np.asarray(int(khoang[1]), dtype=np.int64),
        rotate=np.asarray(int(rotate), dtype=np.int64),
        **metadata,
    )


def cache_dung_duoc(duong: Path, dong: dict) -> bool:
    """Cache npz có dùng lại được cho dòng manifest này không.

    - Không có file / file rỗng → False.
    - Dòng KHÔNG có khoảng khung (cả video, vd UCF101): chấp nhận cache cũ không có
      metadata khoảng, hoặc cache ghi khoảng (0, 0); cache ghi khoảng khác → False.
    - Dòng CÓ khoảng [a, b): cache phải ghi đúng (a, b) VÀ số khung ≤ b − a
      (video có thể ngắn hơn b). Cache cũ thiếu metadata (trích nguyên buổi trước
      D05, cùng ``clip_id``) → False để trích lại — tránh chuỗi nguyên buổi mang
      nhãn của một đoạn (phản hồi checker D05 lần 3).
    """
    if not duong.exists() or duong.stat().st_size == 0:
        return False
    bat_dau, ket_thuc = khoang_khung(dong)
    try:
        du_lieu = doc_npz(duong)
    except (OSError, ValueError, EOFError):
        return False  # npz hỏng → trích lại
    # góc xoay phải khớp (cache trước A06 không ghi rotate = 0)
    goc_cache = int(du_lieu["rotate"]) if "rotate" in du_lieu else 0
    if goc_cache != goc_xoay(dong):
        return False
    co_khoang = "frame_start" in du_lieu and "frame_end" in du_lieu
    if co_khoang:
        khoang_cache = (int(du_lieu["frame_start"]), int(du_lieu["frame_end"]))
    else:
        khoang_cache = None
    if ket_thuc <= 0:
        return khoang_cache is None or khoang_cache == (0, 0)
    if khoang_cache != (bat_dau, ket_thuc):
        return False
    so_khung = int(np.asarray(du_lieu["detected"]).size)
    return 0 < so_khung <= ket_thuc - bat_dau


def doc_npz(duong: Path) -> dict:
    """Đọc lại .npz — dùng ``with np.load`` (KINH_NGHIEM B: không giữ handle)."""
    with np.load(duong, allow_pickle=False) as z:
        return {ten: z[ten] for ten in z.files}


def thong_ke_cache(thu_muc: Path, cac_dong: list[dict], so_clip_hang: int) -> dict:
    """Tổng hợp thống kê từ cache (đọc lại npz) — theo lớp của manifest."""
    theo_lop: dict[str, dict] = {}
    so_clip_co_cache = 0
    so_clip_thieu = 0
    tong_khung = 0
    for dong in cac_dong:
        file_ra = thu_muc / (ten_an_toan(dong["clip_id"]) + ".npz")
        lop = dong["label"]
        muc = theo_lop.setdefault(
            lop, {
                "so_clip": 0, "so_clip_co_cache": 0, "so_khung": 0, "khung_co_nguoi": 0,
                "so_khop_conf_duoi_0_3": 0,
            },
        )
        muc["so_clip"] += 1
        if not file_ra.exists() or file_ra.stat().st_size == 0:
            so_clip_thieu += 1
            continue
        du_lieu = doc_npz(file_ra)
        so_clip_co_cache += 1
        muc["so_clip_co_cache"] += 1
        detected = np.asarray(du_lieu["detected"], dtype=bool)
        muc["so_khung"] += int(detected.size)
        muc["khung_co_nguoi"] += int(detected.sum())
        conf = du_lieu["kps17"][detected, :, 2]
        muc["so_khop_conf_duoi_0_3"] += int(np.count_nonzero(conf < 0.3))
        tong_khung += int(detected.size)
    for muc in theo_lop.values():
        muc["ty_le_khung_co_nguoi"] = (
            round(muc["khung_co_nguoi"] / muc["so_khung"], 6) if muc["so_khung"] else None
        )
        so_khop = muc["khung_co_nguoi"] * len(COCO17)
        so_khop_thap = muc.pop("so_khop_conf_duoi_0_3")
        muc["ty_le_khop_conf_duoi_0_3"] = round(so_khop_thap / so_khop, 6) if so_khop else None
    return {
        "so_clip_manifest": len(cac_dong),
        "so_clip_co_cache": so_clip_co_cache,
        "so_clip_thieu_cache": so_clip_thieu,
        "tong_khung_da_trich": tong_khung,
        "theo_lop": theo_lop,
    }


def main(argv: list[str] | None = None) -> int:
    bo_doc = argparse.ArgumentParser(description="Trích keypoint từ manifest clip.")
    bo_doc.add_argument("--manifest", required=True, help="đường dẫn csv manifest")
    bo_doc.add_argument("--backend", default="mediapipe", choices=["mediapipe", "fitcoach"])
    bo_doc.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda"],
        help="thiết bị cho backend FitCoach",
    )
    bo_doc.add_argument("--out-name", help="tên thư mục cache")
    bo_doc.add_argument("--stats-file", type=Path, help="đường dẫn json thống kê đầu ra")
    bo_doc.add_argument("--limit", type=int, default=0, help="chỉ trích N clip đầu (0 = tất cả)")
    args = bo_doc.parse_args(argv)
    dung_fitcoach = args.backend == "fitcoach"
    ten_mac_dinh = "kps_fitcoach_n1" if dung_fitcoach else "kps_mediapipe"
    out_name = args.out_name if args.out_name is not None else ten_mac_dinh
    file_stats = args.stats_file or REPO_GOC / "reports" / "data" / f"{ten_mac_dinh}_ucf101.json"

    cac_dong = doc_manifest(args.manifest)
    thu_muc = cache_dir(out_name)
    thu_muc.mkdir(parents=True, exist_ok=True)

    # phát hiện va chạm tên: hai clip_id khác nhau an toàn hoá thành cùng tên
    # npz → sẽ đè dữ liệu của nhau — chặn sớm thay vì im lặng mất clip
    ten_da_thay: dict[str, str] = {}
    for dong in cac_dong:
        ten = ten_an_toan(dong["clip_id"])
        if ten in ten_da_thay and ten_da_thay[ten] != dong["clip_id"]:
            raise ValueError(
                f"clip_id {dong['clip_id']!r} và {ten_da_thay[ten]!r} cùng tên file "
                f"an toàn {ten!r} — sẽ đè npz của nhau"
            )
        ten_da_thay[ten] = dong["clip_id"]

    can_trich: list[tuple[dict, Path]] = []
    bo_qua = 0
    for dong in cac_dong:
        file_ra = thu_muc / (ten_an_toan(dong["clip_id"]) + ".npz")
        if cache_dung_duoc(file_ra, dong):
            bo_qua += 1
            continue
        can_trich.append((dong, file_ra))
        if args.limit and len(can_trich) >= args.limit:
            break
    print(
        f"manifest: {len(cac_dong)} clip | đã có cache: {bo_qua} | sẽ trích: {len(can_trich)}",
        flush=True,
    )

    thoi_gian_trich = 0.0
    so_khung_da_trich = 0
    if can_trich:
        if dung_fitcoach:
            pipeline, thong_tin = tao_pipeline_app(device=args.device)
        else:
            tai_model()  # tải model nếu chưa có (in tiến độ)
            thong_tin = None
        for i, (dong, file_ra) in enumerate(can_trich, 1):
            video = data_root() / dong["path"]
            fps = float(dong["fps"])
            bat_dau, ket_thuc = khoang_khung(dong)
            if ket_thuc > 0:
                # chỉ đọc khung trong khoảng [bat_dau, ket_thuc) — islice bỏ qua
                # các khung trước đó mà không nạp toàn bộ video vào bộ nhớ
                khung = itertools.islice(iter_frames(video), bat_dau, ket_thuc)
                moc = f" [{bat_dau}:{ket_thuc})"
            else:
                khung = iter_frames(video)
                moc = ""
            t0 = time.perf_counter()
            goc = goc_xoay(dong)
            cac_anh = (xoay_anh(f.image, goc) for f in khung)
            if dung_fitcoach:
                kq = run_clip_fitcoach(cac_anh, fps, pipeline)
            else:
                kq = run_clip(cac_anh, fps=fps)
            dt = time.perf_counter() - t0
            luu_npz(
                file_ra, kq, fps, khoang=(bat_dau, ket_thuc), thong_tin=thong_tin,
                rotate=goc,
            )
            so_khung = int(len(kq["timestamps_ms"]))
            ty_le = float(np.asarray(kq["detected"], dtype=bool).mean()) * 100
            thoi_gian_trich += dt
            so_khung_da_trich += so_khung
            print(
                f"[{i}/{len(can_trich)}] {dong['clip_id']}{moc}: {so_khung} khung, "
                f"người {ty_le:.0f}% — {dt:.1f}s",
                flush=True,
            )

    thong_ke = thong_ke_cache(thu_muc, cac_dong, len(cac_dong))
    if thoi_gian_trich > 0:
        thong_ke["thoi_gian_trich_giay"] = round(thoi_gian_trich, 3)
        thong_ke["fps_trich"] = round(so_khung_da_trich / thoi_gian_trich, 3)
    else:
        thong_ke["thoi_gian_trich_giay"] = 0.0
        thong_ke["fps_trich"] = None  # lần chạy này không trích clip mới
    thong_ke["backend"] = args.backend
    thong_ke["out_name"] = out_name
    thong_ke["manifest"] = str(Path(args.manifest))

    file_stats.parent.mkdir(parents=True, exist_ok=True)
    file_stats.write_text(
        json.dumps(thong_ke, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"xong: cache {thong_ke['so_clip_co_cache']}/{thong_ke['so_clip_manifest']} clip, "
        f"{thong_ke['tong_khung_da_trich']} khung | thống kê → {file_stats}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
