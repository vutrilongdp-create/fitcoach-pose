"""Nguồn plank công khai (task D05): Qualcomm QEVD benchmark + Sana Pose Landmarks.

Nguồn 1 — ``qualcomm_fitcoach_qevd`` (HuggingFace Voxel51, 74 video buổi tập mp4):
  nhãn bài tập DẪN XUẤT từ câu chuyển bài của coach ("First up are jumping jacks!",
  "Moving on to squats!") kèm khoảng khung ``support = [bắt_đầu, kết_thúc]``. Bộ tách
  (tach_doan_chi_tiet) lấy ranh giới từ CẢ ``transitions`` VÀ ``feedback_events`` với
  4 quy tắc của leader (D05 lần 3): (a) chuẩn hoá tên bài trước khi so; (b) câu nhắc
  bài ĐANG LÀM = tiếp tục, không cắt; (c) câu cùng bài liên tiếp hở ≤ 15 khung → gộp;
  (d) bỏ đoạn ngắn hơn 1 s. Đây là SUY LUẬN từ cấu trúc nhãn, không phải nhãn đoạn
  có sẵn — độ tin cậy được ghi trong reports/data/plank_sources.md.

Nguồn 2 — ``sana_pose_landmarks`` (Zenodo record 18903598, CC BY 4.0): mỗi CSV
  ``sana-csv/<lớp>[/<lớp con>]/NNN_angles.csv`` là một clip chuỗi góc khớp
  BlazePose 10 FPS (KHÔNG có video/ảnh, KHÔNG có toạ độ khớp 2D — chỉ góc +
  visibility). Người quay không xác định được từ dữ liệu → group = từng clip
  (giới hạn: có thể trộn train/test cùng người giữa các clip khác nhau).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Sequence

from fitcoach import LOP_CHINH, LOP_KHONG_TAP
from fitcoach.data.manifest import ClipRecord
from fitcoach.paths import raw_dir

# ---------------------------------------------------------------- QEVD ----

# Tên bài ĐÃ CHUẨN HOÁ (chuan_hoa_ten) → (label lớp chính, variant). Chỉ các tên rõ
# ràng, không suy diễn (vd. "squat jump(s)"/"squat kick(s)" KHÔNG gán vào squat — để
# leader xác nhận trước khi gán biến thể; xem reports/tasks/D05.md). Tên hiển thị
# variant giữ nguyên văn câu công bố trong dữ liệu.
BO_LOP_QEVD: dict[str, tuple[str, str]] = {
    "jumping jack": ("jumpingjack", ""),
    "pushup": ("pushup", ""),
    "squat": ("squat", ""),
    "plank tap": ("plank", "plank taps"),
    "moving plank": ("plank", "moving plank"),
    # 2026-11-29 (lunge thay plank): lunge bước tại chỗ/đi tới vẫn cùng mẫu gập gối trước–sau.
    # KHÔNG gán "lunge jump" (có bật nhảy — như quy ước squat jump không vào squat).
    "walking lunge": ("lunge", "walking lunge"),
}

# Các kiểu câu công bố bài tập quan sát được trong transitions (74 buổi).
RE_CONG_BO = re.compile(
    r"^(?:First up are|Moving on to|It's time for|Let's do some|Let's start with|"
    r"Let's get started with)\s+(.+?)\s*[!.]$",
    re.IGNORECASE,
)

# Câu chốt buổi học — ranh giới kết thúc đoạn bài tập cuối.
CUM_KET_THUC = "that's the end of the session."

# Tên nguồn (dùng làm source trong manifest và thư mục raw).
NGUON_QEVD = "qualcomm_fitcoach_qevd"
NGUON_SANA = "sana_pose_landmarks"

DANH_SACH_NGUON = (NGUON_QEVD, NGUON_SANA)

# FPS của Sana theo README của bộ dữ liệu (mỗi CSV lấy mẫu 10 FPS).
FPS_SANA = 10.0


def _doc_ranh_gioi(detections: Sequence[dict]) -> list[tuple[str, int, int]]:
    """Lọc các mục có nhãn dạng câu công bố → (ten_goc, bat_dau, ket_thuc).

    Câu chốt buổi → tên rỗng ""; câu công bố → tên bài tách từ câu (NGUYÊN VĂN —
    caller tự chuẩn hoá); nhãn khác (feedback thường) bị bỏ qua.
    """
    ket_qua: list[tuple[str, int, int]] = []
    for det in detections:
        nhan = str(det.get("label", "")).strip()
        sup = det.get("support") or [0, 0]
        bat_dau, ket_thuc = int(sup[0]), int(sup[1])
        if nhan.lower() == CUM_KET_THUC:
            ket_qua.append(("", bat_dau, ket_thuc))
            continue
        m = RE_CONG_BO.match(nhan)
        if m:
            ket_qua.append((m.group(1).strip(), bat_dau, ket_thuc))
    return ket_qua


def chuan_hoa_ten(ten: str) -> str:
    """Chuẩn hoá tên bài để so khớp (chỉ đạo leader D05 lần 3 mục 1a):
    chữ thường → bỏ dấu câu → gọn khoảng trắng → bỏ mạo từ đầu (``the``/``a``/
    ``some``) → số nhiều thành số ít đơn giản (bỏ một chữ ``s`` cuối).
    ``the pushups`` == ``pushups`` == ``pushup``; ``jumping jacks`` → ``jumping jack``.
    """
    ten = ten.lower()
    ten = re.sub(r"[^a-z0-9 ]+", " ", ten)
    ten = re.sub(r"\s+", " ", ten).strip()
    for mao_tu in ("the ", "a ", "some "):
        if ten.startswith(mao_tu):
            ten = ten[len(mao_tu):].strip()
            break
    if ten.endswith("s"):
        ten = ten[:-1]
    return ten


# Câu cùng bài LIÊN TIẾP hở ≤ số khung này → gộp thành MỘT câu công bố (chỉ đạo
# leader D05 lần 3 mục 1c: buổi 0012 có 2 câu JJ hở 1 khung — không được tạo
# đoạn từ khoảng hở giữa chúng).
KHOANG_GOP_CAU = 15

# Đoạn ngắn hơn 1 s (< fps khung) bị bỏ, đếm vào stats theo lý do (mục 1d).
LY_DO_QUA_NGAN = "quá ngắn (<1 s)"


def tach_doan_chi_tiet(
    transitions: Sequence[dict],
    tong_khung: int = 0,
    feedback: Sequence[dict] | None = None,
    fps: float = 30.0,
) -> tuple[list[tuple[str, int, int]], dict]:
    """Dẫn xuất đoạn bài tập của một buổi QEVD — trả về ``(doan, thong_tin)``.

    Ranh giới lấy từ CẢ ``transitions`` VÀ ``feedback`` (feedback_events); quy tắc
    (chỉ đạo leader D05 lần 3 mục 1):
    a. tên chuẩn hoá bằng ``chuan_hoa_ten`` trước khi so;
    b. câu nhắc tên BÀI ĐANG LÀM = tiếp tục — KHÔNG cắt; chỉ câu nêu bài KHÁC hoặc
       câu chốt buổi mới mở ranh giới;
    c. câu cùng bài liên tiếp hở ≤ ``KHOANG_GOP_CAU`` khung → gộp thành một câu
       công bố (không tạo đoạn từ khoảng hở giữa chúng);
    d. đoạn ngắn hơn 1 s (< ``fps`` khung) bị bỏ, đếm vào ``doan_bi_bo`` theo lý do.

    ``thong_tin``: ``co_cau_chot`` (bool), ``so_doan_truoc_loc``, ``doan_bi_bo``
    (map lý do → số). Đoạn trả về ``(ten_chuan_hoa, bat_dau, ket_thuc)`` cho MỌI
    tên (kể cả không thuộc BO_LOP_QEVD — caller tự lọc).
    """
    ung_cu = _doc_ranh_gioi(transitions) + _doc_ranh_gioi(feedback or [])
    ung_cu = [
        (chuan_hoa_ten(ten) if ten else ten, bat_dau, ket_thuc)
        for ten, bat_dau, ket_thuc in ung_cu
    ]
    ung_cu.sort(key=lambda x: x[1])  # phòng thủ: ranh giới phải theo thứ tự thời gian
    # (c) gộp câu CÙNG TÊN liên tiếp hở ≤ KHOANG_GOP_CAU (gồm cả giao nhau/hở âm)
    da_gop: list[tuple[str, int, int]] = []
    for ten, bat_dau, ket_thuc in ung_cu:
        if da_gop and da_gop[-1][0] == ten and bat_dau - da_gop[-1][2] <= KHOANG_GOP_CAU:
            ten_cu, bd_cu, kt_cu = da_gop[-1]
            da_gop[-1] = (ten_cu, bd_cu, max(kt_cu, ket_thuc))
        else:
            da_gop.append((ten, bat_dau, ket_thuc))
    # (b) dựng đoạn: cùng tên = tiếp tục; khác tên / câu chốt = ranh giới
    truoc_loc: list[tuple[str, int, int]] = []
    hien_tai: str | None = None
    bat_dau = 0
    co_cau_chot = False
    for ten, bat_dau_ranh, ket_thuc_ranh in da_gop:
        if not ten:  # câu chốt buổi — kết thúc đoạn đang mở
            co_cau_chot = True
            if hien_tai is not None and bat_dau_ranh > bat_dau:
                truoc_loc.append((hien_tai, bat_dau, bat_dau_ranh))
            hien_tai = None
            continue
        if ten == hien_tai:
            continue  # lời nhắc tiếp tục bài đang làm — không phải ranh giới
        if hien_tai is not None and bat_dau_ranh > bat_dau:
            truoc_loc.append((hien_tai, bat_dau, bat_dau_ranh))
        hien_tai = ten
        bat_dau = ket_thuc_ranh  # bài kế bắt đầu sau khi câu công bố kết thúc
    if hien_tai is not None and tong_khung > bat_dau:
        truoc_loc.append((hien_tai, bat_dau, tong_khung))  # thiếu câu chốt → hết video
    # (d) lọc đoạn quá ngắn
    doan: list[tuple[str, int, int]] = []
    bi_bo: dict[str, int] = {}
    for ten, bd, kt in truoc_loc:
        if kt - bd < fps:
            bi_bo[LY_DO_QUA_NGAN] = bi_bo.get(LY_DO_QUA_NGAN, 0) + 1
        else:
            doan.append((ten, bd, kt))
    return doan, {
        "co_cau_chot": co_cau_chot,
        "so_doan_truoc_loc": len(truoc_loc),
        "doan_bi_bo": bi_bo,
    }


def tach_doan(
    transitions: Sequence[dict],
    tong_khung: int = 0,
    feedback: Sequence[dict] | None = None,
    fps: float = 30.0,
) -> list[tuple[str, int, int]]:
    """Bản gọn của ``tach_doan_chi_tiet`` — chỉ trả danh sách đoạn (đã lọc quá ngắn)."""
    return tach_doan_chi_tiet(transitions, tong_khung, feedback, fps)[0]


# Hướng lưu video QEVD (A06): xem tay 1 khung đầu buổi của CẢ 74 buổi
# (reports/figures/a06_qevd_huong.jpg) — buổi mã < 0145 (45 buổi, phòng nền trắng)
# lưu NẰM NGANG, đầu người ở mép TRÁI; buổi mã ≥ 0145 (29 buổi, phòng vách xám) đứng
# thẳng. File mp4 không có metadata xoay nên OpenCV không tự sửa → ghi góc vào manifest.
MA_BUOI_DUNG_THANG_TU = 145
GOC_XOAY_BUOI_NGANG = 90  # xoay 90° chiều kim đồng hồ: mép trái (đầu) → mép trên


def xoay_qevd(video_id: str) -> int:
    """Góc xoay (độ, chiều kim đồng hồ) đưa khung buổi QEVD về người đứng thẳng."""
    try:
        so = int(video_id)
    except ValueError as loi:
        raise ValueError(f"video_id QEVD phải là số, nhận {video_id!r}") from loi
    return 0 if so >= MA_BUOI_DUNG_THANG_TU else GOC_XOAY_BUOI_NGANG


# Đoạn nghỉ ngắn hơn số giây này bị bỏ — bằng độ dài cửa sổ nhận dạng (win_s = 2 s).
NGHI_TOI_THIEU_S = 2.0


def tach_doan_nghi(
    transitions: Sequence[dict],
    tong_khung: int,
    feedback: Sequence[dict] | None = None,
    fps: float = 30.0,
    toi_thieu_s: float = NGHI_TOI_THIEU_S,
) -> list[tuple[str, int, int]]:
    """Đoạn "không tập" của một buổi QEVD: ``[(ten, bat_dau, ket_thuc), ...]``.

    - ``nghi_dau``: [0, khung BẮT ĐẦU câu công bố bài đầu tiên) — người đi vào vị trí,
      đứng chờ; chưa nghe tên bài nên chưa tập.
    - ``nghi_cuoi``: [khung KẾT THÚC câu chốt buổi, hết video) — lấy sau khi câu chốt
      nói xong (không lấy từ đầu câu) để bỏ ~1–2 s người còn làm nốt động tác.
      Câu chốt phải đứng sau mọi câu công bố; không có câu chốt → không có đoạn cuối.
    - Khoảng chuyển bài giữa buổi (~2 s) KHÔNG lấy: quá ngắn, người còn đang thở dốc/
      chuyển tư thế (quyết định người dùng 2026-11-26: chỉ đoạn nghỉ đầu/cuối).
    - Đoạn ngắn hơn ``toi_thieu_s`` giây bị bỏ.
    """
    ranh = sorted(
        _doc_ranh_gioi(transitions) + _doc_ranh_gioi(feedback or []), key=lambda x: x[1]
    )
    cong_bo = [r for r in ranh if r[0]]
    chot = [r for r in ranh if not r[0]]
    doan: list[tuple[str, int, int]] = []
    if cong_bo:
        doan.append(("nghi_dau", 0, cong_bo[0][1]))
    if chot and tong_khung > 0:
        cau_chot = chot[-1]
        if not cong_bo or cau_chot[1] >= cong_bo[-1][2]:
            doan.append(("nghi_cuoi", cau_chot[2], tong_khung))
    toi_thieu = toi_thieu_s * fps
    return [(ten, bd, kt) for ten, bd, kt in doan if kt - bd >= toi_thieu]


def _doc_cac_buoi(root, samples_json) -> tuple[Path, list[dict]]:
    goc = Path(root) if root is not None else raw_dir(NGUON_QEVD)
    file_nhan = Path(samples_json) if samples_json is not None else goc / "samples.json"
    with file_nhan.open("r", encoding="utf-8") as f:
        du_lieu = json.load(f)
    return file_nhan, (du_lieu["samples"] if isinstance(du_lieu, dict) else du_lieu)


def build_records_qevd_nghi(
    root: str | Path | None = None, samples_json: str | Path | None = None
) -> list[ClipRecord]:
    """Bản ghi lớp ``khong_tap`` từ đoạn nghỉ đầu/cuối mỗi buổi QEVD (A06).

    variant = ``nghi_dau`` / ``nghi_cuoi``; group = buổi (cùng quy ước với
    build_records_qevd để đoạn nghỉ và đoạn tập của cùng buổi luôn cùng fold);
    rotate theo ``xoay_qevd``. clip_id = ``qualcomm_fitcoach_qevd:<vid>:nghi:<bắt>-<kết>``.
    """
    file_nhan, cac_mau = _doc_cac_buoi(root, samples_json)
    records: list[ClipRecord] = []
    for mau in cac_mau:
        vid = str(mau.get("video_id", "")).strip()
        if not vid:
            raise ValueError(f"Mẫu QEVD thiếu video_id trong {file_nhan}")
        meta = mau.get("metadata") or {}
        fps = float(meta.get("frame_rate") or 0.0)
        tong_khung = int(meta.get("total_frame_count") or 0)
        if fps <= 0 or tong_khung <= 0:
            raise ValueError(f"Buổi '{vid}' thiếu metadata frame_rate/total_frame_count")
        chuyen = ((mau.get("transitions") or {}).get("detections")) or []
        phan_hoi = ((mau.get("feedback_events") or {}).get("detections")) or []
        for ten, bat_dau, ket_thuc in tach_doan_nghi(chuyen, tong_khung, phan_hoi, fps):
            records.append(
                ClipRecord(
                    clip_id=f"{NGUON_QEVD}:{vid}:nghi:{bat_dau}-{ket_thuc}",
                    source=NGUON_QEVD,
                    label=LOP_KHONG_TAP,
                    variant=ten,
                    group=f"qevd:{vid}",
                    path=f"raw/{NGUON_QEVD}/{mau.get('filepath') or f'data/{vid}.mp4'}",
                    fps=fps,
                    n_frames=ket_thuc - bat_dau,
                    width=int(meta.get("frame_width") or 0),
                    height=int(meta.get("frame_height") or 0),
                    has_keypoints=False,
                    official_split="",
                    frame_start=bat_dau,
                    frame_end=ket_thuc,
                    rotate=xoay_qevd(vid),
                )
            )
    return records


def build_records_qevd(
    root: str | Path | None = None, samples_json: str | Path | None = None
) -> list[ClipRecord]:
    """Bản ghi QEVD: mỗi đoạn bài tập thuộc 4 lớp chính = một ClipRecord.

    ``samples_json`` mặc định ``raw/qualcomm_fitcoach_qevd/samples.json`` (bản
    xuất FiftyOne: ``{"samples": [...]}``). Ranh giới đoạn lấy từ CẢ ``transitions``
    VÀ ``feedback_events`` (loại trùng — xem tach_doan). fps/width/height lấy từ
    metadata video của từng buổi; thiếu metadata → ValueError (không suy đoán).
    Mỗi bản ghi có frame_start/frame_end = khoảng khung thật của đoạn (loader đọc
    2 cột này để chỉ trích đúng đoạn, không đọc cả buổi).
    clip_id = ``qualcomm_fitcoach_qevd:<video_id>:<bắt>-<kết>`` (mã khung,
    ổn định khi thêm tên bài mới vào BO_LOP_QEVD).
    """
    goc = Path(root) if root is not None else raw_dir(NGUON_QEVD)
    file_nhan = Path(samples_json) if samples_json is not None else goc / "samples.json"
    with file_nhan.open("r", encoding="utf-8") as f:
        du_lieu = json.load(f)
    cac_mau = du_lieu["samples"] if isinstance(du_lieu, dict) else du_lieu
    records: list[ClipRecord] = []
    for mau in cac_mau:
        vid = str(mau.get("video_id", "")).strip()
        if not vid:
            raise ValueError(f"Mẫu QEVD thiếu video_id trong {file_nhan}")
        meta = mau.get("metadata") or {}
        fps = float(meta.get("frame_rate") or 0.0)
        if fps <= 0:
            raise ValueError(f"Buổi '{vid}' thiếu metadata.frame_rate hợp lệ")
        rong = int(meta.get("frame_width") or 0)
        cao = int(meta.get("frame_height") or 0)
        tong_khung = int(meta.get("total_frame_count") or 0)
        duong_video = mau.get("filepath") or f"data/{vid}.mp4"
        chuyen = ((mau.get("transitions") or {}).get("detections")) or []
        phan_hoi = ((mau.get("feedback_events") or {}).get("detections")) or []
        doan, _tt = tach_doan_chi_tiet(chuyen, tong_khung, phan_hoi, fps=fps)
        for ten, bat_dau, ket_thuc in doan:
            if ten not in BO_LOP_QEVD:
                continue  # bài ngoài 4 lớp chính (high knees, toe touchers...)
            label, variant = BO_LOP_QEVD[ten]
            records.append(
                ClipRecord(
                    clip_id=f"{NGUON_QEVD}:{vid}:{bat_dau}-{ket_thuc}",
                    source=NGUON_QEVD,
                    label=label,
                    variant=variant,
                    group=f"qevd:{vid}",  # một buổi = một người quay (subject gốc không công bố)
                    path=f"raw/{NGUON_QEVD}/{duong_video}",
                    fps=fps,
                    n_frames=ket_thuc - bat_dau,
                    width=rong,
                    height=cao,
                    has_keypoints=False,
                    official_split="",
                    # đoạn cắt thật — loader/extract_keypoints đọc 2 cột này để
                    # KHÔNG đọc cả buổi video cho mỗi nhãn (phản hồi checker D05)
                    frame_start=bat_dau,
                    frame_end=ket_thuc,
                    rotate=xoay_qevd(vid),  # A06: 45/74 buổi lưu nằm ngang
                )
            )
    return records


# --------------------------------------------------------------- Sana ----


def _dem_dong_csv(file: Path) -> int:
    """Số dòng dữ liệu của CSV (trừ header); rỗng → ValueError."""
    with file.open("r", encoding="utf-8", newline="") as f:
        doc = csv.reader(f)
        so = sum(1 for _ in doc) - 1
    if so <= 0:
        raise ValueError(f"CSV không có dòng dữ liệu: {file}")
    return so


def build_records_sana(root: str | Path | None = None) -> list[ClipRecord]:
    """Bản ghi Sana: mỗi CSV thuộc 4 lớp chính = một ClipRecord (fps = 10 README).

    Chỉ nhận CSV nằm trong ``sana-csv/<lớp>[/<lớp con>]/``; thư mục lớp không
    thuộc LOP_CHINH bị bỏ qua (dataset có 16 lớp, chỉ plank/pushup/squat dùng được).
    Person không xác định → group = clip_id (hạn chế ghi trong docstring đầu module).
    """
    goc = Path(root) if root is not None else raw_dir(NGUON_SANA)
    thu_csv = goc / "sana-csv"
    if not thu_csv.is_dir():
        raise FileNotFoundError(f"Thiếu thư mục {thu_csv} — chạy fetch_plank.py trước")
    records: list[ClipRecord] = []
    for file in sorted(thu_csv.rglob("*.csv")):
        phan_tu = file.relative_to(thu_csv).parts  # (lớp, [lớp con], tên.csv)
        if len(phan_tu) < 2:
            raise ValueError(f"CSV không nằm trong thư mục lớp: {file}")
        lop_goc = phan_tu[0]
        if lop_goc not in LOP_CHINH:
            continue
        variant = phan_tu[1] if len(phan_tu) > 2 else ""
        duong_tuong_doi = "/".join(phan_tu)
        clip_id = f"{NGUON_SANA}:{'/'.join(phan_tu[:-1])}:{file.stem}"
        records.append(
            ClipRecord(
                clip_id=clip_id,
                source=NGUON_SANA,
                label=lop_goc,
                variant=variant,
                group=clip_id,  # mỗi clip một nhóm — xem hạn chế ở docstring đầu module
                path=f"raw/{NGUON_SANA}/sana-csv/{duong_tuong_doi}",
                fps=FPS_SANA,
                n_frames=_dem_dong_csv(file),
                width=0,  # không có video — không đo được khung hình
                height=0,
                has_keypoints=False,  # CSV chỉ có góc khớp, không có toạ độ 2D
                official_split="",
            )
        )
    return records


def build_records(
    nguon: str, root: str | Path | None = None, samples_json: str | Path | None = None
) -> list[ClipRecord]:
    """Bản ghi của một nguồn plank: 'qualcomm_fitcoach_qevd' hoặc 'sana_pose_landmarks'."""
    if nguon == NGUON_QEVD:
        return build_records_qevd(root, samples_json)
    if nguon == NGUON_SANA:
        return build_records_sana(root)
    raise ValueError(f"nguon không biết: '{nguon}' — hợp lệ: {DANH_SACH_NGUON}")
