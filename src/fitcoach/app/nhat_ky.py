"""Nhật ký phiên tập FitCoach — ghi từng khung và tổng kết cuối phiên (APP2_T02).

Chỉ phụ thuộc giao kèo ``fitcoach.app.giao_tiep`` (``KetQuaKhung``, ``SuKienRep``),
chạy được với lõi thật hoặc ``DongCoGia``.

Cách tính chính (ghi rõ để báo cáo kiểm được):

- Thời lượng phiên = ``t`` khung cuối − ``t`` khung đầu (đồng hồ của lõi: video
  = chỉ số khung / fps, webcam = monotonic đã trừ thời gian tạm dừng).
- Thời gian theo nhãn: khoảng giữa hai khung liên tiếp được cộng cho nhãn của
  khung **sau** (nhãn mới nhất trong khoảng đó); tổng các khoảng đúng bằng
  thời lượng phiên.
- Nhịp trung bình mỗi bài = trung bình ``(t_ket_thuc − t_bat_dau)`` của các
  ``SuKienRep`` của bài đó (giây/rep).
- fps xử lý = 1000 / trung bình ``thoi_gian_ms["tong"]`` (ước tính từ thời gian
  xử lý lõi báo mỗi khung; không phải fps render cửa sổ).
- Điểm form (v2, APP2_T03): ``diem_tb_theo_bai`` là trung bình ``diem`` các rep
  ĐÃ chấm (bỏ None — bài chưa có rep chấm thì không có khoá); ``so_lan`` của
  ``loi_hay_gap_theo_bai`` đếm theo SỐ REP chứa lỗi (mỗi lỗi mỗi rep đếm 1 lần,
  không đếm số phần tử trùng trong list ``nhan_xet`` của cùng một rep).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from fitcoach.app.giao_dien import NGUONG_DIEM_TOT
from fitcoach.app.giao_tiep import KetQuaKhung

__all__ = ["NhatKyPhien", "PHIEN_BAN_NHAT_KY"]

# Số phiên bản cấu trúc file JSON nhật ký (tăng khi đổi khoá trong ``tong_ket``).
# v2 (APP2_T03): thêm diem_tb_theo_bai, so_rep_tot_theo_bai, so_rep_chua_cham_theo_bai,
# loi_hay_gap_theo_bai (chấm form của SuKienRep). JSON v1 đọc lại không cần.
PHIEN_BAN_NHAT_KY = 2

# Tên app ghi trong JSON — có dấu tiếng Việt, dùng để kiểm đọc lại nguyên vẹn.
_TEN_APP = "Nhật ký phiên tập FitCoach"


def _sha8_giao_keo() -> str:
    """8 ký tự SHA-256 đầu của file ``giao_tiep.py`` đang chạy — định danh giao kèo."""
    import fitcoach.app.giao_tiep as giao_tiep

    noi_dung = Path(giao_tiep.__file__).read_bytes()
    return hashlib.sha256(noi_dung).hexdigest()[:8]


class NhatKyPhien:
    """Ghi ``KetQuaKhung`` của từng khung, tổng kết và lưu JSON cuối phiên."""

    def __init__(self) -> None:
        self._t_dau: float | None = None
        self._t_cuoi: float | None = None
        self._t_khung_truoc: float | None = None
        self._so_khung = 0
        self._khong_nguoi = 0
        self._thoi_gian_theo_nhan: dict[str, float] = {}
        self._cac_rep: list = []  # list[SuKienRep] (giữ nguyên thứ tự chốt)
        self._ms_theo_khoa: dict[str, list[float]] = {}

    def ghi(self, kq: KetQuaKhung) -> None:
        """Ghi một khung (gọi đúng một lần cho mỗi ``KetQuaKhung`` của phiên)."""
        if self._t_dau is None:
            self._t_dau = kq.t
            self._t_khung_truoc = kq.t
        self._t_cuoi = kq.t
        self._so_khung += 1
        if kq.box is None:
            self._khong_nguoi += 1
        if self._t_khung_truoc is not None:
            khoang = max(0.0, kq.t - self._t_khung_truoc)
            self._thoi_gian_theo_nhan[kq.bai_tap] = (
                self._thoi_gian_theo_nhan.get(kq.bai_tap, 0.0) + khoang
            )
        self._t_khung_truoc = kq.t
        self._cac_rep.extend(kq.rep_moi)
        for khoa, gia_tri in kq.thoi_gian_ms.items():
            self._ms_theo_khoa.setdefault(khoa, []).append(float(gia_tri))

    def tong_ket(self) -> dict:
        """Tổng kết phiên — cấu trúc khoá xem docstring module; phiên rỗng cũng trả dict hợp lệ."""
        thoi_luong = 0.0 if self._t_dau is None else self._t_cuoi - self._t_dau

        tong_rep: dict[str, int] = {}
        nhip: dict[str, list[float]] = {}
        diem_theo_bai: dict[str, list[int | None]] = {}
        loi_theo_bai: dict[str, dict[str, int]] = {}
        for sk in self._cac_rep:
            tong_rep[sk.bai_tap] = tong_rep.get(sk.bai_tap, 0) + 1
            nhip.setdefault(sk.bai_tap, []).append(sk.t_ket_thuc - sk.t_bat_dau)
            diem_theo_bai.setdefault(sk.bai_tap, []).append(sk.diem)
            # Mỗi lỗi đếm tối đa 1 lần mỗi rep (rep kém liệt kê mỗi lỗi một lần).
            for nhan_xet in set(sk.nhan_xet):
                loi_theo_bai.setdefault(sk.bai_tap, {})
                loi_theo_bai[sk.bai_tap][nhan_xet] = (
                    loi_theo_bai[sk.bai_tap].get(nhan_xet, 0) + 1
                )
        nhip_tb = {
            bai: float(np.mean(cac_do_dai)) for bai, cac_do_dai in nhip.items()
        }

        # Chấm form (APP2_T03): điểm trung bình bỏ rep chưa chấm; lỗi sắp giảm
        # dần theo số lần, tối đa 3.
        diem_tb_theo_bai = {
            bai: float(np.mean([d for d in ds if d is not None]))
            for bai, ds in diem_theo_bai.items()
            if any(d is not None for d in ds)
        }
        so_rep_tot_theo_bai = {
            bai: sum(1 for d in ds if d is not None and d >= NGUONG_DIEM_TOT)
            for bai, ds in diem_theo_bai.items()
        }
        so_rep_chua_cham_theo_bai = {
            bai: sum(1 for d in ds if d is None)
            for bai, ds in diem_theo_bai.items()
        }
        loi_hay_gap_theo_bai = {
            bai: [
                [nhan_xet, so_lan]
                for nhan_xet, so_lan
                in sorted(d.items(), key=lambda kv: -kv[1])[:3]
            ]
            for bai, d in loi_theo_bai.items()
        }

        thoi_gian_ms = {
            khoa: {
                "trung_vi": float(np.median(cac_gia_tri)),
                "p90": float(np.percentile(cac_gia_tri, 90)),
            }
            for khoa, cac_gia_tri in self._ms_theo_khoa.items()
        }
        ms_tong = self._ms_theo_khoa.get("tong")
        fps_xu_ly = (
            1000.0 / float(np.mean(ms_tong)) if ms_tong and float(np.mean(ms_tong)) > 0 else None
        )

        return {
            "ten_app": _TEN_APP,
            "phien_ban_nhat_ky": PHIEN_BAN_NHAT_KY,
            "so_khung": self._so_khung,
            "thoi_luong_s": float(thoi_luong),
            "thoi_gian_theo_nhan": dict(self._thoi_gian_theo_nhan),
            "su_kien_rep": [dataclasses.asdict(sk) for sk in self._cac_rep],
            "tong_rep": tong_rep,
            "nhip_tb_s_theo_rep": nhip_tb,
            "ti_le_mat_nguoi": (
                self._khong_nguoi / self._so_khung if self._so_khung > 0 else 0.0
            ),
            "thoi_gian_ms": thoi_gian_ms,
            "fps_xu_ly": fps_xu_ly,
            "diem_tb_theo_bai": diem_tb_theo_bai,
            "so_rep_tot_theo_bai": so_rep_tot_theo_bai,
            "so_rep_chua_cham_theo_bai": so_rep_chua_cham_theo_bai,
            "loi_hay_gap_theo_bai": loi_hay_gap_theo_bai,
        }

    def luu_json(self, duong: str | Path) -> Path:
        """Ghi tổng kết ra JSON UTF-8 (``ensure_ascii=False``), kèm phiên bản giao kèo + thời điểm tạo."""
        du_lieu = self.tong_ket()
        du_lieu["giao_keo"] = {
            "module": "fitcoach.app.giao_tiep",
            "sha256_8": _sha8_giao_keo(),
        }
        du_lieu["tao_luc"] = datetime.now().isoformat(timespec="seconds")
        duong_dan = Path(duong)
        duong_dan.parent.mkdir(parents=True, exist_ok=True)
        with duong_dan.open("w", encoding="utf-8") as tep:
            json.dump(du_lieu, tep, ensure_ascii=False, indent=2)
        return duong_dan
