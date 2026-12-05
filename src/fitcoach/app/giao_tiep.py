"""Giao kèo chung giữa lõi app (phiếu APP1) và giao diện (phiếu APP2).

Leader viết file này TRƯỚC khi giao việc, để hai phiên làm song song mà không phụ thuộc nhau:

- APP1 viết ``DongCoApp`` thật (``fitcoach.app.dong_co``): nhận từng khung hình, trả ``KetQuaKhung``.
- APP2 viết giao diện (``fitcoach.app.giao_dien``) chỉ dựa vào ``KetQuaKhung`` và giao thức
  ``DongCo`` bên dưới; khi chưa có lõi thật thì dùng ``DongCoGia`` ở cuối file.

KHÔNG phiếu nào được đổi tên/kiểu các trường đã có. Cần thêm trường → ghi vào mục "Cần leader"
của báo cáo; leader sửa file này trên cả hai nhánh.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

# Nhãn hiển thị khi tầng 3 chưa đủ dữ liệu (chưa đủ 2 s khung hình) hoặc chưa chắc chắn.
NHAN_CHUA_RO = "chua_ro"


@dataclass
class SuKienRep:
    """Một lần lặp vừa hoàn thành (khối đếm chốt lúc quay lại vùng nghỉ)."""

    bai_tap: str          # "squat" | "pushup" | "lunge" | "jumpingjack"
    so_thu_tu: int        # lần lặp thứ mấy của bài này trong phiên, bắt đầu từ 1
    t_bat_dau: float      # giây, theo đồng hồ video
    t_ket_thuc: float     # giây
    # --- Chấm form (thêm 30/11, phiếu APP1_T03). Mặc định = "chưa chấm" để code cũ không vỡ. ---
    diem: int | None = None                                   # điểm form 0–100; None = chưa chấm/không đủ khớp
    nhan_xet: list[str] = field(default_factory=list)          # lỗi bằng tiếng Việt, rỗng = rep tốt
    chi_so: dict[str, float] = field(default_factory=dict)     # số đo của rep, vd {"goc_goi_min": 92.0}
    # APP_T08: độ bao phủ dữ liệu 0–1 của điểm (TB qua tiêu chí: tỉ lệ khung đo được, tiêu chí
    # bị bỏ qua tính 0). Thấp = điểm dựa trên ít dữ liệu. None = chưa chấm.
    bao_phu: float | None = None


@dataclass
class KetQuaKhung:
    """Kết quả của lõi app cho MỘT khung hình."""

    t: float                              # giây, = chỉ_số_khung / fps của nguồn
    box: np.ndarray | None                # (4,) x1, y1, x2, y2 theo pixel ảnh gốc; None = không thấy người
    keypoints: np.ndarray | None          # (17, 3) x, y, độ tin cậy (đã chuẩn hoá 0–1), COCO-17
    bai_tap: str                          # nhãn đã làm mượt; NHAN_CHUA_RO hoặc "khong_tap" hoặc 1 bài
    xac_suat: dict[str, float]            # xác suất đã làm mượt theo lớp (rỗng khi chưa có cửa sổ)
    so_rep: dict[str, int]                # tổng số lần lặp theo bài từ đầu phiên
    rep_moi: list[SuKienRep] = field(default_factory=list)  # rep chốt ĐÚNG ở khung này (thường rỗng)
    thoi_gian_ms: dict[str, float] = field(default_factory=dict)
    # thoi_gian_ms: thời gian xử lý của khung này theo khâu, khoá cố định:
    #   "tang12" (phát hiện + bám + ước lượng khớp), "tang3" (nhận dạng, 0 nếu khung không chạy
    #   cửa sổ), "dem" (khối đếm), "tong" (cả khung, không tính vẽ giao diện).
    #   Tuỳ chọn (APP_T08, chỉ lõi thật): "tang1" (phát hiện + bám) và "tang2" (cắt + pose),
    #   tách từ "tang12" để biết detector hay pose là nút thắt.
    bai_khoa: str | None = None           # bài người dùng đã khoá (chế độ khoá bài); None = tự nhận dạng
    bai_mo_hinh: str | None = None        # nhãn tầng 3 tự đoán (đã làm mượt) — khi khoá, ``bai_tap`` = ``bai_khoa``
    #                                       còn trường này giữ ý kiến của mô hình để giao diện cảnh báo lệch


class DongCo(Protocol):
    """Giao thức mà giao diện dùng. ``DongCoApp`` (APP1) và ``DongCoGia`` đều thoả."""

    def xu_ly(self, frame_bgr: np.ndarray, t: float) -> KetQuaKhung:
        """Xử lý một khung BGR tại thời điểm t (giây, tăng dần trong một phiên)."""
        ...

    def dat_lai(self) -> None:
        """Bắt đầu phiên mới: xoá bộ đệm, bộ bám người, bộ đếm."""
        ...

    def khoa_bai(self, bai_tap: str | None) -> None:
        """Khoá bài (một trong 4 bài) để đếm/chấm theo bài này bất kể tầng 3; None = mở khoá, tự nhận dạng.

        Không xoá số rep đã có. ``dat_lai`` KHÔNG mở khoá (khoá là lựa chọn của người dùng, giữ qua phiên).
        """
        ...


class DongCoGia:
    """Lõi giả để APP2 phát triển và test giao diện khi chưa có lõi thật.

    Người giả đứng giữa khung; cứ mỗi ``chu_ky_s`` giây chốt một rep ``bai_tap``.
    """

    def __init__(self, bai_tap: str = "squat", chu_ky_s: float = 2.0):
        self.bai_tap = bai_tap
        self.chu_ky_s = float(chu_ky_s)
        self._bai_khoa: str | None = None
        self.dat_lai()

    def khoa_bai(self, bai_tap: str | None) -> None:
        self._bai_khoa = bai_tap

    def dat_lai(self) -> None:
        self._dem = 0
        self._t_rep_truoc = 0.0

    def xu_ly(self, frame_bgr: np.ndarray, t: float) -> KetQuaKhung:
        cao, rong = frame_bgr.shape[:2]
        box = np.array([0.35 * rong, 0.1 * cao, 0.65 * rong, 0.95 * cao], dtype=np.float32)
        kps = np.zeros((17, 3), dtype=np.float32)
        kps[:, 0] = np.linspace(box[0], box[2], 17)
        kps[:, 1] = np.linspace(box[1], box[3], 17)
        kps[:, 2] = 0.9
        rep_moi: list[SuKienRep] = []
        if t - self._t_rep_truoc >= self.chu_ky_s:
            self._dem += 1
            # Điểm giả xoay vòng 100 / 72 / 40 để giao diện thử đủ ba màu (tốt / tạm / kém).
            diem = (100, 72, 40)[(self._dem - 1) % 3]
            nhan_xet = [] if diem == 100 else ["Chưa xuống đủ sâu"] if diem == 72 else [
                "Chưa xuống đủ sâu", "Chưa duỗi thẳng hết"]
            rep_moi.append(SuKienRep(self._bai_khoa or self.bai_tap, self._dem, self._t_rep_truoc, t,
                                     diem=diem, nhan_xet=nhan_xet, chi_so={"goc_min": 90.0 + 100 - diem}))
            self._t_rep_truoc = t
        chua_du = t < 2.0
        return KetQuaKhung(
            t=t,
            box=box,
            keypoints=kps,
            bai_tap=self._bai_khoa or (NHAN_CHUA_RO if chua_du else self.bai_tap),
            xac_suat={} if chua_du else {self.bai_tap: 0.9, "khong_tap": 0.1},
            so_rep={self._bai_khoa or self.bai_tap: self._dem},  # lõi giả: một bộ đếm chung, đủ cho test giao diện
            rep_moi=rep_moi,
            thoi_gian_ms={"tang12": 30.0, "tang3": 0.0, "dem": 0.1, "tong": 30.1},
            bai_khoa=self._bai_khoa,
            bai_mo_hinh=NHAN_CHUA_RO if chua_du else self.bai_tap,
        )
