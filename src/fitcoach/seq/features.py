"""Đặc trưng chuỗi keypoint: chuẩn hoá xương, góc, vận tốc, cửa sổ, lật nhất quán.

Đầu vào chuẩn: ``kps`` hình (T, 17, 3) = (x, y, độ tin cậy) theo thứ tự
``fitcoach.pose.keypoints.COCO17``, toạ độ pixel ảnh gốc; ``fps`` của clip.

Quyết định thiết kế (ghi rõ cho báo cáo / checker):

- ``build_features`` LUÔN chuẩn hoá trước (``normalize_skeleton``: tâm = giữa
  hông, chia trung vị chiều dài thân của clip) → đặc trưng bất biến với tịnh
  tiến và co giãn ảnh (đề xuất 03 §2a).
- Góc lấy từ ``joint_angles`` + ``trunk_inclination`` tính trên khung xương ĐÃ
  chuẩn hoá, chia 180 để về [0, 1] (ghi rõ ở đây và trong ``feature_names``:
  giá trị = số độ / 180).
- ``vel`` = vận tốc của TOÀN BỘ đặc trưng coords+angles:
  ``vel[t] = (feat[t] - feat[t-1]) * fps``, khung đầu = 0 (SUY LUẬN: phiếu và
  đề xuất 03 §2c nói "vận tốc của (a)/(b)" nhưng không liệt kê cột — gồm cả góc
  vì đếm rep sau này cần vận tốc góc).
- ``flip_features`` = đảo dấu cột x + đổi cặp trái ↔ phải (khớp, góc, vel) theo
  tên cột, khớp công thức ``build_features(flip_keypoints(kps, w))`` (đề xuất
  03 §2: "đảo dấu x và đổi cặp khớp/cặp góc trái ↔ phải").
- NaN: góc = NaN khi một khớp trong bộ 3 thiếu tin cậy (< 0.3) → caller nên
  gọi ``fill_gaps`` trước để nội suy khoảng thiếu ngắn.
"""

from __future__ import annotations

import numpy as np

from fitcoach.pose.keypoints import (
    ANGLE_DEFS,
    ANGLE_FLIP_PAIRS,
    COCO17,
    FLIP_PAIRS,
    flip_keypoints,
    joint_angles,
    trunk_inclination,
)

__all__ = [
    "fill_gaps",
    "normalize_skeleton",
    "build_features",
    "sliding_windows",
    "flip_features",
]

# Các nhóm đặc trưng theo kind — thứ tự cột ổn định.
_NHOM_KIND: dict[str, tuple[str, ...]] = {
    "coords": ("coords",),
    "angles": ("angles",),
    "coords+angles": ("coords", "angles"),
    "coords+angles+vel": ("coords", "angles", "vel"),
}

# Tên khớp ↔ tên khớp đối xứng trái/phải (từ FLIP_PAIRS).
_DOI_TEN_KHOP: dict[str, str] = {}
for _i, _j in FLIP_PAIRS:
    _DOI_TEN_KHOP[COCO17[_i]] = COCO17[_j]
    _DOI_TEN_KHOP[COCO17[_j]] = COCO17[_i]

# Tên góc ↔ tên góc đối xứng trái/phải (cả hai chiều).
_DOI_TEN_GOC: dict[str, str] = {}
for _a, _b in ANGLE_FLIP_PAIRS:
    _DOI_TEN_GOC[_a] = _b
    _DOI_TEN_GOC[_b] = _a


def _kiem_tra_kps(kps: np.ndarray) -> np.ndarray:
    """Kiểm tra hình (T, 17, 3), T ≥ 1; trả về mảng float64 mới."""
    kps = np.asarray(kps, dtype=np.float64)
    if kps.ndim != 3 or kps.shape[1:] != (17, 3):
        raise ValueError(f"kps phải có hình (T, 17, 3), nhận được {kps.shape}")
    if kps.shape[0] < 1:
        raise ValueError("chuỗi keypoint rỗng (T = 0)")
    return kps


def fill_gaps(kps: np.ndarray, min_conf: float = 0.3, max_gap: int = 5) -> np.ndarray:
    """Nội suy tuyến tính khoảng thiếu NGẮN của từng khớp.

    - Thiếu = độ tin cậy (cột 2) < ``min_conf``.
    - Khoảng thiếu liên tục [a..b] được nội suy x, y tuyến tính giữa hai khung
      hợp lệ kề (a-1, b+1) khi ``(b - a + 1) ≤ max_gap``; khoảng ở ĐẦU/CUỐI
      chuỗi (thiếu một trong hai láng giềng) hoặc dài hơn ``max_gap`` giữ nguyên.
    - Độ tin cậy điền = ``min(tin cậy hai khung kề)`` — giá trị nội suy mang
      tin cậy của nguồn yếu hơn nhưng vẫn ≥ min_conf để tính góc sau này.
    - Trả về mảng MỚI (float64), không thay đổi mảng đầu vào.
    """
    kps = _kiem_tra_kps(kps)
    ket_qua = kps.copy()
    T = kps.shape[0]
    for j in range(17):
        thieu = kps[:, j, 2] < min_conf
        if not thieu.any():
            continue
        t = 0
        while t < T:
            if not thieu[t]:
                t += 1
                continue
            a = t
            while t < T and thieu[t]:
                t += 1
            b = t - 1  # khoảng thiếu liên tục [a..b]
            if (b - a + 1) > max_gap or a == 0 or b == T - 1:
                continue
            truoc, sau = a - 1, b + 1
            for c in range(a, b + 1):
                ti_le = (c - truoc) / (sau - truoc)
                ket_qua[c, j, 0] = kps[truoc, j, 0] + ti_le * (
                    kps[sau, j, 0] - kps[truoc, j, 0]
                )
                ket_qua[c, j, 1] = kps[truoc, j, 1] + ti_le * (
                    kps[sau, j, 1] - kps[truoc, j, 1]
                )
                ket_qua[c, j, 2] = min(kps[truoc, j, 2], kps[sau, j, 2])
    return ket_qua


def normalize_skeleton(kps: np.ndarray) -> np.ndarray:
    """Chuẩn hoá khung xương: tâm = giữa hông, chia trung vị chiều dài thân của clip.

    - Tâm mỗi khung = trung điểm hai hông (COCO17: 11, 12); trừ khỏi x, y.
    - Tỉ lệ = MỘT số cho cả clip: trung vị (theo khung) của khoảng cách
      giữa-vai → giữa-hông (chiều dài thân); chia cả x và y.
    - Cột độ tin cậy giữ nguyên.
    - Bất biến với tịnh tiến và co giãn đồng nhất của ảnh (test kiểm chứng).
    - Trả về (T, 17, 3) float64 MỚI; ``ValueError`` nếu chiều dài thân trung vị
      không hữu hạn hoặc ≤ 0 (khung xương suy biến).
    """
    kps = _kiem_tra_kps(kps)
    giua_vai = 0.5 * (kps[:, 5, :2] + kps[:, 6, :2])
    giua_hong = 0.5 * (kps[:, 11, :2] + kps[:, 12, :2])
    chieu_dai_than = np.linalg.norm(giua_vai - giua_hong, axis=1)
    scale = float(np.median(chieu_dai_than))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"chiều dài thân trung vị không hợp lệ ({scale}) — không chuẩn hoá được")
    ket_qua = kps.copy()
    ket_qua[:, :, 0] = (kps[:, :, 0] - giua_hong[:, :1]) / scale
    ket_qua[:, :, 1] = (kps[:, :, 1] - giua_hong[:, 1:2]) / scale
    return ket_qua


def build_features(kps: np.ndarray, fps: float, kind: str) -> tuple[np.ndarray, list[str]]:
    """Dựng ma trận đặc trưng (T, F) float32 + danh sách tên cột.

    kind ∈ {"coords", "angles", "coords+angles", "coords+angles+vel"}:

    - ``coords``: toạ độ ĐÃ chuẩn hoá của 17 khớp → 34 cột ``{khớp}_x/_y``.
    - ``angles``: 8 góc khớp theo ``ANGLE_DEFS`` + ``angle_trunk``, mỗi giá trị
      = số độ / 180 → 9 cột trong [0, 1] (NaN khi thiếu tin cậy).
    - ``coords+angles``: nối hai nhóm trên → 43 cột.
    - ``coords+angles+vel``: + vận tốc của cả 43 cột:
      ``vel[t] = (feat[t] - feat[t-1]) * fps``, khung đầu = 0 → 86 cột
      ``vel_{tên}``.

    ``fps`` phải hữu hạn > 0. Trả về ``(feat, feature_names)`` — số cột F =
    ``len(feature_names)``.
    """
    kps = _kiem_tra_kps(kps)
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    if kind not in _NHOM_KIND:
        raise ValueError(f"kind phải thuộc {sorted(_NHOM_KIND)}, nhận {kind!r}")
    nhom = _NHOM_KIND[kind]
    kps_chuan = normalize_skeleton(kps)

    cot: dict[str, np.ndarray] = {}
    ten_ban: list[str] = []
    if "coords" in nhom:
        for i, ten_kp in enumerate(COCO17):
            cot[f"{ten_kp}_x"] = kps_chuan[:, i, 0]
            cot[f"{ten_kp}_y"] = kps_chuan[:, i, 1]
            ten_ban += [f"{ten_kp}_x", f"{ten_kp}_y"]
    if "angles" in nhom:
        goc = joint_angles(kps_chuan)
        for ten_goc in ANGLE_DEFS:
            cot[f"angle_{ten_goc}"] = np.asarray(goc[ten_goc], dtype=np.float64) / 180.0
            ten_ban.append(f"angle_{ten_goc}")
        cot["angle_trunk"] = np.asarray(trunk_inclination(kps_chuan), dtype=np.float64) / 180.0
        ten_ban.append("angle_trunk")

    T = kps.shape[0]
    feat = np.stack([cot[t] for t in ten_ban], axis=1) if ten_ban else np.zeros((T, 0))
    ten = list(ten_ban)
    if "vel" in nhom:
        vel = np.zeros_like(feat)
        vel[1:] = (feat[1:] - feat[:-1]) * float(fps)
        feat = np.concatenate([feat, vel], axis=1)
        ten += [f"vel_{t}" for t in ten_ban]
    return feat.astype(np.float32), ten


def sliding_windows(
    feat: np.ndarray, fps: float, win_s: float = 2.0, hop_s: float = 0.5
) -> tuple[np.ndarray, list[int]]:
    """Cắt chuỗi đặc trưng thành cửa sổ trượt → ``(cửa_sổ (N, W, F), chỉ_số_bắt_đầu)``.

    - ``W = round(win_s * fps)``, bước = ``round(hop_s * fps)`` (làm tròn kiểu
      Python: half-even — 12.5 → 12; ghi rõ để tái lập).
    - Công thức số cửa sổ: ``N = 0`` nếu ``T < W``, ngược lại
      ``N = 1 + (T - W) // bước``; cửa sổ thứ i bắt đầu tại ``i * bước`` và
      phủ đúng ``W`` khung liên tiếp.
    - ``T < W`` → trả về mảng rỗng hình (0, W, F) và danh sách rỗng.
    """
    feat = np.asarray(feat)
    if feat.ndim != 2:
        raise ValueError(f"feat phải hình (T, F), nhận được {feat.shape}")
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps phải hữu hạn và > 0, nhận {fps}")
    W = int(round(win_s * fps))
    buoc = int(round(hop_s * fps))
    if W <= 0 or buoc <= 0:
        raise ValueError(f"win_s/hop_s quá nhỏ cho fps={fps} (W={W}, bước={buoc})")
    T = feat.shape[0]
    if T < W:
        return np.zeros((0, W, feat.shape[1]), dtype=np.float32), []
    bat_dau = list(range(0, T - W + 1, buoc))
    cua_so = np.stack([feat[s : s + W] for s in bat_dau], axis=0).astype(np.float32)
    return cua_so, bat_dau


def _doi_cot(ten: str, vi_tri: dict[str, int]) -> tuple[int, float]:
    """Cột đối xứng của một cột đặc trưng khi lật ngang + dấu cần nhân.

    Quy tắc (đề xuất 03 §2: "đảo dấu x và đổi cặp khớp/cặp góc trái ↔ phải"):
    - ``{khớp}_x`` → cột ``{khớp đối}_x`` nhân **−1** (đảo dấu x);
    - ``{khớp}_y`` → cột ``{khớp đối}_y`` nhân +1;
    - khớp không đối xứng (nose) → giữ cột của chính nó (x vẫn đảo dấu);
    - ``angle_l_xxx`` ↔ ``angle_r_xxx`` nhân +1 (độ lớn góc bất biến với lật);
    - ``angle_trunk`` giữ nguyên (độ lớn, unsigned);
    - ``vel_{...}`` áp cùng quy tắc cho phần đuôi (vel x bị đảo dấu).
    """
    tien_to = ""
    goc = ten
    if ten.startswith("vel_"):
        tien_to = "vel_"
        goc = ten[len("vel_") :]
    for ten_kp in COCO17:
        # nose (0) không có cặp đối xứng trong FLIP_PAIRS → đối xứng của nó là chính nó
        doi_kp = _DOI_TEN_KHOP.get(ten_kp, ten_kp)
        if goc == f"{ten_kp}_x":
            return vi_tri[f"{tien_to}{doi_kp}_x"], -1.0
        if goc == f"{ten_kp}_y":
            return vi_tri[f"{tien_to}{doi_kp}_y"], 1.0
    if goc == "angle_trunk":
        return vi_tri[f"{tien_to}angle_trunk"], 1.0
    if goc.startswith("angle_"):
        ten_goc = goc[len("angle_") :]
        if ten_goc in _DOI_TEN_GOC:
            return vi_tri[f"{tien_to}angle_{_DOI_TEN_GOC[ten_goc]}"], 1.0
    raise KeyError(f"Không biết lật cột đặc trưng: {ten!r}")


def flip_features(feat: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Lật ngang ma trận đặc trưng: đảo dấu cột x, đổi cặp trái ↔ phải.

    Bảo đảm tính nhất quán (test kiểm chứng cho mọi kind, sai số < 1e-5):
    ``build_features(flip_keypoints(kps, w)) ≈ flip_features(build_features(kps))``
    (≈ do sai số làm tròn float của phép lật toạ độ ảnh; chi tiết trong
    ``_doi_cot``). Lật hai lần cho về đúng ma trận ban đầu.
    ``feat``: (..., F) — dùng được cho (T, F) và (N, W, F).
    """
    feat = np.asarray(feat)
    if feat.shape[-1] != len(feature_names):
        raise ValueError(
            f"feat có {feat.shape[-1]} cột nhưng feature_names có {len(feature_names)}"
        )
    vi_tri = {ten: i for i, ten in enumerate(feature_names)}
    if len(vi_tri) != len(feature_names):
        raise ValueError("feature_names có tên trùng nhau")
    F = len(feature_names)
    doi = np.arange(F)
    dau = np.ones(F)
    for i, ten in enumerate(feature_names):
        doi[i], dau[i] = _doi_cot(ten, vi_tri)
    return feat[..., doi] * dau
