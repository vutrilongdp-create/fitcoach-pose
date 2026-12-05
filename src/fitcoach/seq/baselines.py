"""Baseline đơn giản — mốc so sánh bắt buộc báo cùng model chính (đề xuất 03 §3).

API thống nhất ``fit / predict / predict_proba``; tất cả nhận **cửa sổ**
``(N, W, F)`` và tự chuyển qua ``window_stats`` (mean/std/min/max theo trục
thời gian, **bỏ qua NaN** — cửa sổ có góc NaN từ A01 vẫn cho đặc trưng hữu
hạn). X 2 chiều ``(N, F)`` được coi là thống kê sẵn, dùng trực tiếp.

- ``MajorityBaseline``: đoán lớp nhiều nhất; ``predict_proba`` = tần suất lớp
  trong tập fit (sklearn ``DummyClassifier(strategy="prior")``).
- ``CentroidBaseline``: NearestCentroid trên thống kê cửa sổ; ``predict_proba``
  = softmax(−khoảng cách Euclid tới các tâm) (SUY LUẬN — sklearn
  ``NearestCentroid`` không có predict_proba; chọn softmax khoảng cách, ổn định
  và đơn giản).
- ``KNNBaseline``: kNN (sklearn, có predict_proba riêng).
- ``RFBaseline``: RandomForest trên thống kê cửa sổ; seed mặc định 0 (AGENTS:
  seed cố định).
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

__all__ = [
    "window_stats",
    "MajorityBaseline",
    "CentroidBaseline",
    "KNNBaseline",
    "RFBaseline",
]


def window_stats(windows) -> np.ndarray:
    """Thống kê cửa sổ: ``(N, W, F)`` → ``(N, 4F)`` = [mean, std, min, max] nối cột.

    - ``std`` là độ lệch chuẩn tổng thể (ddof=0) theo trục thời gian (W), từng
      cột đặc trưng độc lập.
    - **NaN được bỏ qua** khi tính (nanmean/nanstd/nanmin/nanmax) — cửa sổ có
      góc NaN từ A01 (khớp conf < 0.3) vẫn cho đặc trưng hữu hạn; cột/khung
      toàn NaN → thống kê 0 (có chủ đích, bỏ warning "empty slice"). Bị checker
      yêu cầu lần giao 1: bản cũ để NaN đi qua làm Centroid/KNN raise
      ``ValueError: Input X contains NaN`` trong khi Majority/RF chạy — hành
      vi không nhất quán.
    - X 2 chiều ``(N, F)`` được coi là thống kê sẵn → chỉ thay NaN còn lại
      bằng 0; sai số chiều → ``ValueError``.
    """
    w = np.asarray(windows, dtype=np.float32)
    if w.ndim == 2:
        return np.where(np.isnan(w), np.float32(0.0), w).astype(np.float32)
    if w.ndim != 3:
        raise ValueError(f"windows phải hình (N, W, F) hoặc (N, F), nhận được {w.shape}")
    with warnings.catch_warnings():
        # cột/khung toàn NaN → nan-statistics trả NaN rồi thay 0 ở dưới (có chủ đích)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        thong_ke = np.concatenate(
            [
                np.nanmean(w, axis=1),
                np.nanstd(w, axis=1),
                np.nanmin(w, axis=1),
                np.nanmax(w, axis=1),
            ],
            axis=1,
        )
    return np.where(np.isnan(thong_ke), np.float32(0.0), thong_ke).astype(np.float32)


class _SklearnBaseline:
    """Lớp gốc: fit/predict/predict_proba — X tự chuyển qua ``window_stats``."""

    def _tao_mo_hinh(self):
        raise NotImplementedError

    def fit(self, X, y) -> "_SklearnBaseline":
        self._mo_hinh = self._tao_mo_hinh()
        self._mo_hinh.fit(window_stats(X), np.asarray(y))
        return self

    def predict(self, X) -> np.ndarray:
        return self._mo_hinh.predict(window_stats(X))

    def predict_proba(self, X) -> np.ndarray:
        return self._mo_hinh.predict_proba(window_stats(X))

    @property
    def classes_(self) -> np.ndarray:
        """Mã lớp ứng với từng cột của ``predict_proba`` (chỉ các lớp có trong tập fit)."""
        return self._mo_hinh.classes_


class MajorityBaseline(_SklearnBaseline):
    """Đoán lớp nhiều nhất trong tập fit (bỏ qua X); proba = tần suất lớp.

    Dùng ``DummyClassifier(strategy="prior")``: predict = lớp có tần suất lớn
    nhất, predict_proba = tần suất các lớp (``most_frequent`` cho proba
    one-hot, không phải tần suất — đo được khi chạy test lần đầu).
    """

    def _tao_mo_hinh(self):
        return DummyClassifier(strategy="prior")


class CentroidBaseline(_SklearnBaseline):
    """NearestCentroid trên thống kê cửa sổ; proba = softmax(−khoảng cách tới tâm)."""

    def fit(self, X, y) -> "CentroidBaseline":
        self._mo_hinh = NearestCentroid()
        self._mo_hinh.fit(window_stats(X), np.asarray(y))
        self.tam_ = np.asarray(self._mo_hinh.centroids_, dtype=np.float64)
        return self

    def predict_proba(self, X) -> np.ndarray:
        s = window_stats(X).astype(np.float64)
        # khoảng cách Euclid tới từng tâm: (N, số lớp)
        d = np.linalg.norm(s[:, None, :] - self.tam_[None, :, :], axis=2)
        e = np.exp(-(d - d.min(axis=1, keepdims=True)))  # trừ min để ổn định số học
        return e / e.sum(axis=1, keepdims=True)


class KNNBaseline(_SklearnBaseline):
    """kNN trên thống kê cửa sổ; mặc định k=5 (sklearn predict_proba gốc)."""

    def __init__(self, n_neighbors: int = 5, **kw):
        self._kw = {"n_neighbors": n_neighbors, **kw}

    def _tao_mo_hinh(self):
        return KNeighborsClassifier(**self._kw)


class RFBaseline(_SklearnBaseline):
    """RandomForest trên thống kê cửa sổ; seed mặc định 0 (có thể truyền lại)."""

    def __init__(self, n_estimators: int = 100, random_state: int = 0, **kw):
        self._kw = {"n_estimators": n_estimators, "random_state": random_state, **kw}

    def _tao_mo_hinh(self):
        return RandomForestClassifier(**self._kw)
