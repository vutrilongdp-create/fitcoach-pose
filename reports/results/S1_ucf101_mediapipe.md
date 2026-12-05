# S1 — So sánh model nhận dạng trên UCF101 (keypoint MediaPipe, 3 lớp)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip quá ngắn/thiếu cache); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; deterministic: True; NaN thay bằng 0: 76821 giá trị (góc thiếu tin cậy).
- UCF101 hiện chỉ có 3 lớp (squat/pushup/jumpingjack, chưa có plank) — kết quả là 3 lớp.
- Model: mốc đơn giản (majority, centroid, knn, rf) + DL (gru, lstm, tcn, transformer, stgcn).

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3427 ± 0.0191 ± 0.0106 | 0.1701 ± 0.0071 ± 0.0040 | 1.0 |
| centroid | 0.8259 ± 0.1105 ± 0.0612 | 0.8276 ± 0.1087 ± 0.0602 | 0.8 |
| knn | 0.9787 ± 0.0311 ± 0.0172 | 0.9789 ± 0.0303 ± 0.0168 | 1.5 |
| rf | 0.9835 ± 0.0193 ± 0.0107 | 0.9829 ± 0.0206 ± 0.0114 | 7.7 |
| gru | 0.5475 ± 0.1514 ± 0.0838 | 0.4972 ± 0.1821 ± 0.1008 | 36.9 |
| lstm | 0.6748 ± 0.1967 ± 0.1089 | 0.6403 ± 0.2345 ± 0.1299 | 17.6 |
| tcn | 0.9001 ± 0.0744 ± 0.0412 | 0.9062 ± 0.0693 ± 0.0384 | 18.6 |
| transformer | 0.8842 ± 0.0823 ± 0.0456 | 0.8918 ± 0.0749 ± 0.0415 | 182.7 |
| stgcn | 0.7589 ± 0.2160 ± 0.1196 | 0.7302 ± 0.2725 ± 0.1509 | 9198.2 |
