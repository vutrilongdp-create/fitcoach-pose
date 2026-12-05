# S1b_tang3_n1 — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2950 ± 0.0889 ± 0.0493 | 0.1123 ± 0.0243 ± 0.0135 | 3.1 |
| centroid | 0.8176 ± 0.0619 ± 0.0343 | 0.8214 ± 0.0574 ± 0.0318 | 3.3 |
| knn | 0.9061 ± 0.0438 ± 0.0242 | 0.9084 ± 0.0412 ± 0.0228 | 4.7 |
| rf | 0.8928 ± 0.0362 ± 0.0200 | 0.8955 ± 0.0327 ± 0.0181 | 47.2 |
| gru | 0.8515 ± 0.0416 ± 0.0231 | 0.8513 ± 0.0470 ± 0.0260 | 114.2 |
| lstm | 0.8269 ± 0.0699 ± 0.0387 | 0.8293 ± 0.0730 ± 0.0404 | 115.5 |
| tcn | 0.8679 ± 0.0457 ± 0.0253 | 0.8691 ± 0.0456 ± 0.0253 | 217.9 |
| transformer | 0.8764 ± 0.0458 ± 0.0253 | 0.8764 ± 0.0459 ± 0.0254 | 328.7 |
| stgcn | 0.8313 ± 0.0735 ± 0.0407 | 0.8315 ± 0.0729 ± 0.0404 | 1878.3 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1280 ± 0.0234 | 0.2172 ± 0.0504 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7153 ± 0.1001 | 0.7265 ± 0.1823 | 0.9013 ± 0.0846 | 0.2467 ± 0.1876 | 0.1618 ± 0.1003 |
| knn | 0.8031 ± 0.0954 | 0.8351 ± 0.0773 | 0.9468 ± 0.0358 | 0.1719 ± 0.1254 | 0.1403 ± 0.1264 |
| rf | 0.8291 ± 0.0792 | 0.8229 ± 0.0510 | 0.9394 ± 0.0354 | 0.0985 ± 0.1046 | 0.1344 ± 0.1057 |
| gru | 0.7877 ± 0.0961 | 0.8162 ± 0.1246 | 0.8766 ± 0.0663 | 0.1627 ± 0.1378 | 0.1278 ± 0.1120 |
| lstm | 0.7509 ± 0.1077 | 0.7330 ± 0.1009 | 0.8851 ± 0.0833 | 0.1860 ± 0.1750 | 0.1738 ± 0.1441 |
| tcn | 0.7948 ± 0.0811 | 0.8166 ± 0.1106 | 0.9036 ± 0.0712 | 0.1686 ± 0.1564 | 0.1207 ± 0.0895 |
| transformer | 0.8133 ± 0.0739 | 0.8123 ± 0.1078 | 0.9103 ± 0.0620 | 0.1416 ± 0.0967 | 0.1162 ± 0.0984 |
| stgcn | 0.7526 ± 0.1192 | 0.6969 ± 0.1348 | 0.9213 ± 0.0526 | 0.3002 ± 0.2029 | 0.1264 ± 0.1243 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 150/696.667/1350 |
| lstm | 28164 | 1500/1500.0/1500 | 50/793.333/1500 |
| tcn | 15268 | 1500/1500.0/1500 | 50/666.667/1500 |
| transformer | 70020 | 1500/1500.0/1500 | 200/780.0/1300 |
| stgcn | 92644 | 1500/1500.0/1500 | 100/770.0/1500 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: tắt.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| qualcomm_fitcoach_qevd|jumpingjack | 1354 | 1324 | 0.049 | 0 |
| qualcomm_fitcoach_qevd|khong_tap | 1980 | 1897 | 0.536 | 0 |
| qualcomm_fitcoach_qevd|pushup | 854 | 804 | 0.226 | 0 |
| qualcomm_fitcoach_qevd|squat | 452 | 452 | 0.142 | 0 |
| ucf101|jumpingjack | 212 | 212 | 0.038 | 0 |
| ucf101|pushup | 216 | 216 | 0.000 | 0 |
| ucf101|squat | 590 | 588 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| qualcomm_fitcoach_qevd / khong_tap / it_nguoi | 9 |
| qualcomm_fitcoach_qevd / pushup / qua_ngan | 1 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / squat / qua_ngan | 2 |
