# S1c_tang3_n1 — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `d068957392755109…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3023 ± 0.1395 ± 0.0772 | 0.1124 ± 0.0370 ± 0.0205 | 2.8 |
| centroid | 0.7997 ± 0.0968 ± 0.0536 | 0.8026 ± 0.0928 ± 0.0514 | 3.2 |
| knn | 0.9039 ± 0.0406 ± 0.0225 | 0.9033 ± 0.0391 ± 0.0217 | 4.4 |
| rf | 0.8854 ± 0.0452 ± 0.0250 | 0.8854 ± 0.0451 ± 0.0250 | 45.0 |
| gru | 0.8410 ± 0.0398 ± 0.0221 | 0.8356 ± 0.0485 ± 0.0268 | 104.7 |
| lstm | 0.8122 ± 0.0743 ± 0.0411 | 0.8092 ± 0.0782 ± 0.0433 | 111.5 |
| tcn | 0.8564 ± 0.0674 ± 0.0373 | 0.8523 ± 0.0751 ± 0.0416 | 202.6 |
| transformer | 0.8833 ± 0.0527 ± 0.0292 | 0.8797 ± 0.0624 ± 0.0345 | 309.2 |
| stgcn | 0.8079 ± 0.0922 ± 0.0511 | 0.8067 ± 0.0913 ± 0.0506 | 1878.2 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1278 ± 0.0278 | 0.2558 ± 0.1202 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7068 ± 0.0978 | 0.7041 ± 0.1607 | 0.8697 ± 0.1110 | 0.2549 ± 0.1900 | 0.1694 ± 0.0949 |
| knn | 0.7964 ± 0.0898 | 0.8605 ± 0.1066 | 0.9493 ± 0.0497 | 0.1737 ± 0.1247 | 0.1464 ± 0.1085 |
| rf | 0.8287 ± 0.0802 | 0.8419 ± 0.0929 | 0.9313 ± 0.0571 | 0.0855 ± 0.1004 | 0.1392 ± 0.0892 |
| gru | 0.7737 ± 0.0417 | 0.8283 ± 0.0889 | 0.8336 ± 0.0949 | 0.1436 ± 0.1027 | 0.1561 ± 0.1037 |
| lstm | 0.7249 ± 0.0858 | 0.7377 ± 0.1276 | 0.8421 ± 0.1248 | 0.2018 ± 0.1660 | 0.1805 ± 0.1083 |
| tcn | 0.7759 ± 0.0800 | 0.8033 ± 0.1389 | 0.8831 ± 0.1156 | 0.1808 ± 0.1423 | 0.1192 ± 0.0777 |
| transformer | 0.8102 ± 0.0737 | 0.8647 ± 0.0930 | 0.8905 ± 0.0998 | 0.1335 ± 0.0983 | 0.1188 ± 0.0810 |
| stgcn | 0.7592 ± 0.1028 | 0.7534 ± 0.1696 | 0.8812 ± 0.0734 | 0.2249 ± 0.1971 | 0.1400 ± 0.1167 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 150/706.667/1500 |
| lstm | 28164 | 1500/1500.0/1500 | 100/630.0/1400 |
| tcn | 15268 | 1500/1500.0/1500 | 50/766.667/1400 |
| transformer | 70020 | 1500/1500.0/1500 | 100/876.667/1500 |
| stgcn | 92644 | 1500/1500.0/1500 | 50/950.0/1400 |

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
