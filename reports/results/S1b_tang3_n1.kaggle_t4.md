# S1b_tang3_n1 — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2456 ± 0.1611 ± 0.0892 | 0.0922 ± 0.0529 ± 0.0293 | 4.5 |
| centroid | 0.8228 ± 0.0963 ± 0.0533 | 0.8238 ± 0.1007 ± 0.0558 | 4.3 |
| knn | 0.9090 ± 0.0437 ± 0.0242 | 0.9029 ± 0.0452 ± 0.0250 | 5.5 |
| rf | 0.8957 ± 0.0478 ± 0.0265 | 0.8913 ± 0.0501 ± 0.0277 | 117.7 |
| gru | 0.8142 ± 0.0971 ± 0.0538 | 0.8079 ± 0.0933 ± 0.0517 | 195.5 |
| lstm | 0.8286 ± 0.1044 ± 0.0578 | 0.8273 ± 0.1062 ± 0.0588 | 198.1 |
| tcn | 0.8606 ± 0.0704 ± 0.0390 | 0.8615 ± 0.0774 ± 0.0428 | 252.4 |
| transformer | 0.8884 ± 0.0542 ± 0.0300 | 0.8826 ± 0.0594 ± 0.0329 | 495.7 |
| stgcn | 0.7992 ± 0.1352 ± 0.0748 | 0.7949 ± 0.1327 ± 0.0735 | 1514.6 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1045 ± 0.0490 | 0.2121 ± 0.0717 | 0.0109 ± 0.0421 | 0.0769 ± 0.2773 | 0.9333 ± 0.2582 |
| centroid | 0.7391 ± 0.1369 | 0.7573 ± 0.2030 | 0.8894 ± 0.0740 | 0.2215 ± 0.1734 | 0.1657 ± 0.1100 |
| knn | 0.8151 ± 0.1030 | 0.8347 ± 0.0962 | 0.9499 ± 0.0506 | 0.1726 ± 0.1038 | 0.1318 ± 0.1198 |
| rf | 0.8427 ± 0.0890 | 0.8351 ± 0.0817 | 0.9407 ± 0.0567 | 0.0747 ± 0.0987 | 0.1377 ± 0.1141 |
| gru | 0.7501 ± 0.1185 | 0.7488 ± 0.1508 | 0.8584 ± 0.0934 | 0.1938 ± 0.1762 | 0.1408 ± 0.1145 |
| lstm | 0.7776 ± 0.1156 | 0.7633 ± 0.1332 | 0.8740 ± 0.1004 | 0.1502 ± 0.1669 | 0.1656 ± 0.1286 |
| tcn | 0.8100 ± 0.1160 | 0.7942 ± 0.1465 | 0.9163 ± 0.0631 | 0.1551 ± 0.1405 | 0.1167 ± 0.1180 |
| transformer | 0.8280 ± 0.0894 | 0.8374 ± 0.1038 | 0.9152 ± 0.0680 | 0.1059 ± 0.0798 | 0.1052 ± 0.0938 |
| stgcn | 0.7451 ± 0.1431 | 0.6872 ± 0.1973 | 0.8854 ± 0.0943 | 0.3317 ± 0.2274 | 0.1348 ± 0.1130 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 50/900.0/1450 |
| lstm | 28164 | 1500/1500.0/1500 | 50/843.333/1500 |
| tcn | 15268 | 1500/1500.0/1500 | 250/746.667/1250 |
| transformer | 70020 | 1500/1500.0/1500 | 100/840.0/1450 |
| stgcn | 92644 | 1500/1500.0/1500 | 150/696.667/1350 |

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
