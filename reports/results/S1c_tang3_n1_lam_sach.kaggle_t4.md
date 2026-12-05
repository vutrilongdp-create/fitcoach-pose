# S1c_tang3_n1_lam_sach — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `d068957392755109…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3023 ± 0.1395 ± 0.0772 | 0.1124 ± 0.0370 ± 0.0205 | 3.5 |
| centroid | 0.8174 ± 0.1041 ± 0.0576 | 0.8222 ± 0.0993 ± 0.0550 | 3.6 |
| knn | 0.9154 ± 0.0435 ± 0.0241 | 0.9139 ± 0.0426 ± 0.0236 | 4.4 |
| rf | 0.8899 ± 0.0490 ± 0.0271 | 0.8902 ± 0.0480 ± 0.0266 | 85.4 |
| gru | 0.8424 ± 0.0510 ± 0.0282 | 0.8378 ± 0.0590 ± 0.0327 | 163.8 |
| lstm | 0.8113 ± 0.0765 ± 0.0424 | 0.8123 ± 0.0750 ± 0.0415 | 163.3 |
| tcn | 0.8885 ± 0.0461 ± 0.0255 | 0.8840 ± 0.0463 ± 0.0256 | 217.1 |
| transformer | 0.8630 ± 0.0816 ± 0.0452 | 0.8641 ± 0.0780 ± 0.0432 | 425.1 |
| stgcn | 0.8466 ± 0.0782 ± 0.0433 | 0.8393 ± 0.0820 ± 0.0454 | 1528.9 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1278 ± 0.0278 | 0.2558 ± 0.1202 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7085 ± 0.1201 | 0.7446 ± 0.1836 | 0.8814 ± 0.1120 | 0.2199 ± 0.1862 | 0.1786 ± 0.0978 |
| knn | 0.8141 ± 0.1079 | 0.8709 ± 0.1025 | 0.9601 ± 0.0496 | 0.1192 ± 0.1236 | 0.1518 ± 0.1160 |
| rf | 0.8295 ± 0.0887 | 0.8263 ± 0.0811 | 0.9463 ± 0.0583 | 0.0691 ± 0.0944 | 0.1572 ± 0.1055 |
| gru | 0.7716 ± 0.0795 | 0.8052 ± 0.1206 | 0.8418 ± 0.0928 | 0.1421 ± 0.1235 | 0.1520 ± 0.1128 |
| lstm | 0.7625 ± 0.0634 | 0.7679 ± 0.1173 | 0.8376 ± 0.0990 | 0.1644 ± 0.1678 | 0.1788 ± 0.0970 |
| tcn | 0.8130 ± 0.0802 | 0.8301 ± 0.1214 | 0.9210 ± 0.0461 | 0.1176 ± 0.1047 | 0.1281 ± 0.0885 |
| transformer | 0.8027 ± 0.0873 | 0.8447 ± 0.1194 | 0.8862 ± 0.1027 | 0.1406 ± 0.1180 | 0.1222 ± 0.0968 |
| stgcn | 0.7747 ± 0.1079 | 0.7661 ± 0.1502 | 0.9028 ± 0.0752 | 0.2045 ± 0.1818 | 0.1377 ± 0.1070 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 100/756.667/1500 |
| lstm | 28164 | 1500/1500.0/1500 | 100/846.667/1450 |
| tcn | 15268 | 1500/1500.0/1500 | 150/660.0/1350 |
| transformer | 70020 | 1500/1500.0/1500 | 50/746.667/1350 |
| stgcn | 92644 | 1500/1500.0/1500 | 50/850.0/1500 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: BẬT.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| qualcomm_fitcoach_qevd|jumpingjack | 1354 | 1324 | 0.049 | 65 |
| qualcomm_fitcoach_qevd|khong_tap | 1980 | 1897 | 0.536 | 0 |
| qualcomm_fitcoach_qevd|pushup | 854 | 804 | 0.226 | 182 |
| qualcomm_fitcoach_qevd|squat | 452 | 452 | 0.142 | 64 |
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
