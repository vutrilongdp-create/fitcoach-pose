# S1b_tang3_n1_lam_sach — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2704 ± 0.1791 ± 0.0992 | 0.0990 ± 0.0573 ± 0.0317 | 3.7 |
| centroid | 0.8339 ± 0.0933 ± 0.0517 | 0.8332 ± 0.1004 ± 0.0556 | 3.7 |
| knn | 0.9219 ± 0.0348 ± 0.0193 | 0.9169 ± 0.0418 ± 0.0231 | 4.9 |
| rf | 0.8979 ± 0.0424 ± 0.0235 | 0.8939 ± 0.0498 ± 0.0276 | 97.9 |
| gru | 0.8248 ± 0.0974 ± 0.0539 | 0.8185 ± 0.1003 ± 0.0555 | 184.6 |
| lstm | 0.8361 ± 0.0745 ± 0.0413 | 0.8300 ± 0.0789 ± 0.0437 | 186.5 |
| tcn | 0.8745 ± 0.0772 ± 0.0428 | 0.8686 ± 0.0770 ± 0.0426 | 238.2 |
| transformer | 0.9008 ± 0.0594 ± 0.0329 | 0.8952 ± 0.0631 ± 0.0349 | 506.6 |
| stgcn | 0.8527 ± 0.0819 ± 0.0454 | 0.8489 ± 0.0790 ± 0.0438 | 1649.5 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1089 ± 0.0520 | 0.2246 ± 0.0547 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7387 ± 0.1505 | 0.7655 ± 0.2020 | 0.8954 ± 0.0753 | 0.1977 ± 0.1722 | 0.1744 ± 0.1124 |
| knn | 0.8339 ± 0.1127 | 0.8572 ± 0.0898 | 0.9640 ± 0.0427 | 0.1066 ± 0.1055 | 0.1373 ± 0.1264 |
| rf | 0.8472 ± 0.0894 | 0.8267 ± 0.0820 | 0.9493 ± 0.0410 | 0.0603 ± 0.0874 | 0.1408 ± 0.1138 |
| gru | 0.7759 ± 0.1214 | 0.7700 ± 0.1547 | 0.8602 ± 0.0965 | 0.1332 ± 0.1676 | 0.1397 ± 0.1128 |
| lstm | 0.7591 ± 0.0994 | 0.7307 ± 0.0917 | 0.8887 ± 0.0844 | 0.1882 ± 0.1644 | 0.1680 ± 0.1334 |
| tcn | 0.8198 ± 0.1071 | 0.8097 ± 0.1150 | 0.9152 ± 0.0873 | 0.1006 ± 0.1099 | 0.1215 ± 0.1102 |
| transformer | 0.8416 ± 0.0974 | 0.8661 ± 0.1219 | 0.9306 ± 0.0575 | 0.0987 ± 0.0978 | 0.1132 ± 0.1009 |
| stgcn | 0.7865 ± 0.1227 | 0.8025 ± 0.1533 | 0.8971 ± 0.0889 | 0.1491 ± 0.1664 | 0.1548 ± 0.1294 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 100/830.0/1500 |
| lstm | 28164 | 1500/1500.0/1500 | 200/880.0/1450 |
| tcn | 15268 | 1500/1500.0/1500 | 100/756.667/1500 |
| transformer | 70020 | 1500/1500.0/1500 | 350/796.667/1450 |
| stgcn | 92644 | 1500/1500.0/1500 | 200/870.0/1450 |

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
