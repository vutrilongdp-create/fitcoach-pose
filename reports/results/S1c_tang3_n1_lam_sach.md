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
| majority | 0.3023 ± 0.1395 ± 0.0772 | 0.1124 ± 0.0370 ± 0.0205 | 2.7 |
| centroid | 0.8174 ± 0.1041 ± 0.0576 | 0.8222 ± 0.0993 ± 0.0550 | 3.0 |
| knn | 0.9154 ± 0.0435 ± 0.0241 | 0.9139 ± 0.0426 ± 0.0236 | 4.2 |
| rf | 0.8942 ± 0.0579 ± 0.0321 | 0.8959 ± 0.0550 ± 0.0305 | 40.8 |
| gru | 0.8216 ± 0.0758 ± 0.0420 | 0.8213 ± 0.0764 ± 0.0423 | 112.2 |
| lstm | 0.8383 ± 0.0717 ± 0.0397 | 0.8386 ± 0.0713 ± 0.0395 | 111.6 |
| tcn | 0.8824 ± 0.0571 ± 0.0316 | 0.8765 ± 0.0603 ± 0.0334 | 201.0 |
| transformer | 0.8725 ± 0.0539 ± 0.0299 | 0.8711 ± 0.0556 ± 0.0308 | 312.7 |
| stgcn | 0.8492 ± 0.0728 ± 0.0403 | 0.8452 ± 0.0737 ± 0.0408 | 1870.5 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1278 ± 0.0278 | 0.2558 ± 0.1202 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7085 ± 0.1201 | 0.7446 ± 0.1836 | 0.8814 ± 0.1120 | 0.2199 ± 0.1862 | 0.1786 ± 0.0978 |
| knn | 0.8141 ± 0.1079 | 0.8709 ± 0.1025 | 0.9601 ± 0.0496 | 0.1192 ± 0.1236 | 0.1518 ± 0.1160 |
| rf | 0.8353 ± 0.0853 | 0.8424 ± 0.0894 | 0.9505 ± 0.0614 | 0.0778 ± 0.1002 | 0.1413 ± 0.0964 |
| gru | 0.7615 ± 0.0875 | 0.8036 ± 0.1361 | 0.8351 ± 0.1093 | 0.1665 ± 0.1525 | 0.1433 ± 0.1031 |
| lstm | 0.7558 ± 0.0877 | 0.7751 ± 0.1223 | 0.8686 ± 0.1034 | 0.1481 ± 0.1537 | 0.2002 ± 0.1189 |
| tcn | 0.8163 ± 0.0789 | 0.8487 ± 0.1188 | 0.9030 ± 0.0681 | 0.1147 ± 0.1006 | 0.1234 ± 0.0830 |
| transformer | 0.8033 ± 0.0853 | 0.8280 ± 0.1267 | 0.9103 ± 0.0532 | 0.1381 ± 0.1260 | 0.1160 ± 0.1010 |
| stgcn | 0.7702 ± 0.1128 | 0.7870 ± 0.1557 | 0.9091 ± 0.0864 | 0.1863 ± 0.1348 | 0.1503 ± 0.1480 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 100/813.333/1450 |
| lstm | 28164 | 1500/1500.0/1500 | 150/783.333/1450 |
| tcn | 15268 | 1500/1500.0/1500 | 150/686.667/1350 |
| transformer | 70020 | 1500/1500.0/1500 | 100/873.333/1450 |
| stgcn | 92644 | 1500/1500.0/1500 | 50/880.0/1400 |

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
