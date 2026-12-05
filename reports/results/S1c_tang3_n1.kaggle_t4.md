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
| majority | 0.3023 ± 0.1395 ± 0.0772 | 0.1124 ± 0.0370 ± 0.0205 | 4.0 |
| centroid | 0.7997 ± 0.0968 ± 0.0536 | 0.8026 ± 0.0928 ± 0.0514 | 4.1 |
| knn | 0.9039 ± 0.0406 ± 0.0225 | 0.9033 ± 0.0391 ± 0.0217 | 5.1 |
| rf | 0.8938 ± 0.0472 ± 0.0261 | 0.8932 ± 0.0467 ± 0.0259 | 104.9 |
| gru | 0.8519 ± 0.0451 ± 0.0249 | 0.8471 ± 0.0523 ± 0.0290 | 175.6 |
| lstm | 0.8212 ± 0.0651 ± 0.0361 | 0.8186 ± 0.0697 ± 0.0386 | 169.4 |
| tcn | 0.8654 ± 0.0621 ± 0.0344 | 0.8611 ± 0.0709 ± 0.0393 | 219.8 |
| transformer | 0.8857 ± 0.0538 ± 0.0298 | 0.8853 ± 0.0602 ± 0.0333 | 432.7 |
| stgcn | 0.8376 ± 0.0771 ± 0.0427 | 0.8353 ± 0.0776 ± 0.0430 | 1554.7 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1278 ± 0.0278 | 0.2558 ± 0.1202 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7068 ± 0.0978 | 0.7041 ± 0.1607 | 0.8697 ± 0.1110 | 0.2549 ± 0.1900 | 0.1694 ± 0.0949 |
| knn | 0.7964 ± 0.0898 | 0.8605 ± 0.1066 | 0.9493 ± 0.0497 | 0.1737 ± 0.1247 | 0.1464 ± 0.1085 |
| rf | 0.8312 ± 0.0844 | 0.8492 ± 0.0879 | 0.9410 ± 0.0617 | 0.0766 ± 0.0970 | 0.1476 ± 0.0977 |
| gru | 0.7830 ± 0.0551 | 0.8252 ± 0.1081 | 0.8493 ± 0.1006 | 0.1343 ± 0.1096 | 0.1586 ± 0.1085 |
| lstm | 0.7332 ± 0.0770 | 0.7583 ± 0.1219 | 0.8477 ± 0.1030 | 0.1736 ± 0.1659 | 0.2006 ± 0.1115 |
| tcn | 0.7835 ± 0.0798 | 0.8215 ± 0.1283 | 0.8830 ± 0.1178 | 0.1722 ± 0.1431 | 0.1182 ± 0.0792 |
| transformer | 0.8164 ± 0.0727 | 0.8569 ± 0.0874 | 0.9060 ± 0.0809 | 0.1310 ± 0.1229 | 0.1183 ± 0.0767 |
| stgcn | 0.7657 ± 0.1063 | 0.7597 ± 0.1517 | 0.9036 ± 0.0688 | 0.2169 ± 0.1626 | 0.1462 ± 0.1015 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 150/693.333/1500 |
| lstm | 28164 | 1500/1500.0/1500 | 50/676.667/1500 |
| tcn | 15268 | 1500/1500.0/1500 | 50/653.333/1400 |
| transformer | 70020 | 1500/1500.0/1500 | 100/850.0/1500 |
| stgcn | 92644 | 1500/1500.0/1500 | 50/966.667/1450 |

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
