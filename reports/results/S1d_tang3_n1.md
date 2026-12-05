# S1d_tang3_n1 — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `1bbbbabdbae8d3c2…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3002 ± 0.1345 ± 0.0382 | 0.1117 ± 0.0368 ± 0.0104 | 12.0 |
| centroid | 0.8038 ± 0.0863 ± 0.0245 | 0.8090 ± 0.0815 ± 0.0232 | 12.9 |
| knn | 0.9055 ± 0.0341 ± 0.0097 | 0.9035 ± 0.0348 ± 0.0099 | 31.7 |
| rf | 0.8891 ± 0.0370 ± 0.0105 | 0.8883 ± 0.0369 ± 0.0105 | 181.1 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1260 ± 0.0262 | 0.2328 ± 0.0848 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7043 ± 0.1077 | 0.7140 ± 0.1712 | 0.8901 ± 0.0859 | 0.2513 ± 0.1836 | 0.1768 ± 0.0988 |
| knn | 0.7949 ± 0.0867 | 0.8446 ± 0.0905 | 0.9521 ± 0.0423 | 0.1768 ± 0.1186 | 0.1481 ± 0.1049 |
| rf | 0.8294 ± 0.0728 | 0.8363 ± 0.0756 | 0.9391 ± 0.0477 | 0.0883 ± 0.0969 | 0.1416 ± 0.0819 |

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
