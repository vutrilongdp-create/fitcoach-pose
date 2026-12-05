# S1c_ucf101_mediapipe — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 76821 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `fc828274d4e06d5a…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3436 ± 0.0245 ± 0.0136 | 0.1703 ± 0.0091 ± 0.0050 | 0.7 |
| centroid | 0.8540 ± 0.0944 ± 0.0523 | 0.8600 ± 0.0940 ± 0.0521 | 0.7 |
| knn | 0.9812 ± 0.0269 ± 0.0149 | 0.9814 ± 0.0264 ± 0.0146 | 0.8 |
| rf | 0.9878 ± 0.0196 ± 0.0109 | 0.9876 ± 0.0206 ± 0.0114 | 8.9 |
| gru | 0.9076 ± 0.0720 ± 0.0399 | 0.9115 ± 0.0677 ± 0.0375 | 193.1 |
| lstm | 0.9094 ± 0.0702 ± 0.0389 | 0.9150 ± 0.0632 ± 0.0350 | 232.1 |
| tcn | 0.9253 ± 0.0655 ± 0.0363 | 0.9312 ± 0.0582 ± 0.0322 | 303.3 |
| transformer | 0.9075 ± 0.0805 ± 0.0446 | 0.9132 ± 0.0767 ± 0.0425 | 606.6 |
| stgcn | 0.9851 ± 0.0195 ± 0.0108 | 0.9858 ± 0.0189 ± 0.0104 | 1354.6 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2442 ± 0.0206 | 0.1703 ± 0.0091 |
| centroid | 0.8588 ± 0.0833 | 0.8600 ± 0.0940 |
| knn | 0.9722 ± 0.0385 | 0.9814 ± 0.0264 |
| rf | 0.9855 ± 0.0174 | 0.9876 ± 0.0206 |
| gru | 0.8877 ± 0.0723 | 0.9115 ± 0.0677 |
| lstm | 0.8796 ± 0.0753 | 0.9150 ± 0.0632 |
| tcn | 0.9275 ± 0.0580 | 0.9312 ± 0.0582 |
| transformer | 0.9150 ± 0.0764 | 0.9132 ± 0.0767 |
| stgcn | 0.9681 ± 0.0305 | 0.9858 ± 0.0189 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/356.667/1500 |
| lstm | 28099 | 1500/1500.0/1500 | 50/130.0/300 |
| tcn | 15235 | 1500/1500.0/1500 | 50/173.333/1350 |
| transformer | 69955 | 1500/1500.0/1500 | 50/96.667/150 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/150.0/750 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: tắt.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| ucf101|jumpingjack | 207 | 204 | 0.005 | 0 |
| ucf101|pushup | 209 | 203 | 0.000 | 0 |
| ucf101|squat | 590 | 590 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| ucf101 / jumpingjack / khong_chuan_hoa | 2 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / pushup / khong_chuan_hoa | 3 |
| ucf101 / squat / qua_ngan | 2 |
