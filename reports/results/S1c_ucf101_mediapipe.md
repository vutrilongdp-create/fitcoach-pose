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
| knn | 0.9812 ± 0.0269 ± 0.0149 | 0.9814 ± 0.0264 ± 0.0146 | 1.1 |
| rf | 0.9905 ± 0.0169 ± 0.0093 | 0.9901 ± 0.0181 ± 0.0100 | 5.6 |
| gru | 0.9106 ± 0.0749 ± 0.0415 | 0.9142 ± 0.0705 ± 0.0390 | 104.0 |
| lstm | 0.9108 ± 0.0929 ± 0.0515 | 0.9156 ± 0.0884 ± 0.0490 | 107.0 |
| tcn | 0.9253 ± 0.0655 ± 0.0363 | 0.9312 ± 0.0582 ± 0.0322 | 194.2 |
| transformer | 0.9075 ± 0.0819 ± 0.0454 | 0.9130 ± 0.0789 ± 0.0437 | 305.5 |
| stgcn | 0.9864 ± 0.0165 ± 0.0092 | 0.9872 ± 0.0157 ± 0.0087 | 1645.1 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2442 ± 0.0206 | 0.1703 ± 0.0091 |
| centroid | 0.8588 ± 0.0833 | 0.8600 ± 0.0940 |
| knn | 0.9722 ± 0.0385 | 0.9814 ± 0.0264 |
| rf | 0.9826 ± 0.0179 | 0.9901 ± 0.0181 |
| gru | 0.8872 ± 0.0750 | 0.9142 ± 0.0705 |
| lstm | 0.8984 ± 0.0782 | 0.9156 ± 0.0884 |
| tcn | 0.9275 ± 0.0580 | 0.9312 ± 0.0582 |
| transformer | 0.9097 ± 0.0839 | 0.9130 ± 0.0789 |
| stgcn | 0.9665 ± 0.0295 | 0.9872 ± 0.0157 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/203.333/450 |
| lstm | 28099 | 1500/1500.0/1500 | 50/210.0/550 |
| tcn | 15235 | 1500/1500.0/1500 | 50/173.333/1350 |
| transformer | 69955 | 1500/1500.0/1500 | 50/100.0/150 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/156.667/750 |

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
