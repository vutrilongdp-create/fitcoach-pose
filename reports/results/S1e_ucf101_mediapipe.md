# S1e_ucf101_mediapipe — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, lunge, pushup, squat)

- Số clip đủ điều kiện: 323/337 (bỏ 14 clip); cửa sổ: 2285 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 149309 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `ccc64799054a4dcc…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `e8ee042c4b492277…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2501 ± 0.0354 ± 0.0101 | 0.0997 ± 0.0114 ± 0.0032 | 3.8 |
| centroid | 0.6957 ± 0.0901 ± 0.0256 | 0.6941 ± 0.0882 ± 0.0251 | 4.0 |
| knn | 0.9311 ± 0.0420 ± 0.0119 | 0.9314 ± 0.0398 ± 0.0113 | 5.2 |
| rf | 0.9096 ± 0.0633 ± 0.0180 | 0.9123 ± 0.0583 ± 0.0166 | 41.4 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.1780 ± 0.0171 | 0.0997 ± 0.0114 |
| centroid | 0.6231 ± 0.1017 | 0.6941 ± 0.0882 |
| knn | 0.9244 ± 0.0356 | 0.9314 ± 0.0398 |
| rf | 0.9251 ± 0.0448 | 0.9123 ± 0.0583 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: tắt.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| ucf101|jumpingjack | 207 | 204 | 0.005 | 0 |
| ucf101|lunge | 1279 | 1159 | 0.001 | 0 |
| ucf101|pushup | 209 | 203 | 0.000 | 0 |
| ucf101|squat | 590 | 590 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| ucf101 / jumpingjack / khong_chuan_hoa | 2 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / lunge / khong_chuan_hoa | 3 |
| ucf101 / pushup / khong_chuan_hoa | 3 |
| ucf101 / squat / qua_ngan | 2 |
