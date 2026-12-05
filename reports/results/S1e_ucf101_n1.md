# S1e_ucf101_n1 — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, lunge, pushup, squat)

- Số clip đủ điều kiện: 323/337 (bỏ 14 clip); cửa sổ: 2285 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 170116 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `ccc64799054a4dcc…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `e8ee042c4b492277…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2501 ± 0.0354 ± 0.0101 | 0.0997 ± 0.0114 ± 0.0032 | 3.7 |
| centroid | 0.6838 ± 0.0878 ± 0.0250 | 0.6814 ± 0.0797 ± 0.0227 | 4.0 |
| knn | 0.8927 ± 0.0644 ± 0.0183 | 0.8938 ± 0.0624 ± 0.0177 | 5.4 |
| rf | 0.8681 ± 0.0620 ± 0.0176 | 0.8695 ± 0.0605 ± 0.0172 | 42.2 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.1780 ± 0.0171 | 0.0997 ± 0.0114 |
| centroid | 0.5920 ± 0.0914 | 0.6814 ± 0.0797 |
| knn | 0.8791 ± 0.0674 | 0.8938 ± 0.0624 |
| rf | 0.8789 ± 0.0631 | 0.8695 ± 0.0605 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: tắt.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| ucf101|jumpingjack | 207 | 207 | 0.039 | 0 |
| ucf101|lunge | 1279 | 1279 | 0.006 | 0 |
| ucf101|pushup | 209 | 209 | 0.000 | 0 |
| ucf101|squat | 590 | 588 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| ucf101 / jumpingjack / doi_chung_khong_chuan_hoa | 2 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / lunge / doi_chung_khong_chuan_hoa | 3 |
| ucf101 / pushup / doi_chung_khong_chuan_hoa | 3 |
| ucf101 / squat / qua_ngan | 2 |
