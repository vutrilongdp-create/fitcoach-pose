# S1b_ucf101_mediapipe — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 76821 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3427 ± 0.0191 ± 0.0106 | 0.1701 ± 0.0071 ± 0.0040 | 0.7 |
| centroid | 0.8259 ± 0.1105 ± 0.0612 | 0.8276 ± 0.1087 ± 0.0602 | 0.7 |
| knn | 0.9787 ± 0.0311 ± 0.0172 | 0.9789 ± 0.0303 ± 0.0168 | 1.1 |
| rf | 0.9892 ± 0.0187 ± 0.0104 | 0.9882 ± 0.0205 ± 0.0114 | 5.3 |
| gru | 0.9019 ± 0.0755 ± 0.0418 | 0.9077 ± 0.0697 ± 0.0386 | 101.6 |
| lstm | 0.9109 ± 0.0706 ± 0.0391 | 0.9158 ± 0.0658 ± 0.0364 | 104.6 |
| tcn | 0.9261 ± 0.0535 ± 0.0296 | 0.9309 ± 0.0493 ± 0.0273 | 200.7 |
| transformer | 0.9107 ± 0.0746 ± 0.0413 | 0.9162 ± 0.0705 ± 0.0390 | 319.7 |
| stgcn | 0.9695 ± 0.0421 ± 0.0233 | 0.9712 ± 0.0397 ± 0.0220 | 1706.3 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2430 ± 0.0258 | 0.1701 ± 0.0071 |
| centroid | 0.8144 ± 0.1362 | 0.8276 ± 0.1087 |
| knn | 0.9696 ± 0.0402 | 0.9789 ± 0.0303 |
| rf | 0.9800 ± 0.0218 | 0.9882 ± 0.0205 |
| gru | 0.8772 ± 0.0915 | 0.9077 ± 0.0697 |
| lstm | 0.8969 ± 0.0874 | 0.9158 ± 0.0658 |
| tcn | 0.9272 ± 0.0453 | 0.9309 ± 0.0493 |
| transformer | 0.9036 ± 0.0672 | 0.9162 ± 0.0705 |
| stgcn | 0.9487 ± 0.0493 | 0.9712 ± 0.0397 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/240.0/1000 |
| lstm | 28099 | 1500/1500.0/1500 | 50/233.333/750 |
| tcn | 15235 | 1500/1500.0/1500 | 50/180.0/1400 |
| transformer | 69955 | 1500/1500.0/1500 | 50/90.0/150 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/196.667/600 |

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
