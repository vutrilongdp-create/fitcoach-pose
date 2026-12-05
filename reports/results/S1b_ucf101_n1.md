# S1b_ucf101_n1 — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 59373 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3427 ± 0.0191 ± 0.0106 | 0.1701 ± 0.0071 ± 0.0040 | 0.6 |
| centroid | 0.8532 ± 0.0679 ± 0.0376 | 0.8569 ± 0.0673 ± 0.0373 | 0.7 |
| knn | 0.9682 ± 0.0455 ± 0.0252 | 0.9687 ± 0.0457 ± 0.0253 | 1.1 |
| rf | 0.9645 ± 0.0492 ± 0.0273 | 0.9663 ± 0.0468 ± 0.0259 | 5.3 |
| gru | 0.8915 ± 0.1063 ± 0.0589 | 0.8944 ± 0.1058 ± 0.0586 | 95.9 |
| lstm | 0.9129 ± 0.0672 ± 0.0372 | 0.9154 ± 0.0673 ± 0.0373 | 98.1 |
| tcn | 0.9283 ± 0.0659 ± 0.0365 | 0.9316 ± 0.0636 ± 0.0352 | 183.5 |
| transformer | 0.9050 ± 0.0584 ± 0.0324 | 0.9077 ± 0.0635 ± 0.0352 | 293.5 |
| stgcn | 0.9218 ± 0.0644 ± 0.0357 | 0.9258 ± 0.0628 ± 0.0348 | 1723.6 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2430 ± 0.0258 | 0.1701 ± 0.0071 |
| centroid | 0.8311 ± 0.0871 | 0.8569 ± 0.0673 |
| knn | 0.9571 ± 0.0591 | 0.9687 ± 0.0457 |
| rf | 0.9604 ± 0.0396 | 0.9663 ± 0.0468 |
| gru | 0.8896 ± 0.1183 | 0.8944 ± 0.1058 |
| lstm | 0.8960 ± 0.0769 | 0.9154 ± 0.0673 |
| tcn | 0.9291 ± 0.0572 | 0.9316 ± 0.0636 |
| transformer | 0.8836 ± 0.0872 | 0.9077 ± 0.0635 |
| stgcn | 0.9277 ± 0.0767 | 0.9258 ± 0.0628 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/340.0/800 |
| lstm | 28099 | 1500/1500.0/1500 | 100/426.667/1000 |
| tcn | 15235 | 1500/1500.0/1500 | 50/250.0/1250 |
| transformer | 69955 | 1500/1500.0/1500 | 50/216.667/1000 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/480.0/1500 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: tắt.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| ucf101|jumpingjack | 207 | 207 | 0.039 | 0 |
| ucf101|pushup | 209 | 209 | 0.000 | 0 |
| ucf101|squat | 590 | 588 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| ucf101 / jumpingjack / doi_chung_khong_chuan_hoa | 2 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / pushup / doi_chung_khong_chuan_hoa | 3 |
| ucf101 / squat / qua_ngan | 2 |
