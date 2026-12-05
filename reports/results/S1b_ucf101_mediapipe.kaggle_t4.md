# S1b_ucf101_mediapipe — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 76821 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3474 ± 0.0335 ± 0.0186 | 0.1716 ± 0.0122 ± 0.0067 | 0.9 |
| centroid | 0.8054 ± 0.0943 ± 0.0522 | 0.8064 ± 0.1011 ± 0.0560 | 0.8 |
| knn | 0.9780 ± 0.0326 ± 0.0180 | 0.9788 ± 0.0304 ± 0.0169 | 0.9 |
| rf | 0.9783 ± 0.0319 ± 0.0177 | 0.9787 ± 0.0319 ± 0.0177 | 11.1 |
| gru | 0.9276 ± 0.0743 ± 0.0411 | 0.9307 ± 0.0706 ± 0.0391 | 200.9 |
| lstm | 0.9283 ± 0.0787 ± 0.0436 | 0.9318 ± 0.0722 ± 0.0400 | 199.8 |
| tcn | 0.9438 ± 0.0683 ± 0.0378 | 0.9470 ± 0.0630 ± 0.0349 | 256.3 |
| transformer | 0.9339 ± 0.0694 ± 0.0384 | 0.9383 ± 0.0640 ± 0.0354 | 475.4 |
| stgcn | 0.9482 ± 0.0501 ± 0.0278 | 0.9495 ± 0.0503 ± 0.0279 | 1486.7 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2430 ± 0.0248 | 0.1716 ± 0.0122 |
| centroid | 0.7920 ± 0.1170 | 0.8064 ± 0.1011 |
| knn | 0.9665 ± 0.0483 | 0.9788 ± 0.0304 |
| rf | 0.9830 ± 0.0259 | 0.9787 ± 0.0319 |
| gru | 0.8864 ± 0.0928 | 0.9307 ± 0.0706 |
| lstm | 0.8962 ± 0.0980 | 0.9318 ± 0.0722 |
| tcn | 0.9326 ± 0.0745 | 0.9470 ± 0.0630 |
| transformer | 0.9179 ± 0.0747 | 0.9383 ± 0.0640 |
| stgcn | 0.9381 ± 0.0587 | 0.9495 ± 0.0503 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/276.667/700 |
| lstm | 28099 | 1500/1500.0/1500 | 50/206.667/750 |
| tcn | 15235 | 1500/1500.0/1500 | 50/66.667/150 |
| transformer | 69955 | 1500/1500.0/1500 | 50/126.667/550 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/103.333/250 |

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
