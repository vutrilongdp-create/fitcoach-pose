# S1b_ucf101_n1 — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 59373 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3474 ± 0.0335 ± 0.0186 | 0.1716 ± 0.0122 ± 0.0067 | 0.7 |
| centroid | 0.8302 ± 0.0644 ± 0.0357 | 0.8322 ± 0.0673 ± 0.0373 | 0.7 |
| knn | 0.9700 ± 0.0438 ± 0.0242 | 0.9715 ± 0.0412 ± 0.0228 | 0.8 |
| rf | 0.9562 ± 0.0478 ± 0.0265 | 0.9586 ± 0.0456 ± 0.0253 | 10.1 |
| gru | 0.8823 ± 0.0827 ± 0.0458 | 0.8845 ± 0.0822 ± 0.0455 | 174.7 |
| lstm | 0.8902 ± 0.0757 ± 0.0419 | 0.8926 ± 0.0752 ± 0.0416 | 181.5 |
| tcn | 0.9048 ± 0.0791 ± 0.0438 | 0.9057 ± 0.0788 ± 0.0436 | 242.1 |
| transformer | 0.9271 ± 0.0718 ± 0.0398 | 0.9293 ± 0.0707 ± 0.0391 | 514.4 |
| stgcn | 0.9504 ± 0.0444 ± 0.0246 | 0.9529 ± 0.0422 ± 0.0234 | 1395.4 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2430 ± 0.0248 | 0.1716 ± 0.0122 |
| centroid | 0.8014 ± 0.0969 | 0.8322 ± 0.0673 |
| knn | 0.9518 ± 0.0626 | 0.9715 ± 0.0412 |
| rf | 0.9604 ± 0.0279 | 0.9586 ± 0.0456 |
| gru | 0.8756 ± 0.0905 | 0.8845 ± 0.0822 |
| lstm | 0.8787 ± 0.0879 | 0.8926 ± 0.0752 |
| tcn | 0.9034 ± 0.0869 | 0.9057 ± 0.0788 |
| transformer | 0.9178 ± 0.0757 | 0.9293 ± 0.0707 |
| stgcn | 0.9419 ± 0.0582 | 0.9529 ± 0.0422 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/206.667/400 |
| lstm | 28099 | 1500/1500.0/1500 | 50/303.333/800 |
| tcn | 15235 | 1500/1500.0/1500 | 50/216.667/1000 |
| transformer | 69955 | 1500/1500.0/1500 | 50/266.667/1350 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/386.667/900 |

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
