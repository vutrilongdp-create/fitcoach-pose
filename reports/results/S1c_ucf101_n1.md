# S1c_ucf101_n1 — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 59373 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `fc828274d4e06d5a…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3436 ± 0.0245 ± 0.0136 | 0.1703 ± 0.0091 ± 0.0050 | 0.8 |
| centroid | 0.8541 ± 0.0572 ± 0.0317 | 0.8597 ± 0.0548 ± 0.0303 | 0.8 |
| knn | 0.9686 ± 0.0327 ± 0.0181 | 0.9700 ± 0.0315 ± 0.0174 | 1.4 |
| rf | 0.9641 ± 0.0727 ± 0.0403 | 0.9650 ± 0.0751 ± 0.0416 | 6.8 |
| gru | 0.8967 ± 0.0700 ± 0.0388 | 0.9020 ± 0.0684 ± 0.0379 | 121.0 |
| lstm | 0.9034 ± 0.0610 ± 0.0338 | 0.9094 ± 0.0579 ± 0.0320 | 115.9 |
| tcn | 0.9016 ± 0.0792 ± 0.0439 | 0.9062 ± 0.0779 ± 0.0431 | 223.9 |
| transformer | 0.9313 ± 0.0577 ± 0.0320 | 0.9363 ± 0.0522 ± 0.0289 | 336.4 |
| stgcn | 0.9183 ± 0.0657 ± 0.0364 | 0.9219 ± 0.0640 ± 0.0354 | 1655.7 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2442 ± 0.0206 | 0.1703 ± 0.0091 |
| centroid | 0.8536 ± 0.0524 | 0.8597 ± 0.0548 |
| knn | 0.9574 ± 0.0443 | 0.9700 ± 0.0315 |
| rf | 0.9654 ± 0.0506 | 0.9650 ± 0.0751 |
| gru | 0.9029 ± 0.0741 | 0.9020 ± 0.0684 |
| lstm | 0.8851 ± 0.0686 | 0.9094 ± 0.0579 |
| tcn | 0.9026 ± 0.0683 | 0.9062 ± 0.0779 |
| transformer | 0.9139 ± 0.0659 | 0.9363 ± 0.0522 |
| stgcn | 0.9155 ± 0.0667 | 0.9219 ± 0.0640 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21123 | 1500/1500.0/1500 | 100/283.333/700 |
| lstm | 28099 | 1500/1500.0/1500 | 50/273.333/800 |
| tcn | 15235 | 1500/1500.0/1500 | 50/236.667/1100 |
| transformer | 69955 | 1500/1500.0/1500 | 50/100.0/150 |
| stgcn | 92579 | 1500/1500.0/1500 | 50/253.333/1050 |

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
