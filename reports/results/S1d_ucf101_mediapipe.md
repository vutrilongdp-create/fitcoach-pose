# S1d_ucf101_mediapipe — So sánh model nhận dạng bài tập (3 lớp: jumpingjack, pushup, squat)

- Số clip đủ điều kiện: 242/253 (bỏ 11 clip); cửa sổ: 1006 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 76821 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `36b35cabb2ff2949…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `6ab2684a24b6122f…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3434 ± 0.0237 ± 0.0067 | 0.1703 ± 0.0088 ± 0.0025 | 3.2 |
| centroid | 0.8405 ± 0.1075 ± 0.0306 | 0.8436 ± 0.1097 ± 0.0312 | 3.4 |
| knn | 0.9793 ± 0.0260 ± 0.0074 | 0.9799 ± 0.0249 ± 0.0071 | 5.1 |
| rf | 0.9906 ± 0.0166 ± 0.0047 | 0.9902 ± 0.0176 ± 0.0050 | 25.4 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip ucf101 |
|---|---|---|
| majority | 0.2432 ± 0.0217 | 0.1703 ± 0.0088 |
| centroid | 0.8331 ± 0.1180 | 0.8436 ± 0.1097 |
| knn | 0.9716 ± 0.0349 | 0.9799 ± 0.0249 |
| rf | 0.9823 ± 0.0195 | 0.9902 ± 0.0176 |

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
