# S1e_tang3_n1_lam_sach — So sánh model nhận dạng bài tập (5 lớp: jumpingjack, khong_tap, lunge, pushup, squat)

- Số clip đủ điều kiện: 539/555 (bỏ 16 clip); cửa sổ: 7193 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 439142 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `93cc9a0f912e3dfe…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `024e5cca89393672…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.1935 ± 0.0745 ± 0.0212 | 0.0636 ± 0.0198 ± 0.0056 | 10.7 |
| centroid | 0.6948 ± 0.0726 ± 0.0206 | 0.6771 ± 0.0774 ± 0.0220 | 11.7 |
| knn | 0.8665 ± 0.0521 ± 0.0148 | 0.8616 ± 0.0553 ± 0.0157 | 43.0 |
| rf | 0.8497 ± 0.0511 ± 0.0145 | 0.8428 ± 0.0567 ± 0.0161 | 182.9 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.0712 ± 0.0166 | 0.1572 ± 0.0851 | 0.0161 ± 0.0373 | 0.1600 ± 0.3703 | 0.8400 ± 0.3703 |
| centroid | 0.5876 ± 0.0831 | 0.6233 ± 0.1453 | 0.6793 ± 0.0793 | 0.2231 ± 0.1862 | 0.1672 ± 0.0730 |
| knn | 0.7750 ± 0.0923 | 0.7925 ± 0.1219 | 0.8991 ± 0.0562 | 0.1440 ± 0.1534 | 0.1306 ± 0.0839 |
| rf | 0.7976 ± 0.0647 | 0.8236 ± 0.1101 | 0.8614 ± 0.0668 | 0.0902 ± 0.1090 | 0.1162 ± 0.0666 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: BẬT.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| qualcomm_fitcoach_qevd|jumpingjack | 1354 | 1324 | 0.049 | 65 |
| qualcomm_fitcoach_qevd|khong_tap | 1980 | 1897 | 0.536 | 0 |
| qualcomm_fitcoach_qevd|lunge | 206 | 206 | 0.063 | 13 |
| qualcomm_fitcoach_qevd|pushup | 854 | 804 | 0.226 | 182 |
| qualcomm_fitcoach_qevd|squat | 452 | 452 | 0.142 | 64 |
| ucf101|jumpingjack | 212 | 212 | 0.038 | 0 |
| ucf101|lunge | 1329 | 1329 | 0.006 | 0 |
| ucf101|pushup | 216 | 216 | 0.000 | 0 |
| ucf101|squat | 590 | 588 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| qualcomm_fitcoach_qevd / khong_tap / it_nguoi | 9 |
| qualcomm_fitcoach_qevd / pushup / qua_ngan | 1 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / squat / qua_ngan | 2 |
