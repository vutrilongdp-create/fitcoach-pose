# S1d_tang3_n1_lam_sach — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 10 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- Cách chia fold: `xao_theo_bac`; sha256 cách chia: `1bbbbabdbae8d3c2…` (hai lần chạy cùng mã = cùng fold).
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.3002 ± 0.1345 ± 0.0382 | 0.1117 ± 0.0368 ± 0.0104 | 11.5 |
| centroid | 0.8190 ± 0.0929 ± 0.0264 | 0.8251 ± 0.0880 ± 0.0250 | 12.5 |
| knn | 0.9164 ± 0.0349 ± 0.0099 | 0.9140 ± 0.0360 ± 0.0102 | 34.7 |
| rf | 0.8879 ± 0.0445 ± 0.0126 | 0.8885 ± 0.0424 ± 0.0120 | 161.8 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1260 ± 0.0262 | 0.2328 ± 0.0848 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7061 ± 0.1289 | 0.7440 ± 0.1831 | 0.8987 ± 0.0846 | 0.2171 ± 0.1824 | 0.1859 ± 0.1045 |
| knn | 0.8123 ± 0.1044 | 0.8593 ± 0.0908 | 0.9616 ± 0.0381 | 0.1192 ± 0.1204 | 0.1542 ± 0.1127 |
| rf | 0.8310 ± 0.0756 | 0.8315 ± 0.0756 | 0.9471 ± 0.0502 | 0.0759 ± 0.0981 | 0.1445 ± 0.0853 |

## Cửa sổ đứng yên (chỉ số chuyển động < 0.02)

Lọc khỏi train: BẬT.

| Nguồn / lớp | Số cửa sổ | Đo được | Tỉ lệ đứng yên | Bị bỏ khỏi train |
|---|---|---|---|---|
| qualcomm_fitcoach_qevd|jumpingjack | 1354 | 1324 | 0.049 | 65 |
| qualcomm_fitcoach_qevd|khong_tap | 1980 | 1897 | 0.536 | 0 |
| qualcomm_fitcoach_qevd|pushup | 854 | 804 | 0.226 | 182 |
| qualcomm_fitcoach_qevd|squat | 452 | 452 | 0.142 | 64 |
| ucf101|jumpingjack | 212 | 212 | 0.038 | 0 |
| ucf101|pushup | 216 | 216 | 0.000 | 0 |
| ucf101|squat | 590 | 588 | 0.002 | 0 |

## Clip bị bỏ

| nguồn \| lớp \| lý do | Số clip |
|---|---|
| qualcomm_fitcoach_qevd / khong_tap / it_nguoi | 9 |
| qualcomm_fitcoach_qevd / pushup / qua_ngan | 1 |
| ucf101 / jumpingjack / qua_ngan | 4 |
| ucf101 / squat / qua_ngan | 2 |
