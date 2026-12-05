# S1b_tang3_n1_lam_sach — So sánh model nhận dạng bài tập (4 lớp: jumpingjack, khong_tap, pushup, squat)

- Số clip đủ điều kiện: 449/465 (bỏ 16 clip); cửa sổ: 5658 (W=50, F=43).
- 3 seed × 5 fold; CPU threads: 4; thiết bị DL: cuda; deterministic: True; NaN thay bằng 0: 322126 giá trị (góc thiếu tin cậy).
- Train DL: ngan_sach_buoc (1500 bước, đánh giá val mỗi 50 bước, trọng số lớp: can_bang).
- sha256 danh sách clip_id: `bd18f348d0478b71…`
- `trong_so_lop: can_bang`: DL dùng CrossEntropy có weight, RF dùng `class_weight=balanced`; majority/centroid/kNN giữ nguyên (không có weight).

## Kết quả mức clip

| Model | Accuracy mean ± std ± CI95 | Macro-F1 mean ± std ± CI95 | Thời gian (s) |
|---|---|---|---|
| majority | 0.2950 ± 0.0889 ± 0.0493 | 0.1123 ± 0.0243 ± 0.0135 | 2.9 |
| centroid | 0.8229 ± 0.0637 ± 0.0353 | 0.8271 ± 0.0609 ± 0.0337 | 3.1 |
| knn | 0.9181 ± 0.0496 ± 0.0275 | 0.9194 ± 0.0468 ± 0.0259 | 4.2 |
| rf | 0.8865 ± 0.0392 ± 0.0217 | 0.8900 ± 0.0360 ± 0.0199 | 42.0 |
| gru | 0.8320 ± 0.0612 ± 0.0339 | 0.8270 ± 0.0702 ± 0.0389 | 109.4 |
| lstm | 0.8484 ± 0.0364 ± 0.0202 | 0.8515 ± 0.0360 ± 0.0199 | 114.3 |
| tcn | 0.8954 ± 0.0329 ± 0.0182 | 0.8962 ± 0.0325 ± 0.0180 | 208.3 |
| transformer | 0.8790 ± 0.0558 ± 0.0309 | 0.8781 ± 0.0590 ± 0.0327 | 314.5 |
| stgcn | 0.8647 ± 0.0696 ± 0.0385 | 0.8647 ± 0.0689 ± 0.0382 | 1871.1 |

## Mức cửa sổ, theo nguồn, lỗi cho app

| Model | Macro-F1 cửa sổ | F1 clip qualcomm_fitcoach_qevd | F1 clip ucf101 | khong_tap → tập | tập → khong_tap |
|---|---|---|---|---|---|
| majority | 0.1280 ± 0.0234 | 0.2172 ± 0.0504 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| centroid | 0.7150 ± 0.1238 | 0.7382 ± 0.1839 | 0.9013 ± 0.0882 | 0.2240 ± 0.1801 | 0.1708 ± 0.1063 |
| knn | 0.8205 ± 0.1169 | 0.8521 ± 0.0829 | 0.9580 ± 0.0372 | 0.1180 ± 0.1204 | 0.1461 ± 0.1342 |
| rf | 0.8356 ± 0.0786 | 0.8185 ± 0.0608 | 0.9409 ± 0.0419 | 0.0735 ± 0.0944 | 0.1376 ± 0.1066 |
| gru | 0.7703 ± 0.1113 | 0.7400 ± 0.1060 | 0.8527 ± 0.0777 | 0.1578 ± 0.1652 | 0.1464 ± 0.1274 |
| lstm | 0.7843 ± 0.0959 | 0.7759 ± 0.1043 | 0.8907 ± 0.0632 | 0.1393 ± 0.1506 | 0.1762 ± 0.1166 |
| tcn | 0.8185 ± 0.0905 | 0.8301 ± 0.0999 | 0.9294 ± 0.0402 | 0.1371 ± 0.1128 | 0.1135 ± 0.0974 |
| transformer | 0.8227 ± 0.0928 | 0.8084 ± 0.1345 | 0.9119 ± 0.0572 | 0.1361 ± 0.1377 | 0.1155 ± 0.0891 |
| stgcn | 0.7846 ± 0.1097 | 0.8035 ± 0.1271 | 0.9129 ± 0.0719 | 0.1509 ± 0.1184 | 0.1649 ± 0.1373 |

## Model DL: tham số và bước

| Model | Số tham số | Bước đã chạy (min/mean/max) | Bước tốt nhất (min/mean/max) |
|---|---|---|---|
| gru | 21188 | 1500/1500.0/1500 | 50/626.667/1500 |
| lstm | 28164 | 1500/1500.0/1500 | 250/806.667/1500 |
| tcn | 15268 | 1500/1500.0/1500 | 300/833.333/1400 |
| transformer | 70020 | 1500/1500.0/1500 | 100/770.0/1400 |
| stgcn | 92644 | 1500/1500.0/1500 | 100/896.667/1500 |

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
