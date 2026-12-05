# FitCoach Pose

Mô hình ước lượng tư thế người gọn nhẹ, ứng dụng nhận dạng và đếm số lần tập thể dục từ video
(squat, push-up, lunge, jumping jack). Đồ án môn Xử lý ảnh.

![Sơ đồ bốn tầng](assets/so_do_truc_quan.png)

| Tầng | Việc làm | Mô hình |
|---|---|---|
| 1 | Phát hiện người | CenterNet tự huấn luyện, mạng nền MobileNetV3-Small, ảnh 256×256, khoảng 1,07 triệu tham số |
| 2 | Ước lượng 17 khớp | MobileNetV3-Large + đầu SimCC, ảnh cắt 256×192 |
| 3 | Nhận dạng bài tập | Rừng ngẫu nhiên 100 cây, cửa sổ 2 s, 5 lớp (4 bài + không tập) |
| 4 | Đếm lần lặp | Máy trạng thái theo góc khớp (gối, khuỷu) hoặc độ mở hai chân |

Tầng 1 và tầng 2 do nhóm tự huấn luyện. MediaPipe chỉ dùng làm mốc so sánh.

## Dữ liệu

Dữ liệu và checkpoint không nằm trong repo. Đặt chúng trong thư mục `FITCOACH_DATA` (mặc định `E:/fitcoach_data`).

| Bộ dữ liệu | Dùng cho |
|---|---|
| COCO 2017 (person, keypoints) | Huấn luyện tầng 1 và tầng 2 |
| Penn Action (squat, push-up, jumping jack) | Trộn vào huấn luyện; tập test dùng để đánh giá tầng 1–2 |
| UCF101, QEVD | Huấn luyện và đánh giá tầng 3 |
| UCFRep | Đánh giá đếm lần lặp |
| Video tự quay | Thêm lớp lunge; kiểm tra toàn hệ thống |

- Thống kê từng bộ dữ liệu: [`reports/data/`](reports/data).
- Script tải và chia dữ liệu: [`scripts/data/`](scripts/data).
- Dữ liệu được chia theo người (group k-fold), để cùng một người không có mặt ở cả tập huấn luyện lẫn tập kiểm tra.

## Code

```
src/fitcoach/
  pose/    tầng 1–2: detector CenterNet, mạng SimCC, bám người (One Euro), huấn luyện
  seq/     tầng 3–4: đặc trưng cửa sổ, các mô hình chuỗi, đếm lần lặp
  app/     lõi ứng dụng: ghép 4 tầng, chấm form
  web/     ứng dụng web (FastAPI, luồng MJPEG, đọc nhắc bằng giọng tiếng Việt)
  data/    đọc manifest, chia tập theo người
scripts/   huấn luyện, đánh giá, chạy ứng dụng
configs/   cấu hình thí nghiệm
notebooks/ huấn luyện trên Kaggle (detector, tinh chỉnh pose, so sánh mô hình chuỗi)
tests/     kiểm thử (pytest)
```

## Kết quả

Số liệu gốc nằm trong [`reports/results/`](reports/results).

| Tầng | Chỉ số | Kết quả | File nguồn |
|---|---|---|---|
| 1 | COCO val AP50 (5.000 ảnh) | 0,337 | `DET_run2c.json` |
| 1 | Penn Action test, khung chọn đúng người: tổng / push-up | 81,9% / 77,8% | `DET_run2c_penn.json` |
| 1 | Tốc độ trên CPU, 2 luồng | 58 khung/s | `DET_run2c.json` |
| 2 | Sai số góc khớp trên Penn Action, hộp từ detector (squat / push-up / jumping jack) | 11,98° / 15,75° / 9,49° | `N1_app_penn_detector.json` |
| 2 | Cùng phép đo với MediaPipe Pose | 18,01° / 13,06° / 7,81° | `E0_mediapipe_penn_mae_day_du.json` |
| 3 | F1 macro 5 lớp, kiểm tra chéo theo nhóm, mức clip / mức cửa sổ | 0,843 / 0,798 | báo cáo đồ án (file gốc chưa đưa vào repo); số clip và cửa sổ: `APP_rf_tang3_v1.json` |
| 4 | UCFRep, sai số số lần (MAE): squat / jumping jack | 1,15 / 1,80 lần | `APP_reps_ucfrep.json` |
| Toàn hệ thống | Tốc độ trên GPU GTX 1650: lõi, tắt hiển thị / ứng dụng web | 25,3 / 17,5 khung/s | đo khi chạy ứng dụng (báo cáo đồ án) |

Trộn thêm Penn Action vào huấn luyện tầng 2 giảm mạnh sai số góc. Ở push-up với hộp nhãn, sai số giảm từ 32,8° (bản chỉ học COCO, `E1_h2_local_penn_gt.json`) xuống 12,9° (`N1_app_penn_gt.json`).

## Chạy

Cần Python 3.12 và các thư viện torch, torchvision, opencv-python, numpy, scipy, scikit-learn, pandas, pyyaml, pycocotools, matplotlib, fastapi, uvicorn. `mediapipe` chỉ cần khi chạy mốc so sánh.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -X utf8 -m pytest            # kiểm thử, không cần dữ liệu thật
.\.venv\Scripts\python.exe -X utf8 scripts/app/chay_web.py   # mở http://127.0.0.1:8000
```

Ứng dụng web cần 3 checkpoint trong `FITCOACH_DATA`:

- `models/detector/run2c/best.pth`
- `models/pose/p13/N1_b4000_p0_s0/last.pth`
- `models/app/rf_tang3_v1.joblib` (tạo bằng `scripts/app/train_bo_nhan_dang.py`)
