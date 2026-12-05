# FitCoach Pose

A lightweight human pose estimation model, applied to recognizing exercises and counting repetitions
from video (squat, push-up, lunge, jumping jack). Course project for Image Processing.

![Pipeline: person detection → keypoints → exercise recognition → rep counting → web app](assets/pipeline.png)

The figure is built from the real outputs of the models on one self-recorded push-up clip (10 reps counted correctly).

| Stage | Task | Model |
|---|---|---|
| 1 | Person detection | Self-trained CenterNet, MobileNetV3-Small backbone, 256×256 input, ~1.07M parameters |
| 2 | 17-keypoint estimation | MobileNetV3-Large + SimCC head, 256×192 crop |
| 3 | Exercise recognition | Random forest (100 trees), 2 s windows, 5 classes (4 exercises + idle) |
| 4 | Rep counting | Angle state machine (knee, elbow) or leg-spread ratio |

Stages 1 and 2 are trained from ImageNet-initialized backbones by us. MediaPipe is used only as a baseline for comparison.

## Data

Datasets and checkpoints are not stored in this repo. Put them in the folder pointed to by `FITCOACH_DATA` (default `E:/fitcoach_data`).

| Dataset | Used for |
|---|---|
| COCO 2017 (person, keypoints) | Training stages 1 and 2 |
| Penn Action (squat, push-up, jumping jack) | Mixed into training; its test split evaluates stages 1–2 |
| UCF101, QEVD | Training and evaluating stage 3 |
| UCFRep | Evaluating rep counting |
| Self-recorded videos | Lunge class; end-to-end checks |

- Per-dataset statistics: [`reports/data/`](reports/data).
- Download and split scripts: [`scripts/data/`](scripts/data).
- Splits are made by subject (group k-fold), so the same person never appears in both training and test sets.

## Code

```
src/fitcoach/
  pose/    stages 1–2: CenterNet detector, SimCC network, person tracking (One Euro filter), training
  seq/     stages 3–4: window features, sequence models, rep counting
  app/     application core: chains the 4 stages, form scoring
  web/     web app (FastAPI, MJPEG stream, Vietnamese voice cues)
  data/    manifests, subject-wise splitting
scripts/   training, evaluation, running the app
configs/   experiment configs
notebooks/ Kaggle training (detector, pose fine-tuning, sequence model comparison)
tests/     unit tests (pytest)
```

Identifiers and comments in the code are in Vietnamese.

## Results

Raw numbers are in [`reports/results/`](reports/results).

| Stage | Metric | Result | Source file |
|---|---|---|---|
| 1 | COCO val AP50 (5,000 images) | 0.337 | `DET_run2c.json` |
| 1 | Penn Action test, frames with the correct person found: overall / push-up | 81.9% / 77.8% | `DET_run2c_penn.json` |
| 1 | CPU speed, 2 threads | 58 fps | `DET_run2c.json` |
| 2 | Joint-angle error on Penn Action, boxes from our detector (squat / push-up / jumping jack) | 11.98° / 15.75° / 9.49° | `N1_app_penn_detector.json` |
| 2 | Same measurement with MediaPipe Pose | 18.01° / 13.06° / 7.81° | `E0_mediapipe_penn_mae_day_du.json` |
| 3 | Macro F1, 5 classes, group cross-validation, clip level / window level | 0.843 / 0.798 | project report (raw file not in repo); clip and window counts: `APP_rf_tang3_v1.json` |
| 4 | UCFRep, count error (MAE): squat / jumping jack | 1.15 / 1.80 reps | `APP_reps_ucfrep.json` |
| Full system | Speed on a GTX 1650 GPU: core without display / web app | 25.3 / 17.5 fps | measured while running the app (project report) |

Adding Penn Action to stage-2 training cut the angle error sharply. For push-ups with ground-truth boxes, the error dropped from 32.8° (COCO-only model, `E1_h2_local_penn_gt.json`) to 12.9° (`N1_app_penn_gt.json`).

## Running

Requires Python 3.12 with torch, torchvision, opencv-python, numpy, scipy, scikit-learn, pandas, pyyaml, pycocotools, matplotlib, fastapi and uvicorn. `mediapipe` is only needed for the baseline.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -X utf8 -m pytest                 # tests, no real data needed
.\.venv\Scripts\python.exe -X utf8 scripts/app/chay_web.py   # open http://127.0.0.1:8000
```

The web app needs 3 checkpoints inside `FITCOACH_DATA`:

- `models/detector/run2c/best.pth`
- `models/pose/p13/N1_b4000_p0_s0/last.pth`
- `models/app/rf_tang3_v1.joblib` (built by `scripts/app/train_bo_nhan_dang.py`)
