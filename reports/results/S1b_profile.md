# S1b — Profiling model DL (A06 mục 4)

- Đầu vào: batch 128, W=50, F=43 (ST-GCN: 17×3); 4 lớp.
- CPU 4 luồng; GPU: NVIDIA GeForce GTX 1650; torch 2.14.1+cu126.
- ms/bước = trung vị 30 bước (forward + backward + Adam) sau 5 bước khởi động.

| Model | Số tham số | CPU det bật (ms) | CPU det tắt (ms) | CUDA det bật (ms) |
|---|---|---|---|---|
| gru | 21,188 | 38.519 | 37.217 | 3.167 |
| lstm | 28,164 | 20.383 | 18.19 | 3.657 |
| tcn | 15,268 | 18.404 | 17.882 | 10.378 |
| transformer | 70,020 | 220.351 | 212.912 | 12.921 |
| stgcn | 92,644 | 1227.929 | 1134.052 | 80.152 |

## ST-GCN — top op theo thời gian CPU tự thân (deterministic bật)

| Op | ms/bước | Tỉ lệ | Số lần gọi/bước |
|---|---|---|---|
| `aten::convolution_backward` | 248.727 | 20.5% | 5.0 |
| `aten::native_batch_norm_backward` | 237.354 | 19.5% | 6.0 |
| `aten::mkldnn_convolution` | 127.674 | 10.5% | 5.0 |
| `aten::native_batch_norm` | 116.82 | 9.6% | 6.0 |
| `aten::copy_` | 108.887 | 9.0% | 140.0 |
| `aten::fill_` | 91.91 | 7.6% | 265.3 |
| `aten::mm` | 73.272 | 6.0% | 9.0 |
| `aten::bmm` | 55.626 | 4.6% | 6.0 |
| `aten::threshold_backward` | 25.306 | 2.1% | 6.0 |
| `aten::clamp_min` | 20.442 | 1.7% | 6.0 |
