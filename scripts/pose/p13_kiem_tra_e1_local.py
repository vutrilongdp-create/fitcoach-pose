"""Chạy E1 argmax trên Penn test bằng ĐÚNG đường code của p13_danh_gia, trên máy local, ghi ra scratchpad.
Mục đích: tách 'lệch do môi trường (Kaggle vs local)' khỏi 'lệch do code'. Không ghi gì vào repo."""
import json, os, sys
from pathlib import Path
REPO = Path(r"E:\Đại học\kì 1 năm 5\FitCoach_v2")
sys.path[:0] = [str(REPO / "src"), str(REPO)]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from fitcoach.paths import data_root
import scripts.pose.p13_danh_gia as pd13
import scripts.pose.chan_doan_pushup as cd
torch.set_num_threads(min(torch.get_num_threads(), 6)); torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)
model, sha = pd13.nap_model(data_root() / "models/pose/e1_h2/best.pth")
rows = cd.chon_rows(data_root() / "manifests/penn_action.csv", pd13.CAC_LOP, max_seq=None)
kq = pd13.danh_gia_model(model, rows, pd13.CAC_LOP, torch.device("cuda"), ("argmax",))
tc = json.loads(pd13.MOC_E1.read_text(encoding="utf-8"))
seq = {l: [r["seq_id"] for r in rows if r["label"] == l] for l in pd13.CAC_LOP}
ra = pd13.kiem_tra_moc_e1(kq["argmax"], tc, sha, seq)
kag = json.loads((REPO / "reports/results/P13_tinh_chinh_2x2.json").read_text(encoding="utf-8"))["ket_qua"]["E1"]["argmax"]
ra["local_tru_kaggle"] = {l: kq["argmax"][l][cd.GOC_MAE] - kag[l][cd.GOC_MAE] for l in pd13.CAC_LOP}
out = Path(sys.argv[1]); out.write_text(json.dumps(ra, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
print(json.dumps(ra, ensure_ascii=False, indent=2, default=float))
