"""Chia và lấy khung Penn Action train cho P13."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fitcoach.data.manifest import read_manifest
from fitcoach.paths import REPO_ROOT, data_root

P13_PENN_VAL_SPLIT = REPO_ROOT / "reports" / "results" / "P13_penn_val_split.json"
CAC_LOP_PENN = ("squat", "pushup", "jumpingjack")


def doc_manifest_penn(path: str | Path | None = None) -> list[dict]:
    """Đọc metadata chuỗi Penn, giữ số 0 đầu của mã chuỗi."""
    path = data_root() / "manifests" / "penn_action.csv" if path is None else path
    return [
        {"seq_id": r.clip_id.removeprefix("penn:"), "label": r.label,
         "official_split": r.official_split, "fps": r.fps}
        for r in read_manifest(path)
    ]


def _nhom_theo_lop(manifest):
    theo_lop = {lop: [] for lop in CAC_LOP_PENN}
    test, da_thay = set(), set()
    for row in manifest:
        seq_id = row["seq_id"] if "seq_id" in row else row["clip_id"].removeprefix("penn:")
        if seq_id in da_thay:
            raise ValueError(f"Manifest Penn trùng mã chuỗi: {seq_id}")
        da_thay.add(seq_id)
        tap, lop = row["official_split"], row["label"]
        if tap == "test":
            test.add(seq_id)
        elif tap == "train" and lop in theo_lop:
            theo_lop[lop].append(seq_id)
    return theo_lop, test


def chia_val_penn(manifest, ti_le: float = 0.15, seed: int = 0) -> dict[str, list[str]]:
    """Rút số chuỗi val đã làm tròn riêng theo lớp từ tập train chính thức."""
    if not 0 <= ti_le <= 1:
        raise ValueError("Tỉ lệ val Penn phải nằm trong [0, 1].")
    theo_lop, test = _nhom_theo_lop(manifest)
    rng = np.random.default_rng(seed)
    chia = {"val": [], "train": []}
    for cac_id in theo_lop.values():
        # Sắp trước khi xáo để thứ tự dòng CSV không đổi kết quả chọn chuỗi.
        cac_id.sort()
        rng.shuffle(cac_id)
        n = round(ti_le * len(cac_id))
        chia["val"].extend(sorted(cac_id[:n]))
        chia["train"].extend(sorted(cac_id[n:]))
    assert not (set(chia["val"]) & set(chia["train"]))
    assert not ((set(chia["val"]) | set(chia["train"])) & test)
    return chia


def _dem_theo_lop(chia, theo_lop):
    lop_cua_chuoi = {seq_id: lop for lop, cac_id in theo_lop.items() for seq_id in cac_id}
    dem = {tap: Counter(lop_cua_chuoi[seq_id] for seq_id in cac_id)
           for tap, cac_id in chia.items()}
    return {lop: {tap: dem[tap][lop] for tap in chia} for lop in theo_lop}


def _ghi_split_moi(path: Path, noi_dung: dict) -> None:
    # Công bố file đã ghi xong bằng hard link, để hai lượt khởi động cùng lúc
    # không ghi đè bản chia vừa được lượt kia tạo.
    path.parent.mkdir(parents=True, exist_ok=True)
    tam = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tam = Path(f.name)
            json.dump(noi_dung, f, ensure_ascii=False, indent=2)
            f.write("\n")
        path.hardlink_to(tam)
    except FileExistsError:
        pass
    finally:
        if tam is not None:
            tam.unlink(missing_ok=True)


def ghi_hoac_doc_chia(path, manifest, ti_le: float = 0.15, seed: int = 0) -> dict:
    """Tạo file chia một lần, kiểm tham số và tập chuỗi khi dùng lại."""
    path = Path(path)
    manifest = list(manifest)
    tham_so = {"ti_le": ti_le, "seed": seed}
    mong_doi = chia_val_penn(manifest, **tham_so)
    theo_lop, test = _nhom_theo_lop(manifest)
    so_chuoi = _dem_theo_lop(mong_doi, theo_lop)
    if not path.exists():
        _ghi_split_moi(path, {**tham_so, **mong_doi, "so_chuoi_theo_lop": so_chuoi})

    luu = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(luu, dict) or any(luu.get(k) != v for k, v in tham_so.items()):
        raise ValueError(f"File chia Penn có tham số khác yêu cầu: {path}")
    chia = {tap: luu.get(tap) for tap in ("val", "train")}
    if any(not isinstance(ids, list) or any(not isinstance(i, str) for i in ids)
           for ids in chia.values()):
        raise ValueError(f"File chia Penn phải chứa danh sách mã chuỗi: {path}")
    val, train = set(chia["val"]), set(chia["train"])
    if (val | train) & test:
        raise ValueError(f"File chia Penn chứa chuỗi test chính thức: {path}")
    if val & train or len(val) + len(train) != len(chia["val"]) + len(chia["train"]):
        raise ValueError(f"File chia Penn có chuỗi trùng trong train/val: {path}")
    if (val | train) != set(mong_doi["val"] + mong_doi["train"]):
        raise ValueError(f"File chia Penn không khớp tập train trong manifest: {path}")
    if val != set(mong_doi["val"]):
        raise ValueError(f"File chia Penn đã thay đổi các chuỗi val đã chọn theo seed: {path}")
    if luu.get("so_chuoi_theo_lop") != so_chuoi:
        raise ValueError(f"File chia Penn sai số chuỗi theo lớp: {path}")
    return chia


def items_penn(seq_ids, buoc_khung: int = 3) -> list[dict]:
    """Chuyển các chuỗi Penn đã chọn thành mẫu cắt người cho PoseDataset."""
    from scripts.pose.eval_mediapipe_penn import gt_coco17_cho_chuoi

    if buoc_khung < 1:
        raise ValueError("Bước khung Penn phải là số nguyên dương.")
    items = []
    for seq_id in seq_ids:
        gt = gt_coco17_cho_chuoi({"seq_id": seq_id})
        for frame, kps, bbox in zip(gt["frames"][::buoc_khung], gt["gt17"][::buoc_khung],
                                    gt["bbox"][::buoc_khung]):
            if not np.isfinite(bbox).all() or not (bbox[2:] > bbox[:2]).all():
                continue
            kps = kps.copy()
            kps[0, 2] = 0.0  # Penn đánh dấu đầu, nên không dùng vị trí ấy để dạy COCO nose.
            items.append({"image_path": frame, "keypoints": kps, "bbox": bbox.copy(),
                          "nguon": "penn", "group": f"penn:{seq_id}"})
    return items
