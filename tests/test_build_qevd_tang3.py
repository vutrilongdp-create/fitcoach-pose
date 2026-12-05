"""Manifest QEVD tầng 3 (A06): group theo người, lớp tập + không tập, rotate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))

import build_qevd_tang3_manifest as b  # noqa: E402


def _mau(vid, transitions, tong_khung=4800):
    return {
        "video_id": vid,
        "filepath": f"data/{vid}.mp4",
        "metadata": {"frame_rate": 30.0, "frame_width": 640, "frame_height": 360,
                     "total_frame_count": tong_khung},
        "transitions": {"detections": transitions},
    }


def _cb(ten, a, z):
    return {"label": f"Moving on to {ten}!", "support": [a, z]}


CHOT = {"label": "That's the end of the session.", "support": [4000, 4060]}


@pytest.fixture
def samples(tmp_path):
    f = tmp_path / "samples.json"
    f.write_text(json.dumps({"samples": [
        _mau("0006", [_cb("squats", 300, 360), _cb("plank taps", 1000, 1060),
                      _cb("high knees", 1700, 1760), CHOT]),
        _mau("0011", [_cb("pushups", 400, 460), CHOT]),
        _mau("0180", [_cb("jumping jacks", 350, 410), CHOT]),
    ]}), encoding="utf-8")
    return f


def test_lop_va_group_theo_nguoi(tmp_path, samples):
    bang = {"0006": "A", "0011": "A", "0180": "VP"}
    recs = b.dung_records(root=tmp_path, samples_json=samples, bang_nguoi=bang)
    nhan = sorted((r.label, r.group) for r in recs)
    # plank taps và high knees KHÔNG vào manifest; 3 buổi × (nghỉ đầu + nghỉ cuối)
    assert [n for n, _ in nhan].count("khong_tap") == 6
    assert {n for n, _ in nhan} == {"khong_tap", "squat", "pushup", "jumpingjack"}
    assert {g for _, g in nhan} == {"qevd_nguoi:A", "qevd_nguoi:VP"}
    assert {r.rotate for r in recs if r.group == "qevd_nguoi:A"} == {90}
    assert {r.rotate for r in recs if r.group == "qevd_nguoi:VP"} == {0}
    tk = b.thong_ke(recs)
    assert tk["so_buoi"] == 3 and tk["so_nguoi"] == 2


def test_buoi_thieu_trong_bang_nguoi_loi(tmp_path, samples):
    with pytest.raises(ValueError, match="0180"):
        b.dung_records(root=tmp_path, samples_json=samples, bang_nguoi={"0006": "A", "0011": "A"})


def test_bang_nguoi_trung_video_id_loi(tmp_path):
    f = tmp_path / "n.csv"
    f.write_text("video_id,nguoi,ghi_chu\n0006,A,x\n0006,B,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0006"):
        b.doc_bang_nguoi(f)


def test_bang_nguoi_that_du_74_buoi():
    bang = b.doc_bang_nguoi()
    assert len(bang) == 74 and len(set(bang.values())) == 8
