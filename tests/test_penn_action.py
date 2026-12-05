"""Test Penn Action parser + downloader (task D04).

Parser: file .mat giả tạo bằng scipy.io.savemat (2 layout).
Downloader: HTTP giả (monkeypatch _urlopen) và tar.gz nhỏ tự tạo — KHÔNG tải/giải nén
dữ liệu thật (chỉ đạo leader lần 2).
"""

import importlib.util
import io
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from fitcoach.data.manifest import validate
from fitcoach.data.penn_action import (
    FPS_GIA_DINH,
    MAP_LOP_PENN,
    PENN_JOINTS,
    build_records,
    doc_nhan,
    load_sequence,
)


@contextmanager
def thu_muc_tam():
    thu_muc = None
    try:
        thu_muc = Path(tempfile.mkdtemp(prefix="fitcoach_test_"))
    except OSError:
        pass
    if thu_muc is None:
        ung_cu = Path(__file__).resolve().parent / "_tam_test"
        try:
            ung_cu.mkdir(parents=True, exist_ok=True)
            thu_nghiem = ung_cu / ".thu_ghi"
            thu_nghiem.write_text("x", encoding="utf-8")
            thu_nghiem.unlink()
            thu_muc = ung_cu
        except OSError:
            pass
    if thu_muc is None:
        pytest.skip("Không có thư mục tạm ghi được — bỏ qua test viết file")
    try:
        yield thu_muc
    finally:
        shutil.rmtree(thu_muc, ignore_errors=True)


T = 5  # số khung giả


def _du_lieu_x_y():
    return {
        "action": "squat",
        "pose": "back",
        "x": np.random.RandomState(0).uniform(1, 100, (T, 13)),
        "y": np.random.RandomState(1).uniform(1, 100, (T, 13)),
        "visibility": np.ones((T, 13), dtype=bool),
        "train": 1,
        "bbox": np.arange(T * 4, dtype=float).reshape(T, 4),
        "dimensions": np.array([272, 481, T]),
        "nframes": T,
    }


def _du_lieu_joint_xy():
    x = np.random.RandomState(2).uniform(1, 100, (13, T))
    y = np.random.RandomState(3).uniform(1, 100, (13, T))
    x[2, 3] = 0  # một khớp không thấy ở khung 3 → visibility False khi suy
    y[2, 3] = 0
    return {
        "action": "pushup",
        "pose": 3,
        "joint_x": x,
        "joint_y": y,
        "train": 0,
        "bbox": np.arange(T * 4, dtype=float).reshape(T, 4),
        "dimensions": 120570,
        "nframes": T,
    }


def test_penn_joints_dung_bang():
    # So với tập mong đợi viết tay — nguyên văn trang chính thức (KINH_NGHIEM E).
    assert PENN_JOINTS == (
        "head",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    )
    assert len(PENN_JOINTS) == 13


def test_map_lop_penn():
    # Tên action gốc theo labels .mat thật (squat/pushup/jumping_jacks — kiểm 2026-11-18).
    assert MAP_LOP_PENN == {"squat": "squat", "pushup": "pushup",
                            "jumping_jacks": "jumpingjack"}


def test_doc_nhan_layout_x_y():
    with thu_muc_tam() as tam:
        file_mat = tam / "0001.mat"
        savemat(file_mat, _du_lieu_x_y())
        nhan = doc_nhan(file_mat)
    assert nhan["action"] == "squat" and nhan["train"] is True and nhan["train_raw"] == 1
    assert nhan["official_split"] == "train"
    assert nhan["pose"] == "back" and nhan["nframes"] == T
    assert nhan["joints"].shape == (T, 13, 2) and nhan["joints"].dtype == np.float32
    assert nhan["visibility"].shape == (T, 13) and nhan["visibility"].dtype == np.bool_
    assert nhan["visibility"].all()
    assert nhan["bbox"].shape == (T, 4) and nhan["bbox"][0, 0] == 0.0
    assert nhan["bbox_valid"].all()
    assert nhan["dimensions"] == [272, 481, T]


def test_doc_nhan_layout_joint_xy():
    with thu_muc_tam() as tam:
        file_mat = tam / "0002.mat"
        savemat(file_mat, _du_lieu_joint_xy())
        nhan = doc_nhan(file_mat)
    assert nhan["action"] == "pushup" and nhan["train"] is False and nhan["train_raw"] == 0
    assert nhan["official_split"] == "test"
    assert nhan["joints"].shape == (T, 13, 2) and nhan["joints"].dtype == np.float32
    # visibility suy từ x>0 & y>0: khớp bị gán 0 phải False
    assert not nhan["visibility"][3, 2]
    assert nhan["visibility"][0, 0]  # khớp còn lại là True
    assert nhan["bbox"].shape == (T, 4) and nhan["bbox_valid"].all()
    assert nhan["dimensions"] == 120570 and nhan["pose"] == 3


def test_doc_nhan_layout_joint_xy_t13():
    # T=13 gây mơ hồ shape — hướng mảng phải theo LAYOUT TRƯỜNG (joint_x: khớp trước),
    # không đoán theo shape (phản hồi checker lần 1 — [vua]).
    T13 = 13
    joint_x = np.array([[j * 100 + t for t in range(T13)] for j in range(T13)], dtype=float)
    joint_y = joint_x + 0.5
    du_lieu = {
        "action": "squat", "pose": 2, "joint_x": joint_x, "joint_y": joint_y,
        "train": 1, "bbox": np.arange(T13 * 4, dtype=float).reshape(T13, 4),
        "nframes": T13, "dimensions": 1,
    }
    with thu_muc_tam() as tam:
        file_mat = tam / "0013.mat"
        savemat(file_mat, du_lieu)
        nhan = doc_nhan(file_mat)
    # joint_x[j, t] = j*100 + t → sau transpose joints[t, j, 0] = j*100 + t
    assert nhan["joints"][0, 1, 0] == 100.0  # frame 0, joint 1
    assert nhan["joints"][1, 0, 0] == 1.0    # frame 1, joint 0


def test_doc_nhan_layout_xy_t13():
    # Layout x/y (T,13) với T=13: x[t, j] = t*100 + j → giữ nguyên trục.
    T13 = 13
    x = np.array([[t * 100 + j for j in range(T13)] for t in range(T13)], dtype=float)
    y = x + 0.5
    du_lieu = {
        "action": "squat", "pose": "front", "x": x, "y": y,
        "visibility": np.ones((T13, 13), dtype=bool), "train": 1,
        "bbox": np.arange(T13 * 4, dtype=float).reshape(T13, 4),
        "dimensions": np.array([272, 481, T13]), "nframes": T13,
    }
    with thu_muc_tam() as tam:
        file_mat = tam / "0014.mat"
        savemat(file_mat, du_lieu)
        nhan = doc_nhan(file_mat)
    # x[t, j] = t*100 + j → joints[t, j, 0] giữ nguyên trục frame/joint
    assert nhan["joints"][0, 1, 0] == 1.0    # frame 0, joint 1
    assert nhan["joints"][1, 0, 0] == 100.0  # frame 1, joint 0


def test_doc_nhan_bbox_thieu_hang():
    # Dữ liệu thật: chuỗi 1865 có 73 khung nhưng bbox chỉ 72 hàng (kiểm checker);
    # hợp đồng: bbox LUÔN (T,4) — thiếu hàng → đệm NaN + bbox_valid (T,) bool.
    du_lieu = _du_lieu_x_y()
    du_lieu["nframes"] = T + 1
    du_lieu["x"] = np.random.RandomState(4).uniform(1, 100, (T + 1, 13))
    du_lieu["y"] = np.random.RandomState(5).uniform(1, 100, (T + 1, 13))
    du_lieu["visibility"] = np.ones((T + 1, 13), dtype=bool)
    with thu_muc_tam() as tam:
        file_mat = tam / "1865.mat"
        savemat(file_mat, du_lieu)  # bbox (T,4) với T khung nhưng nframes = T+1
        nhan = doc_nhan(file_mat)
    assert nhan["nframes"] == T + 1 and nhan["joints"].shape == (T + 1, 13, 2)
    assert nhan["bbox"].shape == (T + 1, 4)  # hợp đồng (T,4)
    assert nhan["bbox_valid"][:T].all() and not nhan["bbox_valid"][T]
    assert np.isnan(nhan["bbox"][T]).all()  # hàng đệm là NaN
    assert not np.isnan(nhan["bbox"][:T]).any()


def test_doc_nhan_bbox_du_hang():
    du_lieu = _du_lieu_x_y()
    du_lieu["bbox"] = np.arange((T + 2) * 4, dtype=float).reshape(T + 2, 4)
    with thu_muc_tam() as tam:
        file_mat = tam / "0016.mat"
        savemat(file_mat, du_lieu)
        nhan = doc_nhan(file_mat)
    assert nhan["bbox"].shape == (T, 4)  # dư hàng → crop về T
    assert nhan["bbox_valid"].all()


# --- Downloader (HTTP giả + tar.gz nhỏ — chỉ đạo leader lần 2) -----------------

_DUA = Path(__file__).resolve().parents[1] / "scripts" / "data" / "download_penn_action.py"
_spec = importlib.util.spec_from_file_location("download_penn_action", _DUA)
dpa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dpa)


class PhanHoiGia:
    """HTTP response giả: status + headers + payload đọc theo chunk."""

    def __init__(self, status, headers, payload=b""):
        self.status = status
        self.headers = headers
        self._payload = payload
        self._pos = 0

    def read(self, n=-1):
        if self._pos >= len(self._payload):
            return b""
        if n < 0 or n > len(self._payload) - self._pos:
            moc = self._payload[self._pos:]
        else:
            moc = self._payload[self._pos:self._pos + n]
        self._pos += len(moc)
        return moc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def gia_urlopen(du_lieu, bo_qua_range=False, cac_yeu_cau_get=None):
    """Hàm urlopen giả: HEAD trả Content-Length; GET Range trả 206 + Content-Range.
    bo_qua_range=True → server bỏ qua Range, trả 200 full (tái hiện lỗi checker)."""
    import re

    def phan_hoi(yeu_cau, timeout=180):
        if yeu_cau.get_method() == "HEAD":
            return PhanHoiGia(200, {"Content-Length": str(len(du_lieu))})
        m = re.match(r"bytes=(\d+)-(\d+)", yeu_cau.headers.get("Range", "") or "")
        if m is None or bo_qua_range:
            return PhanHoiGia(200, {})  # bỏ qua Range — trả 200 full
        start, end = int(m.group(1)), int(m.group(2))
        if cac_yeu_cau_get is not None:
            cac_yeu_cau_get.append((start, end))
        return PhanHoiGia(
            206,
            {"Content-Range": f"bytes {start}-{end}/{len(du_lieu)}"},
            du_lieu[start:end + 1],
        )

    return phan_hoi


def test_tai_segment_tu_choi_server_bo_range(monkeypatch):
    # [vua] Server bỏ qua Range trả 200 → phải báo lỗi protocol rõ ràng, KHÔNG ghi dữ liệu.
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(b"abcdefgh", bo_qua_range=True))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.bin"
        file_tar.write_bytes(b"\0" * 8)
        with pytest.raises(dpa.LoiProtocol, match="206"):
            dpa.tai_segment("https://gia/", 4, 4, file_tar, 0)
        assert file_tar.read_bytes() == b"\0" * 8  # không ghi gì


def test_tai_segment_ghi_dung_offset(monkeypatch):
    # [vua] Server bỏ qua Range trả 200 → phải báo lỗi protocol rõ ràng, KHÔNG ghi dữ liệu.
    du_lieu = b"abcdefgh"
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(du_lieu))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.bin"
        file_tar.write_bytes(b"\0" * 8)
        dpa.tai_segment("https://gia/", 4, 4, file_tar, 1)
        assert file_tar.read_bytes() == b"\0\0\0\0efgh"  # đúng offset 4


def test_tai_file_du_va_state_dung_metadata(monkeypatch):
    du_lieu = bytes(range(120))  # 120 byte → chunk 40 → 3 segment
    cac_get = []
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(du_lieu, cac_yeu_cau_get=cac_get))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.tar.gz"
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00004)
        assert file_tar.read_bytes() == du_lieu
        st = __import__("json").loads((tam / dpa.TEN_TRANG_THAI).read_text(encoding="utf-8"))
        assert st["url"] == "https://gia/du_lieu" and st["tong_byte"] == 120
        assert st["chunk_byte"] == 40 and st["da_xong"] == [0, 1, 2]


def test_resume_mot_phan(monkeypatch):
    # State khớp + 2 segment đầu đã có → chỉ tải segment còn lại (1 GET), nội dung đủ.
    du_lieu = bytes(range(120))
    cac_get = []
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(du_lieu, cac_yeu_cau_get=cac_get))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.tar.gz"
        # giả lập lần chạy 1 dở: tar có 2 segment đầu đúng, state ghi 0,1
        file_tar.write_bytes(du_lieu[:80] + b"\0" * 40)
        (tam / dpa.TEN_TRANG_THAI).write_text(
            __import__("json").dumps({"url": "https://gia/du_lieu", "tong_byte": 120,
                                      "chunk_byte": 40, "da_xong": [0, 1]}),
            encoding="utf-8",
        )
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00004)
        assert len(cac_get) == 1  # chỉ segment 2 được tải lại
        assert file_tar.read_bytes() == du_lieu


def test_resume_doi_chunk_bo_state(monkeypatch):
    # [nang] Đổi chunk → state không khớp chunk_byte → tải lại từ đầu, nội dung đúng.
    du_lieu = bytes(range(120))
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(du_lieu))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.tar.gz"
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00004)
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00005)
        assert file_tar.read_bytes() == du_lieu
        st = __import__("json").loads((tam / dpa.TEN_TRANG_THAI).read_text(encoding="utf-8"))
        assert st["chunk_byte"] == 50 and st["da_xong"] == [0, 1, 2]


def test_resume_mat_file_tar_bo_state(monkeypatch):
    # [nang] File archive mất mà state còn → bỏ state, tải lại từ đầu, nội dung đúng.
    du_lieu = bytes(range(120))
    monkeypatch.setattr(dpa, "_urlopen", gia_urlopen(du_lieu))
    with thu_muc_tam() as tam:
        file_tar = tam / "a.tar.gz"
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00004)
        file_tar.unlink()  # mất archive
        dpa.tai_file("https://gia/du_lieu", file_tar, so_ket_noi=3, chunk_mb=0.00004)
        assert file_tar.read_bytes() == du_lieu


def _them_tar_member(tf, ten, du_lieu):
    info = tarfile.TarInfo(name=ten)
    info.size = len(du_lieu)
    tf.addfile(info, io.BytesIO(du_lieu))


def tao_tar_gia(duong_dan: Path) -> None:
    """tar.gz nhỏ: frames 0001 (squat — mục tiêu) VÀ frames 0002 (tennis_serve — loại)
    đứng TRƯỚC labels — tái hiện tình huống frames trước labels của nhiệm vụ 1."""
    buf_mat_0001 = io.BytesIO()
    savemat(buf_mat_0001, {"action": "squat", "train": 1, "nframes": 2,
                           "x": np.ones((2, 13)), "y": np.ones((2, 13)),
                           "bbox": np.ones((2, 4)), "dimensions": 1, "pose": "front"})
    buf_mat_0002 = io.BytesIO()
    savemat(buf_mat_0002, {"action": "tennis_serve", "train": 1, "nframes": 2,
                           "x": np.ones((2, 13)), "y": np.ones((2, 13)),
                           "bbox": np.ones((2, 4)), "dimensions": 1, "pose": "front"})
    with tarfile.open(duong_dan, "w:gz") as tf:
        _them_tar_member(tf, "frames/0001/000001.jpg", b"jpg1")
        _them_tar_member(tf, "frames/0002/000002.jpg", b"jpg2")  # chuỗi bị loại
        _them_tar_member(tf, "labels/0001.mat", buf_mat_0001.getvalue())
        _them_tar_member(tf, "labels/0002.mat", buf_mat_0002.getvalue())


def test_extract_streaming_frames_truoc_labels():
    # Nhiệm vụ 1: frames trước labels → giữ tạm _tam; biết label không thuộc 3 lớp →
    # xoá ngay; cuối cùng chỉ còn chuỗi mục tiêu ở frames/ và labels/.
    with thu_muc_tam() as tam:
        file_tar = tam / "penn.tar.gz"
        tao_tar_gia(file_tar)
        goc = tam / "raw"
        thong_ke = dpa.extract_giu_3_lop(file_tar, goc)
        assert thong_ke["labels_doc"] == 2 and thong_ke["seq_giu"] == 1
        assert thong_ke["seq_loai"] == 1
        # frames_ghi = 2: frame 0001 ghi thẳng, frame 0002 ghi tạm _tam rồi bị xoá khi
        # biết label không thuộc 3 lớp
        assert thong_ke["frames_ghi"] == 2
        assert list((goc / "frames" / "0001").iterdir()) != []
        assert not (goc / "frames" / "0002").exists()  # xoá ngay khi biết label
        assert (goc / "labels" / "0001.mat").exists()
        assert not (goc / "labels" / "0002.mat").exists()  # chỉ giữ label 3 lớp
        assert not (goc / "_tam").exists()  # thư mục tạm đã dọn
        # giải nén xong — archive tạm do main() xoá; ở đây kiểm test tự xoá:
        file_tar.unlink()
        assert not file_tar.exists()


def test_load_sequence_du_khung():
    with thu_muc_tam() as tam:
        (tam / "labels").mkdir()
        savemat(tam / "labels" / "0001.mat", _du_lieu_x_y())
        thu_khung = tam / "frames" / "0001"
        thu_khung.mkdir(parents=True)
        for i in range(3):
            (thu_khung / f"{i:06d}.jpg").write_bytes(b"jpg")
        du_lieu = load_sequence("0001", root=tam)
    assert du_lieu["label"] == "squat" and du_lieu["seq_id"] == "0001"
    assert len(du_lieu["frames"]) == 3
    assert du_lieu["frames"][0].name == "000000.jpg"


def test_load_sequence_thieu_frames():
    with thu_muc_tam() as tam:
        (tam / "labels").mkdir()
        savemat(tam / "labels" / "0001.mat", _du_lieu_x_y())
        du_lieu = load_sequence("0001", root=tam)
    assert du_lieu["frames"] == []


def test_build_records_chi_3_lop():
    with thu_muc_tam() as tam:
        (tam / "labels").mkdir()
        savemat(tam / "labels" / "0001.mat", _du_lieu_x_y())  # squat, train
        savemat(tam / "labels" / "0002.mat", _du_lieu_joint_xy())  # pushup, test
        tennis = _du_lieu_x_y()
        tennis["action"] = "tennis_serve"
        savemat(tam / "labels" / "0003.mat", tennis)  # lớp ngoài → bị bỏ
        am_mot = _du_lieu_x_y()
        am_mot["action"] = "squat"
        am_mot["train"] = -1  # giá trị -1 thật trong dữ liệu → suy là test (50/50 split)
        savemat(tam / "labels" / "0004.mat", am_mot)
        records = build_records(root=tam)
    assert len(records) == 3
    validate(records)  # không raise
    theo_id = {r.clip_id: r for r in records}
    r1 = theo_id["penn:0001"]
    assert r1.label == "squat" and r1.group == "penn:0001"
    assert r1.official_split == "train" and r1.fps == FPS_GIA_DINH == 30.0
    assert r1.has_keypoints is True
    assert r1.path == "raw/penn_action/frames/0001"
    r2 = theo_id["penn:0002"]
    assert r2.label == "pushup" and r2.official_split == "test"
    r4 = theo_id["penn:0004"]
    assert r4.official_split == "test" and r4.label == "squat"


def test_doc_nhan_thieu_truong_khop():
    with thu_muc_tam() as tam:
        file_mat = tam / "0009.mat"
        savemat(file_mat, {"action": "squats", "nframes": T})  # thiếu x/joint_x
        with pytest.raises(KeyError, match="khớp"):
            doc_nhan(file_mat)
