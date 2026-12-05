"""Test manifest thống nhất (task D02): ghi → đọc bằng nhau, ép kiểu, validate bắt lỗi.

Test viết file dùng `thu_muc_tam()` tự tìm chỗ ghi được (tempfile → thư mục tests) thay vì
fixture tmp_path: môi trường kiểm tra độc lập có thể không có thư mục tạm hệ thống
(FileNotFoundError "No usable temporary directory" — sandbox chỉ đọc). Không tìm được chỗ
ghi → pytest.skip với lý do rõ ràng, không để test lỗi setup.
"""

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest

from fitcoach.data.manifest import CAC_TRUONG, ClipRecord, read_manifest, validate, write_manifest


@contextmanager
def thu_muc_tam():
    """Thư mục tạm ghi được, tự dọn dẹp; không có chỗ ghi được nào → skip với lý do."""
    thu_muc = None
    # 1) thư mục tạm hệ thống
    try:
        thu_muc = Path(tempfile.mkdtemp(prefix="fitcoach_test_"))
    except OSError:
        pass
    # 2) thư mục tests hiện hành (sandbox có thể chặn TEMP nhưng cho ghi thư mục làm việc)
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
        pytest.skip("Không có thư mục tạm ghi được (sandbox chỉ đọc) — bỏ qua test viết file CSV")
    try:
        yield thu_muc
    finally:
        shutil.rmtree(thu_muc, ignore_errors=True)


def tao_record(**sua):
    """Một bản ghi hợp lệ mẫu; truyền tham số để sửa trường muốn thử."""
    goc = dict(
        clip_id="ucf101:v_BodyWeightSquats_g01_c01",
        source="ucf101",
        label="squat",
        variant="",
        group="ucf101:g01",
        path="raw/ucf101/v_BodyWeightSquats_g01_c01.avi",
        fps=29.97,
        n_frames=150,
        width=320,
        height=240,
        has_keypoints=False,
        official_split="",
    )
    goc.update(sua)
    return ClipRecord(**goc)


# --- Vòng ghi → đọc -----------------------------------------------------------


def test_ghi_doc_bang_nhau():
    records = [
        tao_record(
            clip_id=f"ucf101:c{i}",
            variant=["", "sumo", "jump squat"][i % 3],
            has_keypoints=(i % 2 == 0),
            official_split=["", "train", "test"][i % 3],
        )
        for i in range(3)
    ]
    with thu_muc_tam() as tam:
        p = tam / "con" / "manifest.csv"  # cha chưa tồn tại → write phải tự tạo
        write_manifest(records, p)
        doc = read_manifest(p)
    assert doc == records


def test_header_dung_thu_tu_cot():
    with thu_muc_tam() as tam:
        p = tam / "manifest.csv"
        write_manifest([tao_record()], p)
        dong_dau = p.read_text(encoding="utf-8").splitlines()[0]
    assert dong_dau == ",".join(CAC_TRUONG)


def test_ep_kieu_so_va_bool():
    # Ghi bằng giá trị int/bool rồi đọc lại phải ra đúng kiểu (float/int/bool).
    with thu_muc_tam() as tam:
        p = tam / "manifest.csv"
        write_manifest([tao_record(fps=30, n_frames=120, has_keypoints=True)], p)
        r = read_manifest(p)[0]
    assert r.fps == 30.0 and isinstance(r.fps, float)
    assert r.n_frames == 120 and isinstance(r.n_frames, int)
    assert r.has_keypoints is True


def test_doc_bool_cach_viet_khac_nhau():
    # "true"/"True"/"1" đều hiểu là True; "false"/"0" là False.
    with thu_muc_tam() as tam:
        for chu, ket_qua in (("true", True), ("True", True), ("1", True),
                             ("false", False), ("0", False)):
            p = tam / "manifest.csv"
            dong = ",".join(
                chu if ten == "has_keypoints" else
                ("30" if ten == "fps" else "1" if ten in ("n_frames", "width", "height")
                 else "0" if ten in ("frame_start", "frame_end", "rotate") else "x")
                for ten in CAC_TRUONG
            )
            p.write_text(",".join(CAC_TRUONG) + "\n" + dong + "\n", encoding="utf-8")
            r = read_manifest(p)[0]
            assert r.has_keypoints is ket_qua, chu


def test_doc_file_co_bom():
    # File do Excel trên Windows ghi (utf-8 có BOM) vẫn phải đọc được.
    with thu_muc_tam() as tam:
        p = tam / "manifest.csv"
        write_manifest([tao_record()], p)
        p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
        assert len(read_manifest(p)) == 1


def test_doc_thieu_cot_bao_loi():
    with thu_muc_tam() as tam:
        p = tam / "manifest.csv"
        p.write_text("clip_id,source\na,ucf101\n", encoding="utf-8")
        with pytest.raises(ValueError, match="thiếu cột"):
            read_manifest(p)


# --- validate -----------------------------------------------------------------


def test_validate_hop_le():
    validate([tao_record(), tao_record(clip_id="ucf101:c2", group="ucf101:g02")])


def test_validate_label_la():
    with pytest.raises(ValueError, match="LOP_NHAN_DANG"):
        validate([tao_record(label="burpee")])


def test_validate_clip_id_trung():
    with pytest.raises(ValueError, match="trùng"):
        validate([tao_record(), tao_record(label="pushup", group="ucf101:g02")])


def test_validate_group_rong():
    with pytest.raises(ValueError, match="group"):
        validate([tao_record(group="")])


def test_validate_fps_va_n_frames():
    with pytest.raises(ValueError, match="fps"):
        validate([tao_record(fps=0)])
    with pytest.raises(ValueError, match="n_frames"):
        validate([tao_record(n_frames=-5)])


def test_validate_fps_nan_va_inf():
    # NaN/inf không thỏa "fps > 0" dù phép so sánh <= 0 không bắt được chúng
    # (phản hồi checker lần 1 — [vừa]).
    with pytest.raises(ValueError, match="fps"):
        validate([tao_record(fps=float("nan"), clip_id="ucf101:nan")])
    with pytest.raises(ValueError, match="fps"):
        validate([tao_record(fps=float("inf"), clip_id="ucf101:inf")])


def test_validate_official_split_la():
    with pytest.raises(ValueError, match="official_split"):
        validate([tao_record(official_split="dev")])
