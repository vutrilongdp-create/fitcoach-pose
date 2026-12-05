"""Kiểm chứng script đo rep UCFRep (APP2_T04) — dữ liệu giả, < 10 s, không đụng dữ liệu thật."""

import pytest

from scripts.seq import do_reps_ucfrep as dr


def _ghi_nhan(tmp_path, noi_dung: str):
    tep = tmp_path / "Lop.txt"
    tep.write_text(noi_dung, encoding="utf-8")
    return tep


def test_doc_nhan_txt_du_dong_trong(tmp_path):
    """Đọc file nhãn với dòng trống xen kẽ (đúng định dạng UCFRep) → đủ clip + dãy."""
    tep = _ghi_nhan(tmp_path, (
        "\n"
        "v_Lop_g01_c01\n"
        "19 83 144 208 267\n"
        "\n"
        "\n"
        "v_Lop_g02_c03\n"
        "1 60 117\n"
        "\n"
        "v_Lop_g09_c02\n"
        "5 40\n"
        "\n"
    ))
    nhan = dr.doc_nhan_txt(tep)
    assert nhan == {
        "v_Lop_g01_c01": [19, 83, 144, 208, 267],
        "v_Lop_g02_c03": [1, 60, 117],
        "v_Lop_g09_c02": [5, 40],
    }


def test_doc_nhan_txt_clip_khong_day_bao_canh(tmp_path, capsys):
    """Clip có tên nhưng không có dòng dãy → bỏ qua VÀ cảnh báo (không im lặng)."""
    tep = _ghi_nhan(tmp_path, "v_Lop_g01_c01\n3 9\n\nv_Lop_g02_c02\n\nv_Lop_g03_c01\n1 2\n")
    nhan = dr.doc_nhan_txt(tep)
    assert nhan == {"v_Lop_g01_c01": [3, 9], "v_Lop_g03_c01": [1, 2]}
    assert "v_Lop_g02_c02" in capsys.readouterr().out


def test_phan_nhom_g01_test_g08_train():
    """Quy ước phiếu: g01–g07 → test, g08 trở đi → train; không có gNN → khong_nhom."""
    assert dr.phan_nhom("v_Lop_g01_c01") == "test"
    assert dr.phan_nhom("v_Lop_g07_c02") == "test"
    assert dr.phan_nhom("v_Lop_g08_c01") == "train"
    assert dr.phan_nhom("v_Lop_g25_c03") == "train"
    assert dr.phan_nhom("khong_co_nhom") == "khong_nhom"


def test_do_muc_sai_so_gia():
    """MAE/OBO/đúng tuyệt đối/sai có dấu trên số giả (dự báo [5,4,7] vs thật [4,4,6])."""
    met = dr.do_muc_sai([5, 4, 7], [4, 4, 6])
    assert met["so_clip"] == 3
    assert met["mae"] == pytest.approx(2 / 3)
    assert met["obo"] == 1.0  # sai số 1, 0, 1 → toàn bộ |sai| ≤ 1
    assert met["dung_tuyet_doi"] == pytest.approx(1 / 3)
    assert met["sai_co_dau"] == pytest.approx(2 / 3)  # đếm thừa trung bình


def test_do_muc_sai_rong_va_lech_kha():
    """Danh sách rỗng → các chỉ số None (không đo được, không phải 0); sai số nhiều → OBO thấp."""
    met = dr.do_muc_sai([], [])
    assert met["so_clip"] == 0 and met["mae"] is None and met["obo"] is None
    met2 = dr.do_muc_sai([1, 8, 20], [2, 3, 5])
    assert met2["mae"] == pytest.approx((1 + 5 + 15) / 3)
    assert met2["obo"] == pytest.approx(1 / 3)
    assert met2["sai_co_dau"] == pytest.approx((-1 + 5 + 15) / 3)
