"""Test nguồn plank (task D05) — metadata giả, KHÔNG mạng, KHÔNG dữ liệu thật.

Phủ: tach_doan (ranh giới, noise, thiếu câu chốt, đoạn vô hiệu), build_records_qevd
(label/variant/group/clip_id/fps metadata thiếu), build_records_sana (CSV, lớp con,
lớp lạ, CSV nằm ngoài thư mục lớp), dispatcher build_records, validate toàn bộ.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from fitcoach.data import plank
from fitcoach.data.manifest import ClipRecord, validate

REPO_GOC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_GOC / "scripts" / "data"))

import fetch_plank as fp  # noqa: E402


# ------------------------------------------------------------- helpers ----


def viet_mau_qevd(
    vid: str,
    transitions: list[dict],
    frame_rate: float = 30.0,
    rong: int = 640,
    cao: int = 360,
    tong_khung: int = 5000,
) -> dict:
    """Một mẫu QEVD giả đúng cấu trúc xuất FiftyOne."""
    return {
        "video_id": vid,
        "filepath": f"data/{vid}.mp4",
        "metadata": {
            "frame_rate": frame_rate,
            "frame_width": rong,
            "frame_height": cao,
            "total_frame_count": tong_khung,
            "duration": tong_khung / frame_rate,
        },
        "transitions": {"detections": transitions},
    }


def viet_samples_json(tmp_path: Path, mau: list[dict]) -> Path:
    file = tmp_path / "samples.json"
    file.write_text(
        json.dumps({"samples": mau}, ensure_ascii=False), encoding="utf-8"
    )
    return file


def viet_csv(duong: Path, so_dong: int = 4) -> None:
    """CSV Sana giả: header + so_dong dòng dữ liệu."""
    duong.parent.mkdir(parents=True, exist_ok=True)
    dong = ["frame,left_shoulder,left_shoulder_visibility"]
    for i in range(so_dong):
        dong.append(f"{i},0.5,0.9")
    duong.write_text("\n".join(dong) + "\n", encoding="utf-8")


def cong_bo(ten: str, bat_dau: int, ket_thuc: int) -> dict:
    return {"label": f"Moving on to {ten}!", "support": [bat_dau, ket_thuc]}


# ----------------------------------------------------------- tach_doan ----


class TestTachDoan:
    def test_ranh_gioi_co_ban(self):
        trans = [
            cong_bo("jumping jacks", 100, 160),
            cong_bo("toe touchers", 700, 760),
            cong_bo("pushups", 1400, 1460),
            {"label": "That's the end of the session.", "support": [2000, 2060]},
        ]
        ket_qua = plank.tach_doan(trans)
        # đoạn = [hết câu công bố, bắt_đầu ranh giới kế]; tên đã CHUẨN HOÁ (bỏ "s" cuối)
        assert ket_qua == [
            ("jumping jack", 160, 700),
            ("toe toucher", 760, 1400),
            ("pushup", 1460, 2000),
        ]

    def test_noise_khong_lam_ranh_gioi(self):
        # feedback lọt vào transitions ("Nice!") bị bỏ qua — không cắt đôi đoạn
        trans = [
            cong_bo("jumping jacks", 100, 160),
            {"label": "Nice!", "support": [500, 540]},
            cong_bo("pushups", 1000, 1060),
            {"label": "That's the end of the session.", "support": [2000, 2060]},
        ]
        ket_qua = plank.tach_doan(trans)
        assert ket_qua == [("jumping jack", 160, 1000), ("pushup", 1060, 2000)]

    def test_thieu_cau_chot_dung_het_video(self):
        trans = [cong_bo("plank taps", 100, 160)]
        ket_qua = plank.tach_doan(trans, tong_khung=3000)
        assert ket_qua == [("plank tap", 160, 3000)]

    def test_thieu_cau_chot_va_thieu_tong_khung_bo_qua(self):
        ket_qua = plank.tach_doan([cong_bo("plank taps", 100, 160)], tong_khung=0)
        assert ket_qua == []  # không biết hết video ở đâu → bỏ đoạn

    def test_dao_nguoc_thoi_gian_bo_qua(self):
        # ranh giới kế bắt đầu TRƯỚC khi câu công bố kết thúc → đoạn vô hiệu, bỏ
        trans = [
            cong_bo("squats", 100, 500),
            cong_bo("pushups", 120, 200),  # trước 500
            {"label": "That's the end of the session.", "support": [900, 960]},
        ]
        ket_qua = plank.tach_doan(trans)
        assert ("squat", 500, 120) not in ket_qua
        assert ("pushup", 200, 900) in ket_qua

    def test_cac_kieu_cau_cong_bo(self):
        # các mẫu câu công bố khác nhau quan sát được trong dữ liệu thật
        trans = [
            {"label": "First up are jumping jacks!", "support": [10, 20]},
            {"label": "It's time for shoulder gators!", "support": [30, 40]},
            {"label": "Let's do some squat kicks!", "support": [50, 60]},
            {"label": "Let's start with the toe touches!", "support": [70, 80]},
            {"label": "Let's get started with deltoid stretch!", "support": [90, 100]},
        ]
        ket_qua = plank.tach_doan(trans, tong_khung=200, fps=1.0)
        # fps=1 để các đoạn 10 khung (dùng để kiểm tên) không bị lọc theo <1 s;
        # tên đã chuẩn hoá: bỏ mạo từ "the" + số nhiều đơn giản (bỏ 1 "s" cuối —
        # "touches" → "touche" là giới hạn đã biết của quy tắc đơn giản)
        assert [ten for ten, _bd, _kt in ket_qua] == [
            "jumping jack",
            "shoulder gator",
            "squat kick",
            "toe touche",
            "deltoid stretch",
        ]

    def test_chuan_hoa_ten(self):
        """Leader lần 3 mục 1a: `the pushups` == `pushups`; bỏ mạo từ + số nhiều."""
        assert plank.chuan_hoa_ten("the pushups") == "pushup"
        assert plank.chuan_hoa_ten("Pushups!") == "pushup"
        assert plank.chuan_hoa_ten("squats") == "squat"
        assert plank.chuan_hoa_ten("jumping jacks") == "jumping jack"
        assert plank.chuan_hoa_ten("a squats") == "squat"
        assert plank.chuan_hoa_ten("some plank taps") == "plank tap"
        assert plank.chuan_hoa_ten("moving plank") == "moving plank"
        assert plank.chuan_hoa_ten("quad stretch.") == "quad stretch"

    def test_cung_ten_lan_hai_la_loi_nhac_tiep_tuc(self):
        """Leader lần 3 mục 1b: câu nhắc tên bài ĐANG LÀM = tiếp tục, KHÔNG cắt;
        chỉ câu nêu bài KHÁC hoặc câu chốt mới mở ranh giới."""
        trans = [
            cong_bo("squats", 100, 160),
            cong_bo("squats", 1000, 1060),  # lời nhắc tiếp tục — không cắt
            {"label": "That's the end of the session.", "support": [2000, 2060]},
        ]
        ket_qua = plank.tach_doan(trans, tong_khung=3000)
        assert ket_qua == [("squat", 160, 2000)]

    def test_gop_cau_cung_bai_ho_le_15_khung(self):
        """Leader lần 3 mục 1c: câu cùng bài liên tiếp hở ≤ 15 khung → gộp thành
        MỘT câu công bố (đoạn bắt đầu sau câu gộp); hở 16 không gộp bản ghi
        (nhưng vẫn không cắt — cùng tên là tiếp tục)."""
        # hở đúng 15 → gộp: đoạn bắt đầu sau KHUNG 200 (hết câu gộp)
        trans = [cong_bo("squats", 100, 160)]
        fb = [cong_bo("squats", 175, 200)]
        ket_qua = plank.tach_doan(trans, tong_khung=600, feedback=fb)
        assert ket_qua == [("squat", 200, 600)]
        # hở 16 → không gộp bản ghi, nhưng cùng tên = tiếp tục → vẫn một đoạn [160,600)
        fb2 = [cong_bo("squats", 176, 200)]
        ket_qua2 = plank.tach_doan(trans, tong_khung=600, feedback=fb2)
        assert ket_qua2 == [("squat", 160, 600)]

    def test_doan_qua_ngan_bi_bo_co_thong_ke(self):
        """Leader lần 3 mục 1d: đoạn < fps khung (< 1 s) bị bỏ, đếm theo lý do."""
        trans = [
            cong_bo("squats", 100, 110),
            cong_bo("pushups", 115, 120),  # đoạn squat [110,115) = 5 khung < 30
            {"label": "That's the end of the session.", "support": [300, 310]},
        ]
        doan, tt = plank.tach_doan_chi_tiet(trans, tong_khung=400, fps=30.0)
        assert ("squat", 110, 115) not in doan
        assert ("pushup", 120, 300) in doan
        assert tt["doan_bi_bo"] == {plank.LY_DO_QUA_NGAN: 1}
        assert tt["co_cau_chot"] is True
        assert tt["so_doan_truoc_loc"] == 2

    def test_hoi_quy_0012_khong_clip_1_khung_pushup_chua_2772_3347(self):
        """Hồi quy từ annotation THẬT buổi 0012 (supports đo trên samples.json
        2026-11-19, bản rút gọn nhúng để chạy không cần dữ liệu): JJ được công bố
        hai câu hở 1 khung ([1203,1247] transitions + [1248,1311] feedback) — bản
        cũ tạo clip 1 khung [1247,1248); 'the pushups' có mạo từ — bản cũ cắt đoạn
        pushup còn 52 khung và làm mất [2772,3347)."""
        trans = [
            cong_bo("high knees", 417, 476),
            cong_bo("jumping jacks", 1203, 1247),
            cong_bo("squats", 1890, 1952),
            cong_bo("pushups", 2568, 2644),
            cong_bo("quad stretch right", 3347, 3417),
            cong_bo("quad stretch left", 3987, 4050),
            {"label": "That's the end of the session.", "support": [4648, 4705]},
        ]
        fb = [
            {"label": "It's time for jumping jacks!", "support": [1248, 1311]},
            {"label": "Let's get started with the pushups!", "support": [2696, 2772]},
            cong_bo("high knees", 417, 476),
            cong_bo("jumping jacks", 1203, 1247),
            cong_bo("squats", 1890, 1952),
            cong_bo("pushups", 2568, 2644),
            cong_bo("quad stretch right", 3347, 3417),
            cong_bo("quad stretch left", 3987, 4050),
        ]
        doan, tt = plank.tach_doan_chi_tiet(trans, tong_khung=0, feedback=fb, fps=30.0)
        # không có clip nào < 30 khung (cụ thể: hết clip 1 khung [1247,1248))
        assert all(kt - bd >= 30 for _t, bd, kt in doan)
        # JJ bắt đầu sau câu công bố GỘP [1203,1311], kết thúc ở câu squats
        jj = next(x for x in doan if x[0] == "jumping jack")
        assert jj == ("jumping jack", 1311, 1890)
        # 'the pushups' chuẩn hoá = 'pushup' = bài đang làm → tiếp tục, KHÔNG cắt;
        # đoạn pushup chứa trọn [2772, 3347)
        pu = next(x for x in doan if x[0] == "pushup")
        assert pu[1] <= 2772 and pu[2] >= 3347
        assert tt["co_cau_chot"] is True
        assert tt["doan_bi_bo"] == {}


# ---------------------------------------------------- build_records_qevd ----


class TestBuildRecordsQevd:
    def _gia_lap(self, tmp_path: Path) -> Path:
        mau = [
            viet_mau_qevd(
                "0026",
                [
                    cong_bo("jumping jacks", 1000, 1100),
                    cong_bo("plank taps", 1821, 1882),
                    {"label": "That's the end of the session.", "support": [2600, 2660]},
                ],
            ),
            viet_mau_qevd(
                "0045",
                [
                    cong_bo("moving plank", 2514, 2572),
                    cong_bo("high knees", 3200, 3260),
                ],
                frame_rate=30.0,
                tong_khung=4800,
            ),
            viet_mau_qevd(
                "0007",  # chỉ bài ngoài 4 lớp chính → 0 bản ghi
                [
                    cong_bo("high knees", 300, 360),
                    cong_bo("toe touchers", 900, 960),
                ],
            ),
        ]
        return viet_samples_json(tmp_path, mau)

    def test_label_variant_n_frames(self, tmp_path):
        file = self._gia_lap(tmp_path)
        records = plank.build_records_qevd(tmp_path, file)
        jj = next(r for r in records if r.clip_id.startswith("qualcomm_fitcoach_qevd:0026"))
        assert jj.label == "jumpingjack" and jj.variant == ""
        assert jj.n_frames == 1821 - 1100  # [hết câu JJ, bắt_đầu câu plank taps]
        pt = next(r for r in records if r.label == "plank" and r.variant == "plank taps")
        assert pt.clip_id == "qualcomm_fitcoach_qevd:0026:1882-2600"
        assert pt.n_frames == 2600 - 1882
        mp = next(r for r in records if r.variant == "moving plank")
        assert mp.label == "plank"
        assert mp.n_frames == 3200 - 2572

    def test_truong_khac_group_path_fps(self, tmp_path):
        file = self._gia_lap(tmp_path)
        records = plank.build_records_qevd(tmp_path, file)
        r = records[0]
        assert r.source == "qualcomm_fitcoach_qevd"
        assert r.group == "qevd:0026"  # cả đoạn của một buổi chung một group
        assert r.path == "raw/qualcomm_fitcoach_qevd/data/0026.mp4"
        assert r.fps == 30.0
        assert (r.width, r.height) == (640, 360)
        assert r.has_keypoints is False
        assert r.official_split == ""

    def test_thieu_cau_chot_n_frames_den_het_video(self, tmp_path):
        file = viet_samples_json(
            tmp_path,
            [viet_mau_qevd("0045", [cong_bo("moving plank", 100, 160)], tong_khung=4800)],
        )
        records = plank.build_records_qevd(tmp_path, file)
        assert len(records) == 1
        assert records[0].n_frames == 4800 - 160

    def test_bai_ngoai_4_lop_bo_qua(self, tmp_path):
        file = self._gia_lap(tmp_path)
        records = plank.build_records_qevd(tmp_path, file)
        assert not any("0007" in r.clip_id for r in records)

    def test_metadata_thieu_fps_loi_ro_rang(self, tmp_path):
        mau = viet_mau_qevd("0001", [cong_bo("squats", 100, 200)])
        del mau["metadata"]["frame_rate"]
        file = viet_samples_json(tmp_path, [mau])
        with pytest.raises(ValueError, match="frame_rate"):
            plank.build_records_qevd(tmp_path, file)

    def test_clip_id_duy_nhat_giua_cac_buoi(self, tmp_path):
        # hai buổi cùng khoảng khung → clip_id vẫn khác nhau nhờ video_id
        mau = [
            viet_mau_qevd("0001", [cong_bo("squats", 100, 200)]),
            viet_mau_qevd("0002", [cong_bo("squats", 100, 200)]),
        ]
        file = viet_samples_json(tmp_path, mau)
        records = plank.build_records_qevd(tmp_path, file)
        assert len({r.clip_id for r in records}) == 2

    def test_validate_qua(self, tmp_path):
        file = self._gia_lap(tmp_path)
        records = plank.build_records_qevd(tmp_path, file)
        assert len(records) == 3  # JJ + plank taps + moving plank (0007 bỏ hết)
        validate(records)


# ---------------------------------------------------- build_records_sana ----


class TestBuildRecordsSana:
    def test_csv_plank_co_ban(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "plank" / "001_angles.csv", so_dong=7)
        records = plank.build_records_sana(tmp_path)
        assert len(records) == 1
        r = records[0]
        assert r.clip_id == "sana_pose_landmarks:plank:001_angles"
        assert r.label == "plank" and r.variant == ""
        assert r.fps == 10.0 and r.n_frames == 7
        assert r.path == "raw/sana_pose_landmarks/sana-csv/plank/001_angles.csv"
        assert r.group == r.clip_id  # person không xác định → mỗi clip một group
        assert r.has_keypoints is False and (r.width, r.height) == (0, 0)

    def test_lop_con_thanh_variant(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "plank" / "regular_plank" / "001_angles.csv")
        records = plank.build_records_sana(tmp_path)
        assert records[0].variant == "regular_plank"
        assert records[0].clip_id == "sana_pose_landmarks:plank/regular_plank:001_angles"

    def test_lop_ngoai_4_lop_bo_qua(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "bicep_curl" / "001_angles.csv")
        viet_csv(tmp_path / "sana-csv" / "plank" / "001_angles.csv")
        records = plank.build_records_sana(tmp_path)
        assert [r.label for r in records] == ["plank"]

    def test_csv_ngoai_thu_muc_lop_loi(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "001_angles.csv")
        with pytest.raises(ValueError, match="thư mục lớp"):
            plank.build_records_sana(tmp_path)

    def test_csv_rong_loi(self, tmp_path):
        file = tmp_path / "sana-csv" / "plank" / "001_angles.csv"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("frame,left_shoulder\n", encoding="utf-8")
        with pytest.raises(ValueError, match="không có dòng dữ liệu"):
            plank.build_records_sana(tmp_path)

    def test_thieu_thu_muc_loi(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            plank.build_records_sana(tmp_path)

    def test_validate_qua(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "plank" / "001_angles.csv")
        viet_csv(tmp_path / "sana-csv" / "plank" / "002_angles.csv", so_dong=9)
        validate(plank.build_records_sana(tmp_path))


# ------------------------------------------------------------ dispatcher ----


class TestDispatcher:
    def test_dispatch_sana(self, tmp_path):
        viet_csv(tmp_path / "sana-csv" / "plank" / "001_angles.csv")
        assert plank.build_records("sana_pose_landmarks", tmp_path) == (
            plank.build_records_sana(tmp_path)
        )

    def test_dispatch_qevd(self, tmp_path):
        file = viet_samples_json(
            tmp_path, [viet_mau_qevd("0001", [cong_bo("squats", 100, 200)])]
        )
        records = plank.build_records("qualcomm_fitcoach_qevd", tmp_path, file)
        assert len(records) == 1 and records[0].label == "squat"

    def test_nguon_la_loi_ro_rang(self):
        with pytest.raises(ValueError, match="nguon không biết"):
            plank.build_records("ucf101")


# ------------------------------------- ranh giới gộp transitions + feedback ----


class TestRanhGioiGopFeedback:
    def test_hoi_quy_0146_plank_ket_thuc_truoc_lunge_jumps(self):
        """Phản hồi checker: 'Moving on to lunge jumps!' của buổi 0146 chỉ nằm
        trong feedback_events (khung 2379–2425) — đoạn plank taps phải kết thúc
        TRƯỚC khung 2379, không bao gồm phần lunge jumps."""
        trans = [
            cong_bo("plank taps", 1703, 1780),
            cong_bo("toe touchers", 3163, 3230),
        ]
        fb = [{"label": "Moving on to lunge jumps!", "support": [2379, 2425]}]
        ket_qua = plank.tach_doan(trans, tong_khung=4800, feedback=fb)
        pt = next(x for x in ket_qua if x[0] == "plank tap")
        assert pt == ("plank tap", 1780, 2379)
        # lunge jumps trở thành một đoạn riêng (tên ngoài 4 lớp — caller tự lọc)
        lj = next(x for x in ket_qua if x[0] == "lunge jump")
        assert lj == ("lunge jump", 2425, 3163)

    def test_loai_trung_cau_ghi_ca_hai_truong(self):
        """Câu chuyển bài xuất hiện ở cả transitions lẫn feedback_events (giao
        nhau) là CÙNG sự kiện → gộp thành một câu công bố, không cắt thừa đoạn."""
        trans = [
            cong_bo("plank taps", 1703, 1780),
            cong_bo("squats", 3163, 3230),
        ]
        fb = [
            cong_bo("plank taps", 1705, 1782),  # trùng — khoảng giao nhau
            {"label": "Love the plank taps!", "support": [1800, 1860]},  # noise
        ]
        ket_qua = plank.tach_doan(trans, tong_khung=4800, feedback=fb)
        ten_ket_qua = [x[0] for x in ket_qua]
        assert ten_ket_qua.count("plank tap") == 1
        # noise không match kiểu công bố → không làm ranh giới; đoạn bắt đầu sau
        # câu công bố GỘP [1703,1782]
        assert ket_qua == [("plank tap", 1782, 3163), ("squat", 3230, 4800)]


# ------------------------------------------------- khoảng khung trong manifest ----


class TestKhoangKhungQevd:
    def test_frame_start_end_n_frames_khop_va_validate(self, tmp_path):
        """Mỗi dòng QEVD mang khoảng khung thật của đoạn; n_frames khớp độ dài."""
        file = viet_samples_json(
            tmp_path,
            [
                viet_mau_qevd(
                    "0026",
                    [
                        cong_bo("jumping jacks", 1000, 1100),
                        cong_bo("plank taps", 1821, 1882),
                        {"label": "That's the end of the session.", "support": [2600, 2660]},
                    ],
                )
            ],
        )
        records = plank.build_records_qevd(tmp_path, file)
        assert len(records) == 2
        for r in records:
            assert r.frame_start > 0 and r.frame_end > r.frame_start
            assert r.n_frames == r.frame_end - r.frame_start
        validate(records)

    def test_hai_doan_khac_nhuan_cung_video_khoang_khac_nhau(self, tmp_path):
        """Cùng một video hai nhãn khác nhau → hai khoảng khung rời nhau, không
        trùng (hồi quy 0026: jumpingjack và plank taps là khung khác nhau)."""
        file = viet_samples_json(
            tmp_path,
            [
                viet_mau_qevd(
                    "0026",
                    [
                        cong_bo("jumping jacks", 1000, 1100),
                        cong_bo("plank taps", 1821, 1882),
                        {"label": "That's the end of the session.", "support": [2600, 2660]},
                    ],
                )
            ],
        )
        records = plank.build_records_qevd(tmp_path, file)
        jj = next(r for r in records if r.label == "jumpingjack")
        pt = next(r for r in records if r.label == "plank")
        assert jj.path == pt.path  # cùng một file video buổi
        assert jj.frame_end <= pt.frame_start  # hai khoảng rời nhau
        assert (jj.frame_start, jj.frame_end) != (pt.frame_start, pt.frame_end)

    def test_validate_bat_n_frames_lech_khoang(self):
        """n_frames không khớp frame_end - frame_start → chặn (path cả buổi nhưng
        khoảng lệch là lỗi đúng như checker phát hiện)."""
        with pytest.raises(ValueError, match="không khớp khoảng khung"):
            validate([tao_record_qevd(frame_start=100, frame_end=200, n_frames=50)])

    def test_validate_bat_khoang_sai(self):
        # n_frames dùng giá trị hợp lệ (>0) để chạm đúng kiểm khoảng khung
        with pytest.raises(ValueError, match="không hợp lệ"):
            validate([tao_record_qevd(frame_start=300, frame_end=100, n_frames=1)])
        with pytest.raises(ValueError, match="rỗng"):
            validate([tao_record_qevd(frame_start=150, frame_end=150, n_frames=1)])


def tao_record_qevd(**sua) -> ClipRecord:
    """Bản ghi kiểu QEVD để test validate khoảng khung."""
    goc = dict(
        clip_id="qualcomm_fitcoach_qevd:0026:1882-2462",
        source="qualcomm_fitcoach_qevd",
        label="plank",
        variant="plank taps",
        group="qevd:0026",
        path="raw/qualcomm_fitcoach_qevd/data/0026.mp4",
        fps=30.0,
        n_frames=580,
        width=640,
        height=360,
        has_keypoints=False,
        official_split="",
        frame_start=1882,
        frame_end=2462,
    )
    goc.update(sua)
    return ClipRecord(**goc)


# ---------------------------------------------------- helper fetch_plank ----


class TestFetchPlankHelper:
    def test_ngan_sach_tong_mot_lan(self):
        """Leader lần 3 mục 2: cộng TỔNG các nguồn được chọn rồi kiểm MỘT lần —
        QEVD giả 990.000.000 + Sana 29.232.738 = 1.019.232.738 phải dừng."""
        with pytest.raises(SystemExit, match="ngân sách"):
            fp.kiem_ngan_sach_tong(
                {
                    "qualcomm_fitcoach_qevd": 990_000_000,
                    "sana_pose_landmarks": 29_232_738,
                }
            )
        # tổng hiện tại của đề tài ≈ 0.69 GB nguồn — phải qua
        fp.kiem_ngan_sach_tong(
            {
                "qualcomm_fitcoach_qevd": 656_355_342,
                "sana_pose_landmarks": 29_232_738,
            }
        )

    def _vieth_checksums(self, tam: Path, thanh_vien: list[tuple[str, bytes]]) -> None:
        """checksums.json đúng quy tắc mới: _members + mục checksum từng thành viên."""
        muc: dict = {"_members": []}
        for ten, noi_dung in thanh_vien:
            file = tam / ten
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(noi_dung)
            muc[ten] = {
                "size": len(noi_dung),
                "sha256": hashlib.sha256(noi_dung).hexdigest(),
            }
            muc["_members"].append(ten)
        (tam / "checksums.json").write_text(
            json.dumps({"sana_pose_landmarks": muc}), encoding="utf-8"
        )

    def test_sana_da_du_day_du(self, tmp_path):
        self._vieth_checksums(
            tmp_path, [("README.md", b"doc"), ("sana-csv/plank/001.csv", b"a,b\n1,2\n")]
        )
        assert fp.sana_da_du(tmp_path) is True

    def test_thieu_muc_checksum_mot_thanh_vien(self, tmp_path):
        """Leader lần 3 mục 3: _members liệt kê đủ nhưng thiếu mục checksum của
        MỘT thành viên (các mục còn lại checksum đúng) → False."""
        self._vieth_checksums(
            tmp_path, [("README.md", b"doc"), ("sana-csv/plank/001.csv", b"a,b\n1,2\n")]
        )
        ck = json.loads((tmp_path / "checksums.json").read_text(encoding="utf-8"))
        del ck["sana_pose_landmarks"]["sana-csv/plank/001.csv"]
        (tmp_path / "checksums.json").write_text(json.dumps(ck), encoding="utf-8")
        assert fp.sana_da_du(tmp_path) is False

    def test_sana_da_du_thieu_tep_khong_bo_qua(self, tmp_path):
        """Phản hồi checker: thiếu tệp so với checksums.json → KHÔNG được bỏ qua."""
        self._vieth_checksums(tmp_path, [("README.md", b"doc")])
        (tmp_path / "README.md").unlink()  # thiếu tệp
        assert fp.sana_da_du(tmp_path) is False

    def test_sana_da_du_sai_checksum_khong_bo_qua(self, tmp_path):
        self._vieth_checksums(tmp_path, [("README.md", b"doc")])
        (tmp_path / "README.md").write_bytes(b"da bi sua")  # nội dung khác
        assert fp.sana_da_du(tmp_path) is False

    def test_sana_da_du_khong_co_checksums(self, tmp_path):
        assert fp.sana_da_du(tmp_path) is False

    def test_sana_da_du_checksums_cu_khong_members_khong_bo_qua(self, tmp_path):
        """checksums.json cũ (không có _members) chưa đủ để bỏ qua tải."""
        (tmp_path / "checksums.json").write_text(
            json.dumps({"sana_pose_landmarks": {"README.md": {"size": 3, "sha256": "x"}}}),
            encoding="utf-8",
        )
        assert fp.sana_da_du(tmp_path) is False


# ------------------------------------------------ dữ liệu thật (marker data) ----


@pytest.mark.data
def test_toan_bo_74_buoi_khong_doan_qua_ngan():
    """Leader lần 3 mục 1d: chạy bộ tách trên TOÀN BỘ 74 buổi thật — không đoạn
    nào ngắn hơn fps khung (< 1 s). Cần dữ liệu thật trong FITCOACH_DATA."""
    from fitcoach.paths import raw_dir

    file_nhan = raw_dir(plank.NGUON_QEVD) / "samples.json"
    if not file_nhan.exists():
        pytest.skip("Thiếu dữ liệu thật QEVD (samples.json)")
    samples = json.loads(file_nhan.read_text(encoding="utf-8"))["samples"]
    so_doan = 0
    for mau in samples:
        meta = mau.get("metadata") or {}
        fps = float(meta.get("frame_rate") or 30.0)
        doan, _tt = plank.tach_doan_chi_tiet(
            ((mau.get("transitions") or {}).get("detections")) or [],
            int(meta.get("total_frame_count") or 0),
            ((mau.get("feedback_events") or {}).get("detections")) or [],
            fps=fps,
        )
        for ten, bd, kt in doan:
            so_doan += 1
            assert kt - bd >= fps, (mau["video_id"], ten, bd, kt)
    assert so_doan > 0  # có đọc được dữ liệu thật


# ------------------------------------------- A06: đoạn nghỉ + hướng QEVD ----


CAU_CHOT = "That's the end of the session."


class TestTachDoanNghi:
    def test_nghi_dau_va_nghi_cuoi(self):
        doan = plank.tach_doan_nghi(
            [
                cong_bo("jumping jacks", 300, 360),
                cong_bo("squats", 1000, 1060),
                {"label": CAU_CHOT, "support": [2000, 2090]},
            ],
            tong_khung=2400,
        )
        # đầu: tới khung BẮT ĐẦU câu công bố đầu; cuối: từ khung KẾT THÚC câu chốt
        assert doan == [("nghi_dau", 0, 300), ("nghi_cuoi", 2090, 2400)]

    def test_doan_ngan_hon_2s_bi_bo(self):
        doan = plank.tach_doan_nghi(
            [cong_bo("squats", 59, 100), {"label": CAU_CHOT, "support": [500, 541]}],
            tong_khung=600,
        )
        assert doan == []  # 59 khung < 60; 600 - 541 = 59 < 60

    def test_khong_cau_chot_khong_co_nghi_cuoi(self):
        doan = plank.tach_doan_nghi([cong_bo("squats", 300, 360)], tong_khung=5000)
        assert doan == [("nghi_dau", 0, 300)]

    def test_cau_chot_truoc_cong_bo_cuoi_bi_bo(self):
        doan = plank.tach_doan_nghi(
            [
                cong_bo("squats", 300, 360),
                {"label": CAU_CHOT, "support": [800, 860]},
                cong_bo("pushups", 900, 960),
            ],
            tong_khung=3000,
        )
        assert doan == [("nghi_dau", 0, 300)]

    def test_doc_ca_feedback(self):
        doan = plank.tach_doan_nghi(
            [cong_bo("squats", 300, 360)],
            tong_khung=3000,
            feedback=[{"label": CAU_CHOT, "support": [2500, 2560]}],
        )
        assert doan == [("nghi_dau", 0, 300), ("nghi_cuoi", 2560, 3000)]


class TestXoayQevd:
    def test_buoi_cu_nam_ngang_buoi_moi_dung(self):
        assert plank.xoay_qevd("0006") == 90
        assert plank.xoay_qevd("0089") == 90
        assert plank.xoay_qevd("0145") == 0
        assert plank.xoay_qevd("0214") == 0

    def test_ma_khong_phai_so_loi(self):
        with pytest.raises(ValueError, match="video_id"):
            plank.xoay_qevd("abc")


class TestBuildRecordsQevdNghi:
    def test_ban_ghi_khong_tap(self, tmp_path):
        from fitcoach import LOP_KHONG_TAP

        file = viet_samples_json(
            tmp_path,
            [
                viet_mau_qevd(
                    "0026",
                    [cong_bo("jumping jacks", 300, 360), {"label": CAU_CHOT, "support": [4000, 4060]}],
                    tong_khung=4800,
                ),
                viet_mau_qevd("0180", [cong_bo("squats", 400, 460)], tong_khung=4800),
            ],
        )
        recs = plank.build_records_qevd_nghi(root=tmp_path, samples_json=file)
        assert [(r.clip_id, r.variant, r.rotate) for r in recs] == [
            ("qualcomm_fitcoach_qevd:0026:nghi:0-300", "nghi_dau", 90),
            ("qualcomm_fitcoach_qevd:0026:nghi:4060-4800", "nghi_cuoi", 90),
            ("qualcomm_fitcoach_qevd:0180:nghi:0-400", "nghi_dau", 0),
        ]
        assert all(r.label == LOP_KHONG_TAP for r in recs)
        assert recs[0].group == "qevd:0026" and recs[2].group == "qevd:0180"
        assert recs[1].n_frames == 740
        validate(recs)

    def test_ban_ghi_tap_cung_co_rotate(self, tmp_path):
        file = viet_samples_json(
            tmp_path, [viet_mau_qevd("0026", [cong_bo("squats", 100, 200)])]
        )
        recs = plank.build_records_qevd(root=tmp_path, samples_json=file)
        assert recs and all(r.rotate == 90 for r in recs)


@pytest.mark.data
def test_nghi_74_buoi_that():
    """Dữ liệu thật: mỗi buổi có đoạn nghỉ đầu (≥ 7 s đo được) và nghỉ cuối."""
    from fitcoach.paths import raw_dir

    file_nhan = raw_dir(plank.NGUON_QEVD) / "samples.json"
    if not file_nhan.exists():
        pytest.skip("Thiếu dữ liệu thật QEVD (samples.json)")
    recs = plank.build_records_qevd_nghi(samples_json=file_nhan)
    dau = [r for r in recs if r.variant == "nghi_dau"]
    cuoi = [r for r in recs if r.variant == "nghi_cuoi"]
    assert len(dau) == 74 and len(cuoi) >= 70  # đo 2026-11-26: 73 (1 buổi nghỉ cuối < 2 s)
    assert min(r.n_frames for r in dau) >= 7 * 30
    validate(recs)
