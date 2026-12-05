"""Kiểm tra chọn người, làm mượt và pipeline pose với dữ liệu giả lập."""

import numpy as np
import pytest
import torch

import fitcoach.pose.tracker as tracker
from fitcoach.pose.dataset import MEAN_IMAGENET, STD_IMAGENET
from fitcoach.video.io import Frame


@pytest.mark.parametrize(
    ("chinh_sach", "mong_doi"),
    [("diem_cao", 0), ("to_nhat", 1), ("diem_x_dien_tich", 1), ("bam_theo", 1)],
)
def test_chon_hop_theo_chinh_sach(chinh_sach, mong_doi):
    hop = np.array([[5, 5, 15, 15, 0.99], [30, 10, 90, 90, 0.70]])
    assert tracker.chon_hop(hop, (100, 100), chinh_sach=chinh_sach) == mong_doi


def test_chon_hop_co_alpha_bang_khong():
    hop = np.array([[5, 5, 15, 15, 0.99], [30, 10, 90, 90, 0.70]])
    assert tracker.chon_hop(hop, (100, 100), chinh_sach="diem_x_dien_tich", alpha=0) == 0


def test_chon_hop_bam_theo_iou_lon_nhat():
    hop = np.array([[5, 5, 65, 65, 0.95], [40, 20, 56, 60, 0.65], [41, 20, 61, 60, 0.55]])
    truoc = np.array([40, 20, 60, 60])
    assert tracker.chon_hop(hop, (100, 100), hop_truoc=truoc) == 2


def test_chon_hop_bam_theo_khi_iou_duoi_nguong():
    hop = np.array([[5, 5, 70, 70, 0.95], [80, 10, 95, 60, 0.65]])
    truoc = np.array([90, 10, 105, 60])
    assert tracker.chon_hop(hop, (120, 100), hop_truoc=truoc, iou_min=0.3) == 0


def test_chon_hop_loc_diem_va_giu_chi_so_goc():
    hop = np.array([[0, 0, 100, 100, 0.29], [30, 10, 90, 90, 0.30]])
    assert tracker.chon_hop(hop, (100, 100), chinh_sach="to_nhat") == 1
    assert tracker.chon_hop(hop, (100, 100), diem_min=0.31) is None
    assert tracker.chon_hop(np.empty((0, 5)), (100, 100)) is None


@pytest.mark.parametrize("chinh_sach", ["diem_cao", "to_nhat", "diem_x_dien_tich", "bam_theo"])
def test_chon_hop_hoa_diem_giu_chi_so_nho(chinh_sach):
    hop = np.array([[10, 20, 50, 80, 0.5], [30, 20, 70, 80, 0.5]])
    assert tracker.chon_hop(hop, (100, 100), chinh_sach=chinh_sach, hop_truoc=[20, 20, 60, 80]) == 0


def test_bam_nguoi_giu_du_so_khung_va_quen_hop_cu():
    nguoi = tracker.BamNguoi(giu_toi_da=2)
    hop_cu = [[10, 10, 50, 80, 0.7]]
    rong = np.empty((0, 5))
    kich_thuoc = (100, 100)
    assert nguoi.cap_nhat(rong, kich_thuoc, 0.0) is None
    np.testing.assert_array_equal(nguoi.cap_nhat(hop_cu, kich_thuoc, 0.1), hop_cu[0][:4])
    for t in (0.2, 0.3):
        np.testing.assert_array_equal(nguoi.cap_nhat(rong, kich_thuoc, t), hop_cu[0][:4])
    assert nguoi.cap_nhat(rong, kich_thuoc, 0.4) is None
    hai_hop = [[10, 10, 50, 80, 0.7], [50, 0, 100, 100, 0.9]]
    np.testing.assert_array_equal(nguoi.cap_nhat(hai_hop, kich_thuoc, 0.5), hai_hop[1][:4])


def test_bam_nguoi_doi_chieu_hop_tho_va_giu_hop_da_muot():
    nguoi = tracker.BamNguoi(giu_toi_da=1, muot_hop={})
    kich_thuoc = (120, 100)
    nguoi.cap_nhat([[0, 0, 60, 60, 0.9]], kich_thuoc, 0.0)
    hop_muot = nguoi.cap_nhat([[25, 0, 85, 60, 0.9]], kich_thuoc, 1 / 30)
    assert 0 < hop_muot[0] < 10
    np.testing.assert_array_equal(nguoi.cap_nhat([], kich_thuoc, 2 / 30), hop_muot)
    hai_hop = [[0, 0, 60, 60, 0.95], [45, 0, 105, 60, 0.5]]
    assert nguoi.cap_nhat(hai_hop, kich_thuoc, 3 / 30)[0] > hop_muot[0]


def test_bam_nguoi_reset_bo_nho_va_bo_loc():
    nguoi = tracker.BamNguoi(giu_toi_da=1, muot_hop={})
    kich_thuoc = (120, 100)
    nguoi.cap_nhat([[10, 10, 40, 70, 0.7]], kich_thuoc, 0.0)
    nguoi.reset()
    assert nguoi.cap_nhat([], kich_thuoc, 0.0) is None
    hop_moi = [[70, 10, 110, 80, 0.9]]
    np.testing.assert_array_equal(nguoi.cap_nhat(hop_moi, kich_thuoc, 0.1), hop_moi[0][:4])


def test_bam_nguoi_dung_hop_tho_neu_bo_loc_lam_dao_goc():
    nguoi = tracker.BamNguoi(muot_hop={"beta": 0.1})
    kich_thuoc = (120, 100)
    nguoi.cap_nhat([[0, 0, 100, 30, 0.9]], kich_thuoc, 0.0)
    nguoi.cap_nhat([[95, 0, 100, 30, 0.9]], kich_thuoc, 1 / 30)
    hop_tho = [[110, 0, 111, 30, 0.9]]
    np.testing.assert_array_equal(nguoi.cap_nhat(hop_tho, kich_thuoc, 2 / 30), hop_tho[0][:4])


NHO = [10, 10, 30, 50, 0.9]   # người đang bám, diện tích 800
TO = [50, 0, 100, 100, 0.5]   # người to hơn ~6 lần


def test_bam_nguoi_doi_sang_nguoi_to_hon_sau_du_so_khung():
    nguoi = tracker.BamNguoi(ty_le_doi=1.5, khung_doi=3)
    nguoi.cap_nhat([NHO], (100, 100), 0.0)
    for k in range(1, 3):
        np.testing.assert_array_equal(nguoi.cap_nhat([NHO, TO], (100, 100), k / 30), NHO[:4])
    np.testing.assert_array_equal(nguoi.cap_nhat([NHO, TO], (100, 100), 3 / 30), TO[:4])
    # Sau khi đổi thì bám người mới.
    np.testing.assert_array_equal(nguoi.cap_nhat([NHO, TO], (100, 100), 4 / 30), TO[:4])


def test_bam_nguoi_khong_doi_khi_nguoi_to_chi_thoang_qua():
    nguoi = tracker.BamNguoi(ty_le_doi=1.5, khung_doi=3)
    nguoi.cap_nhat([NHO], (100, 100), 0.0)
    chuoi = [[NHO, TO], [NHO, TO], [NHO], [NHO, TO], [NHO, TO]]
    for k, hop in enumerate(chuoi, start=1):
        np.testing.assert_array_equal(nguoi.cap_nhat(hop, (100, 100), k / 30), NHO[:4])


def test_bam_nguoi_khong_doi_khi_tat_luat_hoac_khong_to_du():
    tat = tracker.BamNguoi(khung_doi=1)
    vua = tracker.BamNguoi(ty_le_doi=10, khung_doi=1)
    for nguoi in (tat, vua):
        nguoi.cap_nhat([NHO], (100, 100), 0.0)
        np.testing.assert_array_equal(nguoi.cap_nhat([NHO, TO], (100, 100), 1 / 30), NHO[:4])


def test_bam_nguoi_doi_nguoi_thi_bo_loc_bat_dau_lai():
    nguoi = tracker.BamNguoi(ty_le_doi=1.5, khung_doi=1, muot_hop={})
    nguoi.cap_nhat([NHO], (100, 100), 0.0)
    # Hộp nhảy thẳng sang người mới, không trượt dần qua khoảng giữa hai người.
    np.testing.assert_array_equal(nguoi.cap_nhat([NHO, TO], (100, 100), 1 / 30), TO[:4])


def test_bam_nguoi_diem_cao_khong_uu_tien_hop_truoc():
    nguoi = tracker.BamNguoi(chinh_sach="diem_cao")
    nguoi.cap_nhat([[10, 10, 40, 70, 0.7]], (120, 100), 0.0)
    hai_hop = [[10, 10, 40, 70, 0.7], [70, 10, 80, 40, 0.9]]
    np.testing.assert_array_equal(nguoi.cap_nhat(hai_hop, (120, 100), 0.1), hai_hop[1][:4])


def test_one_euro_giu_tin_hieu_hang_voi_khoang_thoi_gian_khong_deu():
    loc = tracker.OneEuroFilter(beta=0.5)
    mau = np.arange(12).reshape(2, 3, 2)
    for t in (0.0, 0.03, 0.2, 0.21):
        np.testing.assert_allclose(loc(mau, t), mau)


def test_one_euro_giam_nhieu_trang():
    loc = tracker.OneEuroFilter()
    mau = 7 + np.random.default_rng(42).normal(size=(300, 3))
    ket_qua = np.array([loc(x, i / 30) for i, x in enumerate(mau)])
    assert ket_qua[30:].var() < 0.3 * mau[30:].var()


def test_one_euro_beta_lon_bam_buoc_nhay_nhanh_hon():
    loc_cham = tracker.OneEuroFilter(beta=0.0)
    loc_nhanh = tracker.OneEuroFilter(beta=0.5)
    loc_cham([0.0], 0.0)
    loc_nhanh([0.0], 0.0)
    cham = loc_cham([20.0], 1 / 30)[0]
    nhanh = loc_nhanh([20.0], 1 / 30)[0]
    assert 0 < cham < nhanh < 20


def test_one_euro_dung_thoi_gian_thuc():
    loc = tracker.OneEuroFilter(min_cutoff=1.0)
    loc(np.array(0.0), 0.0)
    assert loc(np.array(10.0), 1 / (2 * np.pi)) == pytest.approx(5.0)


@pytest.mark.parametrize("t", [1.0, 0.5])
def test_one_euro_tu_choi_thoi_gian_khong_tang(t):
    loc = tracker.OneEuroFilter()
    loc([0.0], 1.0)
    with pytest.raises(ValueError, match="tăng"):
        loc([1.0], t)
    loc.reset()
    np.testing.assert_array_equal(loc([1.0], t), [1.0])


class DetectorGia:
    def __init__(self, hop):
        self.hop = np.asarray(hop, dtype=np.float32).reshape(-1, 5)

    def detect(self, frame_bgr):
        return self.hop


class PoseGia(torch.nn.Module):
    input_size = (80, 120)

    def __init__(self, diem):
        super().__init__()
        self.diem = diem

    def forward(self, anh):
        assert anh.shape == (1, 3, *self.input_size)
        assert not self.training
        assert torch.is_inference_mode_enabled()
        return {"diem": self.diem[None]}

    def decode(self, dau_ra):
        return dau_ra["diem"]


@pytest.fixture
def anh_va_pose():
    anh = np.empty((180, 320, 3), dtype=np.uint8)
    anh[:] = [10, 20, 30]
    hop = [90, 30, 210, 90]
    cac_diem = [[60, 40], [0, 0], [119, 0], [0, 79], [119, 79]]
    diem = np.column_stack((np.resize(cac_diem, (17, 2)), np.linspace(0.1, 0.9, 17)))
    return anh, hop, diem


def test_cat_nguoi_anh_chw_chuan_hoa_va_affine_nghich(anh_va_pose):
    anh, hop, _ = anh_va_pose
    anh_cat, nghich = tracker.cat_nguoi(anh, hop, input_size=(80, 120))
    assert anh_cat.shape == (3, 80, 120)
    assert anh_cat.dtype == torch.float32
    mong_doi = (np.array([30, 20, 10]) / 255.0 - MEAN_IMAGENET) / STD_IMAGENET
    torch.testing.assert_close(anh_cat[:, 40, 60], torch.tensor(mong_doi, dtype=torch.float32))
    np.testing.assert_allclose(nghich, [[1.25, 0, 75], [0, 1.25, 10]], atol=1e-4)


def test_pose_pipeline_dua_cac_khop_ve_anh_goc(anh_va_pose):
    anh, hop, diem = anh_va_pose
    pipeline = tracker.PosePipeline(DetectorGia([hop + [0.9]]), PoseGia(diem))
    ket_qua = pipeline.process(anh, 0.0)
    np.testing.assert_array_equal(ket_qua["box"], hop)
    np.testing.assert_allclose(ket_qua["keypoints"][:, :2], [75, 10] + 1.25 * diem[:, :2], atol=0.1)
    np.testing.assert_array_equal(ket_qua["keypoints"][:, 2], diem[:, 2])


def test_pose_pipeline_ho_tro_model_co_giao_dien_toi_thieu(anh_va_pose):
    anh, hop, diem = anh_va_pose

    class ModelToiThieu:
        input_size = (80, 120)

        def __call__(self, anh):
            assert torch.is_inference_mode_enabled()
            return {"diem": diem[None]}

        def decode(self, dau_ra):
            return dau_ra["diem"]

    pipeline = tracker.PosePipeline(DetectorGia([hop + [0.9]]), ModelToiThieu())
    assert pipeline.process(anh, 0.0)["keypoints"].shape == (17, 3)


def test_pose_pipeline_mac_dinh_dung_cau_hinh_app_va_giu_hop_khi_hut(anh_va_pose):
    anh, hop, diem = anh_va_pose
    detector = DetectorGia([hop + [0.9]])
    pipeline = tracker.PosePipeline(detector, PoseGia(diem))
    assert pipeline.bam_nguoi.chinh_sach == tracker.CAU_HINH_APP["chinh_sach"]
    pipeline.process(anh, 0.0)
    detector.hop = np.empty((0, 5))
    for k in range(1, tracker.CAU_HINH_APP["giu_toi_da"] + 1):
        np.testing.assert_allclose(pipeline.process(anh, k / 30)["box"], hop)
    assert pipeline.process(anh, 1.0)["box"] is None


def test_pose_pipeline_ha_nguong_detector_bang_diem_min(anh_va_pose):
    # P10 đo với hộp detector ≥ 0,05 rồi BamNguoi lọc ở diem_min = 0,2; app phải giữ được hộp 0,25.
    anh, hop, diem = anh_va_pose
    detector = DetectorGia([hop + [0.25]])
    detector.score_thr = 0.3
    pipeline = tracker.PosePipeline(detector, PoseGia(diem))
    assert detector.score_thr == tracker.CAU_HINH_APP["diem_min"]
    np.testing.assert_allclose(pipeline.process(anh, 0.0)["box"], hop)
    # Ngưỡng detector đã thấp hơn thì không nâng lên.
    detector.score_thr = 0.05
    tracker.PosePipeline(detector, PoseGia(diem))
    assert detector.score_thr == 0.05


def test_pose_pipeline_bo_loc_chi_cham_vao_xy_va_reset_khi_mat(anh_va_pose):
    anh, hop, diem = anh_va_pose
    detector = DetectorGia([hop + [0.9]])
    pose = PoseGia(diem.copy())
    # Tracker không giữ hộp, để mất phát hiện là trả None ngay.
    pipeline = tracker.PosePipeline(detector, pose, bam_nguoi=tracker.BamNguoi(), loc_khop={})
    dau = pipeline.process(anh, 0.0)["keypoints"]
    pose.diem[:, 0] += 10
    pose.diem[:, 2] = 0.8
    sau = pipeline.process(anh, 1 / 30)["keypoints"]
    assert np.all(dau[:, 0] < sau[:, 0])
    assert np.all(sau[:, 0] < dau[:, 0] + 12.5)
    np.testing.assert_array_equal(sau[:, 2], 0.8)
    detector.hop = np.empty((0, 5))
    assert pipeline.process(anh, 2 / 30) == {"box": None, "keypoints": None}
    detector.hop = np.array([hop + [0.9]])
    sau_mat = pipeline.process(anh, 3 / 30)["keypoints"]
    np.testing.assert_allclose(sau_mat[:, :2], [75, 10] + 1.25 * pose.diem[:, :2], atol=0.1)


def test_pose_pipeline_doc_dau_thoi_gian_va_reset_moi_clip(anh_va_pose, monkeypatch):
    anh, hop, diem = anh_va_pose
    cac_khung = [Frame(0, 0.0, anh), Frame(3, 100.0, anh)]

    def doc_khung(path, target_fps, max_side):
        assert (path, target_fps, max_side) == ("clip.avi", 10, 320)
        yield from cac_khung

    monkeypatch.setattr(tracker, "iter_frames", doc_khung)
    pipeline = tracker.PosePipeline(DetectorGia([hop + [0.9]]), PoseGia(diem), loc_khop={})
    xu_ly = pipeline.process
    thoi_gian = []

    def ghi_thoi_gian(anh, t):
        thoi_gian.append(t)
        return xu_ly(anh, t)

    monkeypatch.setattr(pipeline, "process", ghi_thoi_gian)
    for _ in range(2):
        cac_cap = list(pipeline.process_video("clip.avi", target_fps=10, max_side=320))
        assert [khung.index for khung, _ in cac_cap] == [0, 3]
        assert all(ket_qua["keypoints"].shape == (17, 3) for _, ket_qua in cac_cap)
    assert thoi_gian == [0.0, 0.1, 0.0, 0.1]
