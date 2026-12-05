"""Đánh giá làm mượt theo thời gian cho app (task A07).

Cách dùng (python -X utf8):

    python scripts/seq/danh_gia_lam_muot.py                       # mặc định: s1c_tang3_n1_lam_sach, rf+knn, 10 seed
    python scripts/seq/danh_gia_lam_muot.py --models rf --seeds 0,1,2

Lặp lại ĐÚNG vòng fold của ``run_experiment`` cho model nhanh (RF/kNN): cùng cách chia
(``chia_fold`` của config), cùng bỏ cửa sổ đứng yên khỏi train, cùng ``class_weight``.
Mỗi fold: train một lần → xác suất cửa sổ test → thử mọi cách làm mượt trên CÙNG
xác suất đó (so sánh ghép cặp sạch).

Hai bối cảnh đo:

- ``trong_clip``: làm mượt riêng từng clip (không có chuyển bài) — giống cách A06 đo.
  Chỉ cho thấy phần lợi, KHÔNG thấy độ trễ.
- ``luong``: ghép clip test theo thứ tự ngẫu nhiên rồi làm mượt liên tục qua ranh
  giới clip. Clip chỉ dài ~6 s nên cứ ~9 s lại đổi bài → phạt độ trễ quá nặng
  (trường hợp xấu nhất).
- ``buoi_tap``: ghép thành buổi tập giả lập — khối cùng nhãn ≥ ``--khoi-giay`` giây
  (mặc định 30), nghỉ xen giữa các khối tập. Gần app thật nhất; dùng để chọn tham số.

Kết quả: ``<out>.json`` (mọi lượt + tổng hợp + kiểm định) và ``<out>.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import wilcoxon

REPO_GOC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_GOC / "src"))
sys.path.insert(0, str(REPO_GOC / "scripts" / "seq"))

from fitcoach.data.split import CAC_CACH_CHIA_FOLD  # noqa: E402
from fitcoach.seq import baselines as bl  # noqa: E402
from fitcoach.seq import experiment as ex  # noqa: E402
from fitcoach.seq.lam_muot import (  # noqa: E402
    do_tre_chuyen,
    lam_muot,
    so_doan_sai,
    thu_tu_buoi_tap,
    thu_tu_luong,
)

# (cách, tham số) — (trung_binh, 1) là KHÔNG làm mượt (mốc so sánh)
LUOI_MAC_DINH: list[tuple[str, int]] = [
    ("trung_binh", 1),
    ("trung_binh", 3),
    ("trung_binh", 5),
    ("trung_binh", 7),
    ("trung_binh", 9),
    ("bo_phieu", 3),
    ("bo_phieu", 5),
    ("bo_phieu", 7),
    ("giu", 2),
    ("giu", 3),
    ("giu", 4),
]
MOC = ("trung_binh", 1)


def _tao_model(ten: str, can_bang: bool):
    if ten == "rf":
        return bl.RFBaseline(class_weight="balanced") if can_bang else bl.RFBaseline()
    if ten == "knn":
        return bl.KNNBaseline()
    raise ValueError(f"chỉ hỗ trợ rf / knn, nhận {ten!r}")


def _metric(y: np.ndarray, p: np.ndarray, cac_lop, hop_s: float) -> dict:
    loi = ex.ty_le_loi_khong_tap(y, p, cac_lop)
    so_phut = len(y) * hop_s / 60.0
    return {
        "f1_cua_so": ex.f1_cua_so(y, p),
        "nghi_thanh_tap": loi["ty_le_khong_tap_bi_doan_la_tap"],
        "tap_thanh_nghi": loi["ty_le_tap_bi_doan_la_khong_tap"],
        "doan_sai_moi_phut": so_doan_sai(y, p) / so_phut if so_phut > 0 else None,
    }


def danh_gia_mot_fold(
    proba: np.ndarray,
    y_te: np.ndarray,
    clip_te: np.ndarray,
    cac_lop,
    hop_s: float,
    rng: np.random.Generator,
    luoi: list[tuple[str, int]],
    khoi_cua_so: int = 60,
) -> dict:
    """Xác suất cửa sổ test của MỘT fold → metric từng (bối cảnh, cách, tham số)."""
    thu_tu = thu_tu_luong(clip_te, rng)
    y_luong = y_te[thu_tu]
    lop_nghi = list(cac_lop).index("khong_tap") if "khong_tap" in cac_lop else None
    thu_tu_bt = thu_tu_buoi_tap(clip_te, y_te, rng, lop_nghi, khoi_cua_so)
    y_bt = y_te[thu_tu_bt]
    cac_clip = np.unique(clip_te)
    ket_qua: dict = {}
    for cach, ts in luoi:
        khoa = f"{cach}:{ts}"
        # trong clip: làm mượt riêng từng clip, ghép lại theo thứ tự gốc
        p_clip = np.empty_like(y_te)
        for c in cac_clip:
            vi_tri = np.flatnonzero(clip_te == c)
            p_clip[vi_tri] = lam_muot(proba[vi_tri], cach, ts)
        ket_qua[khoa] = {"trong_clip": _metric(y_te, p_clip, cac_lop, hop_s)}
        # luồng / buổi tập: làm mượt liên tục qua ranh giới clip
        for ten_bc, tt, y_bc in (("luong", thu_tu, y_luong), ("buoi_tap", thu_tu_bt, y_bt)):
            p_bc = lam_muot(proba[tt], cach, ts)
            tre = do_tre_chuyen(y_bc, p_bc)
            m = _metric(y_bc, p_bc, cac_lop, hop_s)
            m["do_tre_tb_giay"] = float(np.mean([t for t, _ in tre])) * hop_s if tre else None
            m["ty_le_chuyen_khong_bat_kip"] = (
                float(np.mean([not ok for _, ok in tre])) if tre else None
            )
            m["so_chuyen"] = len(tre)
            ket_qua[khoa][ten_bc] = m
    return ket_qua


def _tong_hop(cac_lan: list[dict], luoi, cac_model) -> dict:
    """Trung bình mọi lượt + Wilcoxon ghép cặp so với không làm mượt (bối cảnh luồng)."""
    tong: dict = {}
    for ten in cac_model:
        lan_m = [l for l in cac_lan if l["model"] == ten]
        tong[ten] = {}
        for cach, ts in luoi:
            khoa = f"{cach}:{ts}"
            muc: dict = {}
            for bc in ("trong_clip", "luong", "buoi_tap"):
                cac_chi_so = lan_m[0]["ket_qua"][khoa][bc].keys()
                muc[bc] = {}
                for cs in cac_chi_so:
                    v = [l["ket_qua"][khoa][bc][cs] for l in lan_m]
                    v = [x for x in v if x is not None]
                    muc[bc][cs] = float(np.mean(v)) if v else None
            # kiểm định ghép cặp (luồng) so với mốc
            kiem: dict = {}
            if (cach, ts) != MOC:
                for bc, cs in ((b_, c_) for b_ in ("buoi_tap", "luong")
                               for c_ in ("f1_cua_so", "nghi_thanh_tap", "doan_sai_moi_phut")):
                    a = np.array([l["ket_qua"][khoa][bc][cs] for l in lan_m], dtype=float)
                    b = np.array(
                        [l["ket_qua"][f"{MOC[0]}:{MOC[1]}"][bc][cs] for l in lan_m],
                        dtype=float,
                    )
                    h = a - b
                    h = h[np.isfinite(h)]
                    p = float(wilcoxon(h).pvalue) if len(h) and np.any(np.abs(h) > 1e-12) else 1.0
                    kiem[f"{bc}:{cs}"] = {
                        "hieu_tb": float(h.mean()) if len(h) else None,
                        "tang": int((h > 1e-12).sum()),
                        "giam": int((h < -1e-12).sum()),
                        "p": p,
                    }
            muc["so_voi_khong_lam_muot"] = kiem
            tong[ten][khoa] = muc
    return tong


def viet_md(kq: dict, duong: Path) -> None:
    hop = kq["hop_s"]
    dong = [
        f"# {kq['ten']} — làm mượt theo thời gian (A07)",
        "",
        f"- Config gốc: `{kq['config']}`; cách chia `{kq['chia_fold']}`; seed {kq['seeds']}; "
        f"{kq['so_lan']} lượt (seed × fold) mỗi model.",
        f"- Cửa sổ {kq['win_s']} s, bước {hop} s. `k` cửa sổ ≈ thêm tối đa (k−1)×{hop} s trễ.",
        f"- **Buổi tập**: clip test gom thành khối cùng nhãn ≥ {kq['khoi_giay']} s, nghỉ xen giữa "
        "các khối tập; làm mượt chạy liên tục (gần app thật nhất). **Luồng**: clip ghép ngẫu "
        "nhiên, đổi bài ~9 s một lần (trường hợp xấu nhất cho độ trễ). **Trong clip**: làm "
        "mượt riêng từng clip, không có chuyển bài (như A06).",
        "- p: Wilcoxon ghép cặp so với không làm mượt (`trung_binh:1`).",
        "",
    ]

    def _pt(x):
        return f"{100 * x:.1f}%" if x is not None else "—"

    for ten, bang in kq["tong_hop"].items():
        dong += [
            f"## {ten.upper()} — buổi tập",
            "",
            "| Cách | F1 cửa sổ | p | khong_tap→tập | p | tập→khong_tap | đoạn sai/phút | p | "
            "trễ chuyển TB (s) | chuyển không bắt kịp |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for khoa, muc in bang.items():
            l = muc["buoi_tap"]
            k = muc["so_voi_khong_lam_muot"]

            def _p(cs, k=k):
                return f"{k[cs]['p']:.3g}" if cs in k else "—"

            dong.append(
                f"| `{khoa}` | {l['f1_cua_so']:.3f} | {_p('buoi_tap:f1_cua_so')} | "
                f"{_pt(l['nghi_thanh_tap'])} | {_p('buoi_tap:nghi_thanh_tap')} | "
                f"{_pt(l['tap_thanh_nghi'])} | {l['doan_sai_moi_phut']:.2f} | "
                f"{_p('buoi_tap:doan_sai_moi_phut')} | {l['do_tre_tb_giay']:.2f} | "
                f"{_pt(l['ty_le_chuyen_khong_bat_kip'])} |"
            )
        dong += [
            "",
            f"## {ten.upper()} — luồng ngẫu nhiên và trong clip",
            "",
            "| Cách | F1 luồng | đoạn sai/phút luồng | trễ chuyển luồng (s) | F1 trong clip | "
            "khong_tap→tập trong clip | đoạn sai/phút trong clip |",
            "|---|---|---|---|---|---|---|",
        ]
        for khoa, muc in bang.items():
            l, t = muc["luong"], muc["trong_clip"]
            dong.append(
                f"| `{khoa}` | {l['f1_cua_so']:.3f} | {l['doan_sai_moi_phut']:.2f} | "
                f"{l['do_tre_tb_giay']:.2f} | {t['f1_cua_so']:.3f} | {_pt(t['nghi_thanh_tap'])} | "
                f"{t['doan_sai_moi_phut']:.2f} |"
            )
        dong.append("")
    Path(duong).write_text("\n".join(dong) + "\n", encoding="utf-8")


def _doc_seeds(chuoi: str | None, mac_dinh) -> list[int]:
    if not chuoi:
        return list(mac_dinh)
    if "-" in chuoi and "," not in chuoi:
        a, b = chuoi.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in chuoi.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    bo = argparse.ArgumentParser(description="Đánh giá làm mượt theo thời gian (A07).")
    bo.add_argument("--config", default="configs/seq/s1c_tang3_n1_lam_sach.yaml")
    bo.add_argument("--models", default="rf,knn")
    bo.add_argument("--seeds", default="0-9", help="vd 0-9 hoặc 0,1,2; rỗng = seeds của config")
    bo.add_argument("--out", default="reports/results/A07_lam_muot")
    bo.add_argument("--khoi-giay", type=float, default=30.0,
                    help="độ dài tối thiểu một khối cùng nhãn trong buổi tập giả lập")
    args = bo.parse_args(argv)

    duong_cfg = Path(args.config)
    if not duong_cfg.is_absolute():
        duong_cfg = (REPO_GOC / duong_cfg).resolve()
    cfg = yaml.safe_load(duong_cfg.read_text(encoding="utf-8"))
    cac_model = [t.strip() for t in args.models.split(",") if t.strip()]
    seeds = _doc_seeds(args.seeds, cfg.get("seeds", [0, 1, 2]))
    win_s = float(cfg.get("win_s", 2.0))
    hop_s = float(cfg.get("hop_s", 0.5))
    n_splits = int(cfg.get("n_splits", 5))
    cach_chia = str(cfg.get("chia_fold", "sklearn"))
    ham_chia = CAC_CACH_CHIA_FOLD[cach_chia]
    can_bang = str(cfg.get("trong_so_lop", "khong")).lower() == "can_bang"

    import run_experiment as re_script  # git_commit + phiên bản thư viện dùng chung

    ma_git = re_script.git_commit()  # lấy TRƯỚC khi chạy (KINH_NGHIEM mục F)
    t0 = time.perf_counter()
    print(f"config: {duong_cfg}", flush=True)
    du, records_du = ex.nap_windows(
        cfg.get("manifests") or cfg["manifest"],
        cfg.get("cache_out_name", "kps_mediapipe"),
        cfg.get("kind", "coords+angles"),
        win_s,
        hop_s,
        fps_muc_tieu=float(cfg.get("fps_muc_tieu", 25.0)),
        in_tien_do=True,
        ty_le_nguoi_toi_thieu=float(cfg.get("ty_le_nguoi_toi_thieu", 0.0)),
        cache_doi_chung=cfg.get("cache_doi_chung"),
    )
    mask_bo = ex.mask_cua_so_dung_yen(du, cfg.get("bo_cua_so_dung_yen") or None)
    so_lop = len(du.cac_lop)

    cac_lan: list[dict] = []
    cac_fold: list[dict] = []
    for seed in seeds:
        for fi, (idx_tr, idx_te) in enumerate(ham_chia(records_du, n_splits=n_splits, seed=seed)):
            cac_fold.append({
                "seed": int(seed), "fold": fi, "so_clip_test": int(len(idx_te)),
                "nhom_test": sorted({records_du[i].group for i in idx_te}),
            })
            mask_tr = ex._mask_cua_clip(du.clip_of_window, idx_tr) & ~mask_bo
            mask_te = ex._mask_cua_clip(du.clip_of_window, idx_te)
            y_te = du.y[mask_te]
            clip_te = du.clip_of_window[mask_te]
            for ten in cac_model:
                model = _tao_model(ten, can_bang)
                model.fit(du.X[mask_tr], du.y[mask_tr])
                proba = ex._proba_toan_cuc(model.predict_proba(du.X[mask_te]), model.classes_, so_lop)
                rng = np.random.default_rng(seed * 1000 + fi)  # cùng thứ tự luồng cho mọi model
                kq = danh_gia_mot_fold(proba, y_te, clip_te, du.cac_lop, hop_s, rng, LUOI_MAC_DINH,
                                        khoi_cua_so=max(1, round(args.khoi_giay / hop_s)))
                cac_lan.append({"model": ten, "seed": int(seed), "fold": fi, "ket_qua": kq})
                goc = kq[f"{MOC[0]}:{MOC[1]}"]["buoi_tap"]["f1_cua_so"]
                tot = kq["trung_binh:5"]["buoi_tap"]["f1_cua_so"]
                print(f"  seed {seed} fold {fi + 1}/{n_splits} {ten}: F1 buổi tập {goc:.3f} → "
                      f"{tot:.3f} (trung_binh:5)", flush=True)

    ket_qua = {
        "ten": Path(args.out).name,
        "config": str(duong_cfg.relative_to(REPO_GOC)) if duong_cfg.is_relative_to(REPO_GOC) else str(duong_cfg),
        "chia_fold": cach_chia,
        "sha256_cach_chia": ex.sha256_cach_chia(cac_fold),
        "sha256_clip_id": ex.sha256_danh_sach_clip(records_du),
        "seeds": seeds,
        "models": cac_model,
        "win_s": win_s,
        "hop_s": hop_s,
        "khoi_giay": args.khoi_giay,
        "cac_lop": list(du.cac_lop),
        "so_lan": len(seeds) * n_splits,
        "luoi": [f"{c}:{t}" for c, t in LUOI_MAC_DINH],
        "tong_hop": _tong_hop(cac_lan, LUOI_MAC_DINH, cac_model),
        "cac_lan": cac_lan,
    }
    ket_qua["metadata"] = {
        "git_commit": ma_git,
        "thu_vien": re_script.phien_ban_thu_vien(),
        "lenh": " ".join(["danh_gia_lam_muot.py"] + (argv if argv is not None else sys.argv[1:])),
        "thoi_gian_giay": round(time.perf_counter() - t0, 1),
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO_GOC / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(ket_qua, ensure_ascii=False, indent=2), encoding="utf-8")
    viet_md(ket_qua, out.with_suffix(".md"))
    print(f"xong trong {ket_qua['metadata']['thoi_gian_giay']}s → {out}.json + .md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
