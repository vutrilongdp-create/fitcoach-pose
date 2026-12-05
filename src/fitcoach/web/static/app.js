"use strict";

const BON_BAI = ["squat", "pushup", "lunge", "jumpingjack"];
const NAM_LOP = ["squat", "pushup", "lunge", "jumpingjack", "khong_tap"];
const TEN_BAI_VI = {
  squat: "Squat",
  pushup: "Chống đẩy",
  lunge: "Lunge",
  jumpingjack: "Bật nhảy dang tay chân",
  khong_tap: "Không tập",
  chua_ro: "Đang nhận dạng…",
};
const TEN_KHAU_VI = [
  ["tang12", "Tầng 1+2"],
  ["tang3", "Tầng 3"],
  ["dem", "Đếm"],
];

const $ = (id) => document.getElementById(id);

// APP_T05: mô hình đoán khác bài đã khoá liên tục ≥ 3 s → gợi ý chuyển (như toast "Chuyển" của app cũ).
const THOI_GIAN_LECH_S = 3.0;

const trangThai = {
  nguon: "video",
  dangChay: false,
  baiTap: "chua_ro",
  soRep: {},
  cacRep: [],
  repKeys: new Set(),
  tongKet: null,
  filePhien: null,
  nguonKetNoiSSE: null,
  henAnToast: null,
  henNhayRep: null,
  baiKhoa: null,
  baiLech: null,
  tBatDauLech: null,
  boQuaGoiY: null,
  canhBaoDaDoc: new Set(),
};

function dinhDangSo(x, chuSo = 1) {
  if (x === null || x === undefined || !Number.isFinite(Number(x))) {
    return "–";
  }
  return Number(x).toFixed(chuSo).replace(".", ",");
}

function phanLoaiDiem(diem) {
  if (diem === null || diem === undefined || !Number.isFinite(Number(diem))) {
    return "chua-cham";
  }
  if (diem >= 80) return "tot";
  if (diem >= 50) return "tam";
  return "kem";
}

function hienLoi(thongBao) {
  $("noiDungLoi").textContent = thongBao;
  $("hopLoi").classList.remove("an");
}

function anLoi() {
  $("hopLoi").classList.add("an");
  $("noiDungLoi").textContent = "";
}

function capNhatTrangThaiNut(dangChay) {
  trangThai.dangChay = Boolean(dangChay);
  $("btnBatDau").disabled = trangThai.dangChay;
  $("btnDung").disabled = !trangThai.dangChay;
  const cham = $("chamTrangThai");
  cham.classList.toggle("dang-chay", trangThai.dangChay);
  cham.classList.remove("loi");
  $("nhanTrangThai").textContent = trangThai.dangChay ? "Đang chạy" : "Chưa bắt đầu";
}

function khoiTaoThanhXacSuat() {
  const khung = $("dsXacSuat");
  khung.innerHTML = "";
  for (const lop of NAM_LOP) {
    const dong = document.createElement("div");
    dong.className = "dong-xs";
    dong.dataset.lop = lop;

    const ten = document.createElement("span");
    ten.className = "ten-xs";
    ten.textContent = TEN_BAI_VI[lop] || lop;

    const ray = document.createElement("div");
    ray.className = "ray-xs";
    const thanh = document.createElement("div");
    thanh.className = "thanh-xs";
    ray.appendChild(thanh);

    const so = document.createElement("span");
    so.className = "so-xs";
    so.textContent = "–";

    dong.append(ten, ray, so);
    khung.appendChild(dong);
  }
}

function veTheBaiTap(duLieu) {
  const bai = duLieu.bai_tap || "chua_ro";
  trangThai.baiTap = bai;
  const tenBai = duLieu.ten_bai_vi || TEN_BAI_VI[bai] || bai;
  $("tenBaiTap").textContent = duLieu.bai_khoa ? `${tenBai} (khoá)` : tenBai;
  $("trangThaiNguoi").textContent = duLieu.co_nguoi
    ? "Đã nhận diện người tập"
    : "Chưa thấy người trong khung";

  const xacSuat = duLieu.xac_suat || {};
  const coDuLieu = Object.keys(xacSuat).length > 0;
  for (const dong of $("dsXacSuat").querySelectorAll(".dong-xs")) {
    const lop = dong.dataset.lop;
    dong.classList.toggle("dang-hoat-dong", lop === bai);
    const giaTri = coDuLieu ? Number(xacSuat[lop] || 0) : 0;
    const phanTram = Math.max(0, Math.min(100, Math.round(giaTri * 100)));
    dong.querySelector(".thanh-xs").style.width = `${phanTram}%`;
    dong.querySelector(".so-xs").textContent = coDuLieu ? `${phanTram}%` : "–";
  }
}

function veTheRep(soRepObj, baiTap) {
  trangThai.soRep = { ...(soRepObj || {}) };
  const baiHienTai = BON_BAI.includes(baiTap) ? baiTap : null;
  if (baiHienTai) {
    $("soRepChinh").textContent = String(trangThai.soRep[baiHienTai] ?? 0);
    $("chuThichRep").textContent = TEN_BAI_VI[baiHienTai] || baiHienTai;
  } else {
    $("soRepChinh").textContent = "–";
    $("chuThichRep").textContent = TEN_BAI_VI[baiTap] || "Đang chờ động tác";
  }

  const luoi = $("luoiRepPhu");
  luoi.innerHTML = "";
  const cacBaiPhu = baiHienTai ? BON_BAI.filter((b) => b !== baiHienTai) : BON_BAI;
  for (const bai of cacBaiPhu) {
    const o = document.createElement("div");
    o.className = "o-rep-phu";
    const ten = document.createElement("span");
    ten.className = "ten-phu";
    ten.textContent = TEN_BAI_VI[bai] || bai;
    const so = document.createElement("span");
    so.className = "so-phu";
    so.textContent = String(trangThai.soRep[bai] ?? 0);
    o.append(ten, so);
    luoi.appendChild(o);
  }
}

function nhaySoRep() {
  const el = $("soRepChinh");
  el.classList.remove("nhap-nhay");
  void el.offsetWidth;
  el.classList.add("nhap-nhay");
  clearTimeout(trangThai.henNhayRep);
  trangThai.henNhayRep = setTimeout(() => el.classList.remove("nhap-nhay"), 600);
}

// Dưới mức này thì thẻ form ghi kèm "chỉ đo được X% dữ liệu" (APP_T08, [SUY LUẬN]).
const NGUONG_BAO_PHU = 0.8;

function taoTooltipRep(rep) {
  const phan = [`Rep ${rep.so_thu_tu}`];
  if (rep.diem !== null && rep.diem !== undefined) {
    phan.push(`${rep.diem} điểm`);
  } else {
    phan.push("Chưa chấm");
  }
  const nx = Array.isArray(rep.nhan_xet) ? rep.nhan_xet : [];
  if (nx.length > 0) {
    phan.push(nx.join(", "));
  } else if (rep.diem !== null && rep.diem !== undefined) {
    phan.push("Chuẩn form: Tốt");
  }
  return phan.join(" · ");
}

function veTheForm(rep) {
  const oDiem = $("diemForm");
  const ds = $("nhanXetForm");
  ds.innerHTML = "";

  if (!rep) {
    oDiem.textContent = "–";
    oDiem.className = "diem-form chua-cham";
    $("nguonDiemForm").textContent = "Chưa có rep nào";
    return;
  }

  const loai = phanLoaiDiem(rep.diem);
  oDiem.className = `diem-form ${loai}`;
  oDiem.textContent = rep.diem === null || rep.diem === undefined ? "–" : String(rep.diem);

  const tenBai = TEN_BAI_VI[rep.bai_tap] || rep.bai_tap;
  let nguon = `${tenBai} · Rep ${rep.so_thu_tu}`;
  // APP_T08: điểm dựa trên ít dữ liệu (khớp khuất, góc quay không đo được) → ghi kèm.
  if (typeof rep.bao_phu === "number" && rep.bao_phu < NGUONG_BAO_PHU) {
    nguon += ` · chỉ đo được ${Math.round(rep.bao_phu * 100)}% dữ liệu`;
  }
  $("nguonDiemForm").textContent = nguon;

  const nx = Array.isArray(rep.nhan_xet) ? rep.nhan_xet : [];
  if (nx.length > 0) {
    for (const dong of nx) {
      const li = document.createElement("li");
      li.textContent = dong;
      ds.appendChild(li);
    }
  } else if (rep.diem !== null && rep.diem !== undefined) {
    const li = document.createElement("li");
    li.className = "tot";
    li.textContent = "Chuẩn form: Tốt ✓";
    ds.appendChild(li);
  } else {
    const li = document.createElement("li");
    li.textContent = "Chưa chấm điểm form cho rep này";
    ds.appendChild(li);
  }
}

function veDongThoiGian() {
  const khung = $("dongThoiGian");
  khung.innerHTML = "";
  $("chiTietCham").classList.add("an");

  if (trangThai.cacRep.length === 0) {
    const rong = document.createElement("span");
    rong.className = "chu-mo";
    rong.textContent = "Chưa có rep nào trong phiên.";
    khung.appendChild(rong);
    return;
  }

  const theoBai = new Map();
  for (const r of trangThai.cacRep) {
    if (!theoBai.has(r.bai_tap)) theoBai.set(r.bai_tap, []);
    theoBai.get(r.bai_tap).push(r);
  }

  const thuTuBai = [
    ...BON_BAI.filter((b) => theoBai.has(b)),
    ...[...theoBai.keys()].filter((b) => !BON_BAI.includes(b)),
  ];

  for (const bai of thuTuBai) {
    const nhom = document.createElement("div");
    nhom.className = "nhom-rep-bai";

    const nhan = document.createElement("div");
    nhan.className = "nhan-nhom-rep";
    nhan.textContent = TEN_BAI_VI[bai] || bai;

    const hang = document.createElement("div");
    hang.className = "hang-cham-rep";

    for (const r of theoBai.get(bai)) {
      const cham = document.createElement("button");
      cham.type = "button";
      cham.className = `cham-rep ${phanLoaiDiem(r.diem)}`;
      cham.textContent = String(r.so_thu_tu);
      const chuThich = taoTooltipRep(r);
      cham.title = chuThich;
      cham.setAttribute("aria-label", `${TEN_BAI_VI[bai] || bai}: ${chuThich}`);
      cham.onclick = () => {
        $("chiTietCham").textContent = `${TEN_BAI_VI[bai] || bai} · ${chuThich}`;
        $("chiTietCham").classList.remove("an");
      };
      hang.appendChild(cham);
    }

    nhom.append(nhan, hang);
    khung.appendChild(nhom);
  }
}

function veThongSoHieuNang(duLieu) {
  $("giaTriFps").textContent =
    duLieu.fps_xu_ly === null || duLieu.fps_xu_ly === undefined
      ? "–"
      : `${dinhDangSo(duLieu.fps_xu_ly, 1)} fps`;

  const ms = duLieu.ms || {};
  const cacMuc = [];
  for (const [khoa, ten] of TEN_KHAU_VI) {
    if (khoa in ms) {
      cacMuc.push(`${ten}: ${dinhDangSo(ms[khoa], 1)} ms`);
    }
  }
  $("chiTietMs").textContent = cacMuc.length > 0 ? cacMuc.join(" · ") : "Tầng 1+2: – ms · Tầng 3: – ms · Đếm: – ms";
}

// Giọng tiếng Việt: phải CHỌN RÕ giọng vi-VN. Chỉ đặt lang = "vi-VN" thì Chrome trên máy
// không có giọng Việt sẽ lấy giọng Anh mặc định đọc chữ Việt (nghe như tiếng Anh).
// Edge có sẵn giọng "Microsoft HoaiMy/NamMinh Online (Natural)" (cần mạng); Windows có thể
// cài thêm giọng "An" qua Cài đặt → Thời gian & ngôn ngữ → Giọng nói.
let giongViet = null;
let daBaoThieuGiong = false;

function chonGiongViet() {
  if (!("speechSynthesis" in window)) return;
  const cacGiong = window.speechSynthesis.getVoices().filter((g) => /^vi([-_]|$)/i.test(g.lang));
  // Người dùng chọn giọng NAM: Edge "NamMinh" (tự nhiên) → Windows "An" (giọng nam cài trong máy)
  // → giọng Việt bất kỳ nếu máy chỉ có giọng nữ.
  const laGiongNam = (g) => /namminh|\ban\b|male|\bnam\b/i.test(g.name) && !/female|hoaimy/i.test(g.name);
  giongViet =
    cacGiong.find((g) => laGiongNam(g) && /natural|online/i.test(g.name))
    || cacGiong.find(laGiongNam)
    || cacGiong[0]
    || null;
}

if ("speechSynthesis" in window) {
  chonGiongViet();
  window.speechSynthesis.addEventListener("voiceschanged", chonGiongViet);
}

function baoThieuGiongViet() {
  if (daBaoThieuGiong) return;
  daBaoThieuGiong = true;
  hienLoi(
    "Máy chưa có giọng đọc tiếng Việt nên giọng nói sẽ nghe như tiếng Anh. "
    + "Mở trang này bằng Microsoft Edge (có giọng nam NamMinh), hoặc cài giọng tiếng Việt: "
    + "Cài đặt Windows → Thời gian & ngôn ngữ → Giọng nói → Thêm giọng → Tiếng Việt.",
  );
}

function noi(cau) {
  if (!$("batGiongNoi").checked || !("speechSynthesis" in window)) return;
  if (!giongViet) chonGiongViet();
  if (!giongViet) {
    baoThieuGiongViet();
    return; // không đọc bằng giọng Anh — sai tiếng còn khó nghe hơn im lặng
  }
  try {
    const phatAm = new SpeechSynthesisUtterance(cau);
    phatAm.voice = giongViet;
    phatAm.lang = giongViet.lang || "vi-VN";
    phatAm.rate = 1.5; // người dùng chọn: nói nhanh để kịp nhịp tập
    window.speechSynthesis.cancel(); // bỏ câu cũ đang dở để không trễ dần
    window.speechSynthesis.speak(phatAm);
  } catch (_err) {
    // Không để lỗi TTS làm gián đoạn giao diện.
  }
}

function docGiongRep(rep) {
  // Phản hồi người dùng: KHÔNG đọc số lần (số đã hiện trên màn hình), chỉ đọc nhận xét:
  //   rep đạt → "Tốt"  /  rep lỗi → "Xuống chưa đủ sâu, hai chân rộng bằng vai".
  // Đọc tối đa 2 câu nhắc (đúng thứ tự ưu tiên trong cham_form.TIEU_CHI) để không dài quá nhịp tập.
  if (rep.diem === null || rep.diem === undefined) return; // không đủ khớp để chấm → im lặng
  const nx = Array.isArray(rep.nhan_xet) ? rep.nhan_xet : [];
  if (nx.length > 0) {
    const nhac = nx.slice(0, 2).map((c, i) => (i === 0 ? c : c.charAt(0).toLowerCase() + c.slice(1)));
    noi(nhac.join(", "));
  } else {
    noi("Tốt");
  }
}

function veNutKhoa(baiKhoa) {
  trangThai.baiKhoa = baiKhoa || null;
  for (const nut of $("nhomKhoaBai").querySelectorAll(".nut-khoa")) {
    nut.classList.toggle("dang-chon", (nut.dataset.bai || null) === trangThai.baiKhoa);
    nut.setAttribute("aria-pressed", String((nut.dataset.bai || null) === trangThai.baiKhoa));
  }
}

async function guiKhoaBai(bai) {
  try {
    const res = await fetch("/api/khoa_bai", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ bai: bai || null }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      hienLoi(data.detail || "Không khoá được bài.");
      return;
    }
    veNutKhoa(bai || null);
    anGoiYChuyen();
    trangThai.baiLech = null;
    trangThai.tBatDauLech = null;
    trangThai.boQuaGoiY = null;
    if (bai) noi(`Đã khoá bài ${TEN_BAI_VI[bai] || bai}`);
  } catch (err) {
    hienLoi(`Không gửi được lệnh khoá bài: ${err}`);
  }
}

function anGoiYChuyen() {
  $("goiYChuyen").classList.add("an");
}

function xuLyLechBai(duLieu) {
  // Khi đang khoá: theo dõi mô hình đoán bài khác liên tục bao lâu (theo đồng hồ video ``t``).
  const baiKhoa = duLieu.bai_khoa || null;
  const moHinh = duLieu.bai_mo_hinh || null;
  const elDoan = $("moHinhDoan");
  if (!baiKhoa) {
    elDoan.classList.add("an");
    trangThai.baiLech = null;
    trangThai.tBatDauLech = null;
    anGoiYChuyen();
    return;
  }
  const tenDoan = moHinh ? (duLieu.ten_bai_mo_hinh_vi || TEN_BAI_VI[moHinh] || moHinh) : "chưa rõ";
  elDoan.textContent = `Mô hình đoán: ${tenDoan}`;
  elDoan.classList.remove("an");
  const lech = BON_BAI.includes(moHinh) && moHinh !== baiKhoa;
  elDoan.classList.toggle("lech", lech);
  if (!lech) {
    if (moHinh !== null) {
      trangThai.baiLech = null;
      trangThai.tBatDauLech = null;
      anGoiYChuyen();
    }
    return;
  }
  const t = Number(duLieu.t || 0);
  if (trangThai.baiLech !== moHinh) {
    trangThai.baiLech = moHinh;
    trangThai.tBatDauLech = t;
    anGoiYChuyen();
  }
  if (trangThai.boQuaGoiY === moHinh) return;
  if (t - trangThai.tBatDauLech >= THOI_GIAN_LECH_S && $("goiYChuyen").classList.contains("an")) {
    const tenMoi = TEN_BAI_VI[moHinh] || moHinh;
    $("chuGoiYChuyen").textContent = `Mô hình thấy giống ${tenMoi} — đang khoá ${TEN_BAI_VI[baiKhoa] || baiKhoa}.`;
    $("btnChuyenBai").textContent = `Chuyển sang ${tenMoi}`;
    $("btnChuyenBai").dataset.bai = moHinh;
    $("goiYChuyen").classList.remove("an");
    noi(`Có vẻ bạn đang tập ${tenMoi}. Bấm chuyển nếu đúng.`);
  }
}

function veCanhBaoCamera(duLieu) {
  const ds = Array.isArray(duLieu.canh_bao_camera) ? duLieu.canh_bao_camera : [];
  const khung = $("canhBaoCamera");
  khung.innerHTML = "";
  for (const cb of ds) {
    const li = document.createElement("li");
    li.textContent = cb.loi;
    khung.appendChild(li);
  }
  khung.classList.toggle("an", ds.length === 0 || !trangThai.dangChay);
  // Đọc mỗi loại cảnh báo một lần cho tới khi nó tắt (tránh lặp liên tục).
  const maHienTai = new Set(ds.map((cb) => cb.ma));
  for (const ma of [...trangThai.canhBaoDaDoc]) {
    if (!maHienTai.has(ma)) trangThai.canhBaoDaDoc.delete(ma);
  }
  if (trangThai.dangChay) {
    for (const cb of ds) {
      if (!trangThai.canhBaoDaDoc.has(cb.ma)) {
        trangThai.canhBaoDaDoc.add(cb.ma);
        if (cb.ma !== "goc_nhin") noi(cb.loi.split(" — ")[1] || cb.loi);
        break;
      }
    }
  }
  $("gocNhin").textContent = duLieu.ten_goc_nhin_vi || "–";
}

function hienToastRep(rep) {
  const el = $("thongBaoRep");
  const tenBai = TEN_BAI_VI[rep.bai_tap] || rep.bai_tap;
  const loai = phanLoaiDiem(rep.diem);
  el.className = `ban-thong-bao-rep ${loai}`;
  el.textContent = `${tenBai} · ${taoTooltipRep(rep)}`;
  clearTimeout(trangThai.henAnToast);
  trangThai.henAnToast = setTimeout(() => el.classList.add("an"), 2500);
}

function xuLySuKienTrangThai(duLieu) {
  veTheBaiTap(duLieu);
  veTheRep(duLieu.so_rep, duLieu.bai_tap);
  veThongSoHieuNang(duLieu);
  if ("bai_khoa" in duLieu) veNutKhoa(duLieu.bai_khoa);
  xuLyLechBai(duLieu);
  veCanhBaoCamera(duLieu);
}

function ghiNhanRepMoi(rep, phatHieuUng) {
  const khoa = `${rep.bai_tap}:${rep.so_thu_tu}`;
  if (!trangThai.repKeys.has(khoa)) {
    trangThai.repKeys.add(khoa);
    trangThai.cacRep.push(rep);
  }
  // Cập nhật nhanh số rep hiện tại nếu sự kiện rep đến trước trang_thai kế tiếp.
  const hienTai = Number(trangThai.soRep[rep.bai_tap] || 0);
  if (rep.so_thu_tu > hienTai) {
    trangThai.soRep[rep.bai_tap] = rep.so_thu_tu;
    veTheRep(trangThai.soRep, trangThai.baiTap);
  }
  veTheForm(rep);
  veDongThoiGian();
  if (phatHieuUng) {
    nhaySoRep();
    hienToastRep(rep);
    docGiongRep(rep);
  }
}

function taoOChiSo(nhan, giaTri) {
  const the = document.createElement("div");
  the.className = "the-chi-so";
  const elNhan = document.createElement("div");
  elNhan.className = "nhan";
  elNhan.textContent = nhan;
  const elGiaTri = document.createElement("div");
  elGiaTri.className = "gia-tri";
  elGiaTri.textContent = giaTri;
  the.append(elNhan, elGiaTri);
  return the;
}

function hienHopTongKet(tk, moHop = true) {
  trangThai.tongKet = tk;
  $("btnMoTongKet").classList.remove("an");

  const tongQuan = $("chiSoTongQuan");
  tongQuan.innerHTML = "";
  const fpsChu = tk.fps_xu_ly === null || tk.fps_xu_ly === undefined ? "–" : dinhDangSo(tk.fps_xu_ly, 1);
  const matNguoi = `${Math.round(Number(tk.ti_le_mat_nguoi || 0) * 100)}%`;
  tongQuan.append(
    taoOChiSo("Thời lượng", `${dinhDangSo(tk.thoi_luong_s, 1)} s`),
    taoOChiSo("FPS xử lý", fpsChu),
    taoOChiSo("Mất người", matNguoi),
  );

  const thoiGianTheoNhan = tk.thoi_gian_theo_nhan || {};
  const tongRep = tk.tong_rep || {};
  const nhipTb = tk.nhip_tb_s_theo_rep || {};
  const diemTbTheoBai = tk.diem_tb_theo_bai || null;
  const repTotTheoBai = tk.so_rep_tot_theo_bai || null;
  const repChuaChamTheoBai = tk.so_rep_chua_cham_theo_bai || null;

  const coDiem = diemTbTheoBai !== null || repTotTheoBai !== null;
  const bang = $("bangTongKet");
  bang.innerHTML = "";

  const thead = document.createElement("thead");
  const trHead = document.createElement("tr");
  const cotTieuDe = ["Bài", "Rep", "Thời gian", "Nhịp (s/rep)"];
  if (diemTbTheoBai !== null) cotTieuDe.push("Điểm TB");
  if (repTotTheoBai !== null) cotTieuDe.push("Rep tốt");
  for (const tieuDe of cotTieuDe) {
    const th = document.createElement("th");
    th.textContent = tieuDe;
    trHead.appendChild(th);
  }
  thead.appendChild(trHead);
  bang.appendChild(thead);

  const tbody = document.createElement("tbody");
  const tatCaNhan = Array.from(
    new Set([
      ...Object.keys(thoiGianTheoNhan),
      ...Object.keys(tongRep),
      ...(diemTbTheoBai ? Object.keys(diemTbTheoBai) : []),
    ]),
  ).sort((a, b) => Number(thoiGianTheoNhan[b] || 0) - Number(thoiGianTheoNhan[a] || 0));

  if (tatCaNhan.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = cotTieuDe.length;
    td.className = "chu-mo";
    td.textContent = "Chưa có dữ liệu bài tập trong phiên này.";
    tr.appendChild(td);
    tbody.appendChild(tr);
  } else {
    for (const bai of tatCaNhan) {
      const tr = document.createElement("tr");
      const soRepBai = tongRep[bai] ?? 0;
      const tg = `${dinhDangSo(thoiGianTheoNhan[bai] ?? 0, 1)} s`;
      const nhip = bai in nhipTb ? dinhDangSo(nhipTb[bai], 2) : "–";

      const cacGiaTri = [TEN_BAI_VI[bai] || bai, String(soRepBai), tg, nhip];
      if (diemTbTheoBai !== null) {
        cacGiaTri.push(bai in diemTbTheoBai ? dinhDangSo(diemTbTheoBai[bai], 1) : "–");
      }
      if (repTotTheoBai !== null) {
        if (bai in repTotTheoBai) {
          const chuaCham = repChuaChamTheoBai && repChuaChamTheoBai[bai] ? ` (chưa chấm ${repChuaChamTheoBai[bai]})` : "";
          cacGiaTri.push(`${repTotTheoBai[bai]}${chuaCham}`);
        } else {
          cacGiaTri.push("–");
        }
      }
      for (const gt of cacGiaTri) {
        const td = document.createElement("td");
        td.textContent = gt;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }
  bang.appendChild(tbody);

  // Lỗi hay gặp (nếu lõi / nhật ký có trường loi_hay_gap_theo_bai)
  const loiHayGap = tk.loi_hay_gap_theo_bai || null;
  const vungLoi = $("vungLoiHayGap");
  const dsLoi = $("dsLoiHayGap");
  dsLoi.innerHTML = "";
  let coLoiHayGap = false;
  if (loiHayGap && typeof loiHayGap === "object") {
    for (const [bai, danhSach] of Object.entries(loiHayGap)) {
      if (!Array.isArray(danhSach) || danhSach.length === 0) continue;
      coLoiHayGap = true;
      const muc = document.createElement("div");
      muc.className = "muc-loi-bai";
      const tomTat = danhSach.map(([nhanXet, soLan]) => `${nhanXet} (${soLan} lần)`).join(" · ");
      muc.textContent = `${TEN_BAI_VI[bai] || bai}: ${tomTat}`;
      dsLoi.appendChild(muc);
    }
  }
  vungLoi.classList.toggle("an", !coLoiHayGap);

  $("duongLuuPhien").textContent = trangThai.filePhien ? `Đã lưu: ${trangThai.filePhien}` : "";
  if (moHop) {
    $("hopTongKet").classList.remove("an");
  }
}

function dongHopTongKet() {
  $("hopTongKet").classList.add("an");
}

function xoaDuLieuPhienHienTai() {
  trangThai.soRep = {};
  trangThai.cacRep = [];
  trangThai.repKeys.clear();
  trangThai.tongKet = null;
  trangThai.baiLech = null;
  trangThai.tBatDauLech = null;
  trangThai.boQuaGoiY = null;
  trangThai.canhBaoDaDoc.clear();
  anGoiYChuyen();
  $("canhBaoCamera").classList.add("an");
  $("btnMoTongKet").classList.add("an");
  dongHopTongKet();
  veTheBaiTap({
    bai_tap: "chua_ro",
    ten_bai_vi: TEN_BAI_VI.chua_ro,
    xac_suat: {},
    co_nguoi: false,
  });
  veTheRep({}, "chua_ro");
  veTheForm(null);
  veDongThoiGian();
  veThongSoHieuNang({ fps_xu_ly: null, ms: {} });
}

async function taiDanhSachVideo(giuLuaChon = true) {
  const select = $("danhSachVideo");
  const cu = giuLuaChon ? select.value : "";
  try {
    const res = await fetch("/api/video");
    const duLieu = await res.json();
    const ds = Array.isArray(duLieu.video) ? duLieu.video : [];
    select.innerHTML = "";
    if (ds.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Chưa có video trong thư mục";
      select.appendChild(opt);
      return;
    }
    for (const item of ds) {
      const opt = document.createElement("option");
      opt.value = item.ten;
      opt.textContent = `${item.ten} (${dinhDangSo(item.kich_thuoc_mb, 2)} MB)`;
      select.appendChild(opt);
    }
    if (cu && Array.from(select.options).some((o) => o.value === cu)) {
      select.value = cu;
    }
  } catch (err) {
    hienLoi(`Không tải được danh sách video: ${err}`);
  }
}

async function dongBoTrangThaiTuMayChu() {
  try {
    const res = await fetch("/api/trang_thai");
    if (!res.ok) return;
    const data = await res.json();
    capNhatTrangThaiNut(data.dang_chay);
    trangThai.filePhien = data.file_phien || null;

    if ("bai_khoa" in data) veNutKhoa(data.bai_khoa);
    if (data.nguon === "url") {
      chonNguon("url");
      if (data.ten_nguon) $("urlDienThoai").value = String(data.ten_nguon);
    }
    if (data.nguon === "video" || data.nguon === "webcam") {
      chonNguon(data.nguon);
      if (data.nguon === "video" && data.ten_nguon) {
        const sel = $("danhSachVideo");
        if (Array.from(sel.options).some((o) => o.value === data.ten_nguon)) {
          sel.value = data.ten_nguon;
        }
      } else if (data.nguon === "webcam" && data.ten_nguon !== null && data.ten_nguon !== undefined) {
        $("chiSoWebcam").value = String(data.ten_nguon);
      }
    }

    if (data.trang_thai) {
      xuLySuKienTrangThai(data.trang_thai);
    }
    if (Array.isArray(data.cac_rep)) {
      trangThai.cacRep = [];
      trangThai.repKeys.clear();
      for (const r of data.cac_rep) {
        ghiNhanRepMoi(r, false);
      }
    }
    if (data.tong_ket) {
      hienHopTongKet(data.tong_ket, false);
    }
    if (data.loi) {
      $("chamTrangThai").classList.add("loi");
      hienLoi(data.loi);
    }
  } catch (_err) {
    // Tải lại khi máy chủ chưa sẵn sàng sẽ tự đồng bộ qua SSE.
  }
}

function chonNguon(nguon) {
  trangThai.nguon = nguon;
  $("chonVideoBtn").classList.toggle("dang-chon", nguon === "video");
  $("chonWebcamBtn").classList.toggle("dang-chon", nguon === "webcam");
  $("chonDienThoaiBtn").classList.toggle("dang-chon", nguon === "url");
  $("vungChonVideo").classList.toggle("an", nguon !== "video");
  $("vungChonWebcam").classList.toggle("an", nguon !== "webcam");
  $("vungChonDienThoai").classList.toggle("an", nguon !== "url");
}

function ketNoiSSE() {
  if (trangThai.nguonKetNoiSSE) {
    trangThai.nguonKetNoiSSE.close();
  }
  const es = new EventSource("/su_kien");
  trangThai.nguonKetNoiSSE = es;

  es.addEventListener("trang_thai", (ev) => {
    const duLieu = JSON.parse(ev.data);
    xuLySuKienTrangThai(duLieu);
  });

  es.addEventListener("rep", (ev) => {
    const duLieu = JSON.parse(ev.data);
    ghiNhanRepMoi(duLieu, true);
  });

  es.addEventListener("tong_ket", async (ev) => {
    const tk = JSON.parse(ev.data);
    capNhatTrangThaiNut(false);
    $("luongVideo").src = `/luong.mjpg?t=${Date.now()}`;
    try {
      const res = await fetch("/api/trang_thai");
      if (res.ok) {
        const st = await res.json();
        trangThai.filePhien = st.file_phien || null;
      }
    } catch (_err) {}
    hienHopTongKet(tk, true);
  });

  es.addEventListener("loi", (ev) => {
    const duLieu = JSON.parse(ev.data);
    capNhatTrangThaiNut(false);
    $("luongVideo").src = `/luong.mjpg?t=${Date.now()}`;
    $("chamTrangThai").classList.add("loi");
    hienLoi(duLieu.thong_bao || "Có lỗi xảy ra trong phiên chạy.");
  });

  es.onopen = () => {
    // Khi SSE tự nối lại sau rớt mạng, đồng bộ lại trạng thái từ máy chủ.
    dongBoTrangThaiTuMayChu();
  };
}

async function batDauPhien() {
  anLoi();
  let body;
  if (trangThai.nguon === "video") {
    const ten = $("danhSachVideo").value;
    if (!ten) {
      hienLoi("Chưa có video được chọn.");
      return;
    }
    body = { nguon: "video", ten };
  } else if (trangThai.nguon === "url") {
    const url = chuanHoaUrl($("urlDienThoai").value);
    if (!url) {
      hienLoi("Nhập địa chỉ luồng camera điện thoại (app IP Webcam), vd 192.168.1.5:8080/video.");
      return;
    }
    body = { nguon: "url", ten: url };
  } else {
    const chiSo = Number.parseInt($("chiSoWebcam").value || "0", 10);
    if (!Number.isFinite(chiSo) || chiSo < 0) {
      hienLoi("Chỉ số webcam phải là số nguyên từ 0 trở lên.");
      return;
    }
    body = { nguon: "webcam", chi_so: chiSo };
  }

  xoaDuLieuPhienHienTai();
  try {
    const res = await fetch("/api/bat_dau", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      hienLoi(data.detail || "Không bắt đầu được phiên tập.");
      return;
    }
    capNhatTrangThaiNut(true);
    $("luongVideo").src = `/luong.mjpg?t=${Date.now()}`;
  } catch (err) {
    hienLoi(`Không gửi được lệnh bắt đầu: ${err}`);
  }
}

function chuanHoaUrl(chu) {
  // Người dùng hay gõ thiếu giao thức ("192.168.1.5:8080/video") → mặc định http.
  // Hay gõ thiếu cả "/video" ("192.168.1.5:8080" chỉ là trang cài đặt HTML của IP Webcam,
  // không phải luồng hình) → địa chỉ chỉ có máy:cổng thì tự thêm "/video".
  let url = String(chu || "").trim();
  if (!url) return "";
  if (!url.includes("://")) url = `${"http"}://${url}`;
  const sauGiaoThuc = url.slice(url.indexOf("://") + 3);
  const chiCoMay = !sauGiaoThuc.replace(/\/+$/, "").includes("/");
  if (chiCoMay && /^https?:/i.test(url)) url = url.replace(/\/+$/, "") + "/video";
  return url;
}

async function kiemTraNguonDienThoai() {
  const url = chuanHoaUrl($("urlDienThoai").value);
  if (!url) {
    hienLoi("Nhập URL luồng camera điện thoại trước đã.");
    return;
  }
  const nut = $("btnKiemTraNguon");
  nut.disabled = true;
  nut.textContent = "Đang thử…";
  try {
    const res = await fetch(`/api/kiem_tra_nguon?url=${encodeURIComponent(url)}`);
    const data = await res.json().catch(() => ({}));
    if (data.ok) {
      anLoi();
      hienToastChu(`Luồng điện thoại OK — ${data.rong}×${data.cao}. Nhấn Bắt đầu!`, "tot");
    } else {
      hienLoi(data.loi || "Không mở được luồng điện thoại.");
    }
  } catch (err) {
    hienLoi(`Không gọi được máy chủ để kiểm tra: ${err}`);
  } finally {
    nut.disabled = false;
    nut.textContent = "Kiểm tra";
  }
}

function hienToastChu(chu, loai) {
  const el = $("thongBaoRep");
  el.className = `ban-thong-bao-rep ${loai}`;
  el.textContent = chu;
  clearTimeout(trangThai.henAnToast);
  trangThai.henAnToast = setTimeout(() => el.classList.add("an"), 3500);
}

async function dungPhien() {
  try {
    await fetch("/api/dung", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    capNhatTrangThaiNut(false);
  } catch (err) {
    hienLoi(`Không gửi được lệnh dừng: ${err}`);
  }
}

async function datLaiPhien() {
  anLoi();
  try {
    const res = await fetch("/api/dat_lai", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (!res.ok) {
      hienLoi("Không đặt lại được phiên.");
      return;
    }
    xoaDuLieuPhienHienTai();
  } catch (err) {
    hienLoi(`Lỗi khi đặt lại phiên: ${err}`);
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  khoiTaoThanhXacSuat();
  veTheRep({}, "chua_ro");

  $("chonVideoBtn").onclick = () => chonNguon("video");
  $("chonWebcamBtn").onclick = () => chonNguon("webcam");
  $("chonDienThoaiBtn").onclick = () => chonNguon("url");
  $("btnKiemTraNguon").onclick = kiemTraNguonDienThoai;
  for (const nut of $("nhomKhoaBai").querySelectorAll(".nut-khoa")) {
    nut.onclick = () => guiKhoaBai(nut.dataset.bai || null);
  }
  $("btnChuyenBai").onclick = () => {
    const bai = $("btnChuyenBai").dataset.bai;
    if (bai) guiKhoaBai(bai);
  };
  $("btnBoQuaGoiY").onclick = () => {
    trangThai.boQuaGoiY = trangThai.baiLech;
    anGoiYChuyen();
  };
  $("btnTaiLaiVideo").onclick = () => taiDanhSachVideo(true);
  $("btnBatDau").onclick = batDauPhien;
  $("btnDung").onclick = dungPhien;
  $("btnDatLai").onclick = datLaiPhien;
  $("btnAnLoi").onclick = anLoi;
  $("btnMoTongKet").onclick = () => {
    if (trangThai.tongKet) $("hopTongKet").classList.remove("an");
  };
  $("btnDongTongKet").onclick = dongHopTongKet;
  $("btnDongTongKetX").onclick = dongHopTongKet;
  $("hopTongKet").onclick = (ev) => {
    if (ev.target === $("hopTongKet")) dongHopTongKet();
  };

  await taiDanhSachVideo(false);
  await dongBoTrangThaiTuMayChu();
  ketNoiSSE();
});
