"""FitCoach v2 — model pose tự xây và nhận dạng 4 bài tập (Squat, Push-up, Lunge, Jumping Jack)."""

__version__ = "0.1.0"

# Mọi nhãn bài tập được phép trong manifest/registry. Thứ tự giữ nguyên (chỉ thêm vào cuối).
# 2026-11-29: người dùng quyết định THAY plank bằng lunge trong bộ 4 bài chốt (plank không đủ
# dữ liệu để train lớp DL — reports/tasks/S6.md). "plank" vẫn là nhãn hợp lệ vì dữ liệu plank
# (Sana, QEVD, clip tự quay) và luật đo giữ plank vẫn còn trong repo.
LOP_CHINH = ("squat", "pushup", "plank", "jumpingjack", "lunge")

# 4 bài tập chốt của hệ thống (nhận dạng ở tầng 3 + đếm rep).
LOP_BAI_TAP = ("squat", "pushup", "lunge", "jumpingjack")

# Lớp phụ cho nhận dạng hành vi (tầng 3, task A06): "không tập" = người có trong khung
# nhưng không làm bài nào (đứng chờ, đi vào vị trí). Nguồn: đoạn nghỉ đầu/cuối buổi
# QEVD (quyết định của người dùng 2026-11-26 — chỉ đoạn nghỉ, không lấy bài tập khác).
LOP_KHONG_TAP = "khong_tap"

# Mọi nhãn hợp lệ trong manifest (lớp chính + lớp phụ).
LOP_NHAN_DANG = LOP_CHINH + (LOP_KHONG_TAP,)
