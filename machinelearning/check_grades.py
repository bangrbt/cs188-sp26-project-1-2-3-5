import subprocess
import sys

print("Đang chạy Autograder kiểm tra toàn bộ bài tập (Q1 -> Q6)... Vui lòng đợi trong giây lát.\n")
res = subprocess.run([sys.executable, "autograder.py", "--no-graphics"], capture_output=True, text=True)

output = res.stdout
lines = output.splitlines()

# Lọc và in ra kết quả từng câu và bảng điểm tổng kết
print("=" * 50)
print("              KẾT QUẢ TỪNG CÂU HỎI")
print("=" * 50)
in_q = False
for line in lines:
    if line.startswith("Question q") or line.startswith("*** q") or line.startswith("*** PASS") or line.startswith("*** FAIL") or line.startswith("### Question"):
        print(line)

print("\n" + "=" * 50)
print("             BẢNG ĐIỂM TỔNG KẾT (GRADES)")
print("=" * 50)
in_provisional = False
for line in lines:
    if "Provisional grades" in line:
        in_provisional = True
    if in_provisional:
        print(line)
        if "Total:" in line:
            break
print("=" * 50)

