# CS188 Spring 2026 — Projects 1, 2, 3, 5

Mã nguồn triển khai, bộ kiểm thử và kết quả thực nghiệm cho các project của [UC Berkeley CS188 Spring 2026](https://inst.eecs.berkeley.edu/~cs188/sp26/projects/).

## Cài đặt

Môi trường đã chạy: Python 3.11. Cài các thư viện cho Project 5, Web Lab và công cụ xuất hình:

```bash
python -m pip install -r requirements.txt
```

Dữ liệu MNIST, Language ID, văn bản Shakespeare và các checkpoint đã được đưa vào repository để chạy lại tại máy. Giao diện đồ họa Pacman/Gridworld cần Tkinter; bộ chấm `--no-graphics` không cần mở cửa sổ.

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| `search/` | Project 1: DFS, BFS, UCS, A*, CornersProblem và FoodSearchProblem |
| `multiagent/` | Project 2: ReflexAgent, Minimax, Alpha–Beta, Expectimax và hàm đánh giá |
| `reinforcement/` | Project 3: Value Iteration, Prioritized Sweeping, Q-learning và Approximate Q-learning |
| `machinelearning/` | Project 5: các mô hình, hàm mất mát, huấn luyện, dữ liệu và thí nghiệm mở rộng |
| `scripts/` | Công cụ chạy bộ chấm, kiểm tra trường hợp biên và xuất kết quả Projects 1–3 |
| `results/projects_1_2_3/` | Log, điểm từng câu, metrics, trạng thái replay, ảnh, GIF và bảng Q |
| `results/project5/` | Log và điểm bộ chấm Project 5 |
| `reports_and_charts/` | Kết quả Project 5: PNG, JSON và văn bản sinh mẫu |
| `checkpoints/` | Trọng số mô hình đã huấn luyện |
| `references/` | Mã khung gốc Projects 1–3 dùng để kiểm tra tính toàn vẹn |
| `demo_web_app.py` | Web Lab tương tác của Project 5 |

## Chạy Projects 1, 2, 3

Từ thư mục gốc, chạy toàn bộ bộ chấm kỹ thuật:

```bash
python scripts/run_projects.py --grading-only
python scripts/check_edges.py
```

Chạy cả bộ chấm và các thí nghiệm minh họa, xuất lại ảnh, GIF, replay và metrics:

```bash
python scripts/run_projects.py
```

Có thể chọn riêng một project, ví dụ:

```bash
python scripts/run_projects.py --project 1
```

Mỗi project chạy trong tiến trình riêng vì các bộ khung có module trùng tên. Các script kiểm tra file hỗ trợ và test với mã khung gốc trước khi chấm.

Một số lệnh mở giao diện trực tiếp, chạy trong thư mục tương ứng:

```bash
cd search
python pacman.py -l mediumMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
cd ../multiagent
python pacman.py -l smallClassic -p ExpectimaxAgent -a evalFn=better,depth=2
cd ../reinforcement
python gridworld.py -a value -i 100
python crawler.py
cd ..
```

## Chạy Project 5

```bash
cd machinelearning
python autograder.py --no-graphics
python demo_evaluation.py
python extensions_experiments.py
cd ..
```

Hai script thí nghiệm huấn luyện mô hình, xuất kết quả vào `reports_and_charts/` và ghi checkpoint vào `checkpoints/`. Chạy lại có thể thay các kết quả và trọng số đang lưu; thời gian chạy phụ thuộc CPU/GPU.

Các phần mở rộng gồm khảo sát optimizer/hàm kích hoạt, Deep CNN và ảnh dịch chuyển, học chuỗi theo độ dài thực cùng BiGRU/Self-Attention, và Enhanced Character-GPT với positional embedding và multi-head attention.

## Mở Web Lab

Từ thư mục gốc:

```bash
python demo_web_app.py
```

Ứng dụng nạp checkpoint có sẵn và mở tại **http://127.0.0.1:8000**. Các chế độ gồm Perceptron, hồi quy, MLP nhận dạng chữ số, RNN nhận dạng ngôn ngữ, CNN với ROI/vẽ tay và causal attention/sinh ký tự. Dùng `python demo_web_app.py --no-browser` nếu muốn tự mở trình duyệt.

## Kết quả đã lưu

| Project | Điểm kỹ thuật local | Minh chứng |
| --- | --- | --- |
| 1 | 26/25, gồm điểm cộng Q7 | [grades.json](results/projects_1_2_3/project1/grades.json) |
| 2 | 25/25 | [grades.json](results/projects_1_2_3/project2/grades.json) |
| 3 | 26/25, gồm điểm cộng Q4 | [grades.json](results/projects_1_2_3/project3/grades.json) |
| 5 | 25/25 | [grades.json](results/project5/grades.json) |

Số liệu Project 5 nằm trong [baseline_metrics.json](reports_and_charts/baseline_metrics.json) và [extension_metrics.json](reports_and_charts/extension_metrics.json). Điểm kỹ thuật không bao gồm mục khai báo AI/cộng tác trên hệ thống lớp. Bộ dữ liệu CNN Q5 của mã khung có phần đánh giá chồng lấn với train; kết quả đó cần phân biệt với thí nghiệm Deep CNN trên tập test độc lập.

## Nguồn mã khung

Môi trường Pacman, công cụ chấm và mã khung thuộc dự án [Berkeley AI](https://ai.berkeley.edu/). Các thông báo bản quyền và ghi công trong file gốc được giữ nguyên; việc sử dụng và phân phối mã khung tuân theo điều khoản của tác giả. Mã triển khai và các phần mở rộng nằm cùng các file hỗ trợ để có thể chạy lại trực tiếp.
