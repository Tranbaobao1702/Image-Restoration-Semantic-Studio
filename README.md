# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ môn Nhập môn xử lý ảnh và video, lớp 23ĐTV-Nhúng, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM.

Ứng dụng web nhận 1 đến 3 ảnh chụp cùng một cảnh và xử lý qua bốn bước. Kết quả của bước trước là đầu vào của bước sau.

| Bước | Việc làm | Phương pháp | Mã nguồn |
|:---:|---|---|---|
| 1 | Căn chỉnh và ghép ảnh, báo chấp nhận hoặc từ chối kèm lý do | SIFT, RANSAC | `src/stitching.py` |
| 2 | Khử nhiễu và so sánh hai phương pháp | NLM, Wavelet BayesShrink | `src/restore.py` |
| 3 | Làm mờ hậu cảnh theo độ sâu | Depth Anything V2 Small | `src/depth.py` |
| 4 | Tìm lại cảnh bằng câu mô tả tiếng Việt hoặc tiếng Anh | CLIP ViT-B/32 đa ngôn ngữ | `src/search.py` |

## Cài đặt

Cần Python 3.10 đến 3.12. Ứng dụng chạy được trên máy không có card đồ họa. Mở cửa sổ lệnh tại thư mục này rồi chạy:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Trên macOS hoặc Linux, thay dòng thứ hai bằng `source .venv/bin/activate`.

## Cách 1: chạy bằng Jupyter Notebook

```powershell
jupyter lab final_project.ipynb
```

Chọn Run All. Notebook chạy đủ bốn bước trên ba ảnh trong `input/stitching/` và hiện kết quả ngay dưới từng ô. Ô cuối cùng mở giao diện web. Notebook chứa toàn bộ mã nguồn nên không cần thư mục `src/`.

## Cách 2: chạy ứng dụng web bằng Python

```powershell
python app.py
```

Mở trình duyệt tại `http://127.0.0.1:7860`.

## Mô hình

Không cần tải mô hình bằng tay. Lần đầu chạy Bước 3 và Bước 4, máy cần có mạng để ứng dụng tự tải ba mô hình từ Hugging Face. Các lần sau ứng dụng đọc lại từ bộ nhớ đệm.

| Mô hình | Dùng ở | Dung lượng |
|---|:---:|---:|
| `depth-anything/Depth-Anything-V2-Small-hf` | Bước 3 | 98 MB |
| `openai/clip-vit-base-patch32` | Bước 4 | 605 MB |
| `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Bước 4 | 540 MB |

## Chạy thử trên giao diện web

1. Tab 1: tải ba ảnh trong `input/stitching/`, đánh dấu ô cộng nhiễu giả lập rồi bấm ghép ảnh.
2. Tab 2: bấm khử nhiễu để so sánh ảnh nhiễu, NLM và Wavelet.
3. Tab 3: chỉnh cường độ làm mờ, tạo hiệu ứng, đặt tên cảnh rồi lưu vào kho.
4. Tab 4: gõ câu mô tả, ví dụ "a figure of a man wearing a hat", rồi bấm tìm kiếm.

Để thử tình huống lỗi, tải hai ảnh `frame1_stitiching.jpg` và `frame2_stitching.jpg` trong `input/Error/` ở tab 1, hoặc để trống câu mô tả ở tab 4.

## Nội dung bài nộp

| Mục | Vị trí |
|---|---|
| Notebook | [final_project.ipynb](final_project.ipynb) |
| Mã nguồn | `app.py`, `src/`, `tools/` |
| Ảnh đầu vào và nguồn ảnh | `input/`, [input/DATA_SOURCE.md](input/DATA_SOURCE.md) |
| Hình kết quả từng bước | `results/figures/` |
| Ảnh chụp giao diện | `results/ui_screenshots/` |
| Số liệu trong báo cáo | `results/metrics_summary.json` |
| Báo cáo | [report/main.pdf](report/main.pdf) |
| Slide | [report/slides.pdf](report/slides.pdf) |
| Video demo | `demo/` |

## Đóng góp

| Họ và tên | Mã số | Công việc | Tỷ lệ |
|---|:---:|---|:---:|
| Nguyễn Hữu Nhất Vũ | 23200035 | Bước 1, kiểm thử ứng dụng, viết báo cáo | 33,3% |
| Nguyễn Hữu Đức | 23200007 | Bước 2 và Bước 3 | 33,3% |
| Trần Đăng Bảo | 23200065 | Bước 4, giao diện Gradio, chuẩn bị phần trình diễn | 33,3% |
