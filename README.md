# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ học phần **Nhập môn Xử lý Ảnh và Video** (Trường ĐH Khoa học Tự nhiên — ĐHQG-HCM).  
Ứng dụng web khép kín (End-to-End Pipeline) cho phép ghép nối nhiều ảnh chụp cùng cảnh bị lệch góc, khử nhiễu phục hồi chất lượng ảnh, tạo hiệu ứng làm mờ hậu cảnh theo chiều sâu và tìm kiếm cảnh trong bộ sưu tập bằng câu mô tả ngôn ngữ tự nhiên (Tiếng Việt & Tiếng Anh).

---

## 1. Kiến trúc hệ thống & Quy trình 4 bước

1. **Bước 1 — Căn chỉnh & Hợp nhất (`src/stitching.py`):**
   - Trích xuất đặc trưng cục bộ bằng **SIFT**, so khớp với **BFMatcher (`knnMatch`, `k=2`) + Lowe's Ratio Test (`0.75`)** và ước lượng ma trận Homography bằng **RANSAC** (`reprojThresh = 5.0 px`).
   - Tự động kiểm duyệt `ACCEPTED` / `REJECTED` (`min_inliers = 15`, `min_ratio = 0.20`). Hỗ trợ cơ chế dự phòng (`FALLBACK`) dùng trực tiếp ảnh tham chiếu khi ghép thất bại.
   - Trộn mượt vùng chồng lấp bằng **Feather Blending** (Distance Transform).
2. **Bước 2 — Phục hồi ảnh (`src/restore.py`):**
   - Tập trung xử lý suy biến **nhiễu cộng Gaussian**.
   - Đối chiếu phương pháp cổ điển làm mốc (**Non-Local Means**) với phương pháp lựa chọn (**Wavelet BayesShrink** trên không gian **YCbCr**, có chú thích sẵn vị trí mở rộng cho DnCNN/NAFNet).
   - Hiển thị vùng chi tiết phóng to $256\times 256$ (*Zoom-in patch*), bản đồ nhiệt sai khác (*Heatmap* $\times 4$) và tính **PSNR / SSIM** khi có ảnh sạch đối chiếu.
3. **Bước 3 — Xử lý theo chiều sâu (`src/depth.py`):**
   - Ước lượng bản đồ độ sâu tương đối (*Relative Depth*) bằng mô hình **Depth Anything V2 (Small)**.
   - Tạo mặt nạ vùng chọn mềm (*Soft Mask*) làm mịn bằng Gaussian, trích biên Canny $(50, 150)$, tùy chỉnh ngưỡng lấy nét (`focus_thresh`), cường độ xóa phông (`blur_intensity`) và độ mượt biên (`softness`).
4. **Bước 4 — Tìm ảnh bằng câu mô tả (`src/search.py`):**
   - Sử dụng cặp mô hình **Multilingual CLIP**: `openai/clip-vit-base-patch32` (Image Encoder, 512-d) và `sentence-transformers/clip-ViT-B-32-multilingual-v1` (DistilBERT + tầng chiếu tuyến tính **`2_Dense/model.safetensors` $768 \to 512$**).
   - Hỗ trợ truy vấn **Tiếng Việt** và **Tiếng Anh**, sắp xếp kết quả theo **Cosine Similarity**. Mặc định lập chỉ mục ảnh phục hồi (`restored`), tùy chọn chuyển sang ảnh hiệu ứng (`bokeh`).
   - Lưu trữ cục bộ trong `archive/index.json` và hỗ trợ xuất/nhập toàn bộ kho + chỉ mục dưới dạng tệp nén `.zip`.

---

## 2. Yêu cầu môi trường & Cài đặt

- **Ngôn ngữ:** Python 3.10–3.12 (đã kiểm thử trên Python `3.12.9`, PyTorch `2.15.0+cpu`, OpenCV `5.1.0`, Transformers `4.57.6`, Gradio `5.50.0`).
- **Phần cứng:** CPU đa nhân (hoặc GPU NVIDIA hỗ trợ CUDA để tăng tốc Bước 3 và Bước 4).

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy ứng dụng Local & Tải Model/Weights

Tại thư mục gốc chứa `app.py`, chạy lệnh:

```powershell
python app.py
```

Mở trình duyệt và truy cập: **`http://127.0.0.1:7860`**

### Pretrained Weights / Models
Ứng dụng không yêu cầu tải thủ công các tệp weights. Biến môi trường `HF_HOME` trong `app.py` trỏ tới `hf_cache/`; trong lần chạy đầu tiên của **Bước 3** và **Bước 4**, thư viện sẽ tự động tải và lưu đệm:

| Bước | Định danh Hugging Face | Vai trò & kích thước ước tính |
|:---:|---|---|
| Bước 3 | `depth-anything/Depth-Anything-V2-Small-hf` | Ước lượng độ sâu tương đối (~98 MB) |
| Bước 4 | `openai/clip-vit-base-patch32` | CLIP Image Encoder, vector 512 chiều (~605 MB) |
| Bước 4 | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Text Encoder đa ngôn ngữ + `2_Dense/model.safetensors` (~540 MB) |

---

## 4. Cấu trúc thư mục dự án (theo Mục 5 `final-project.pdf`)

```text
CV_finalterm/
├── app.py                  # [5.1] Giao diện Web Gradio & điều phối luồng 4 bước (gr.State)
├── requirements.txt        # [5.1] Danh sách thư viện Python phụ thuộc
├── README.md               # [5.1] Hướng dẫn cài đặt, chạy local, weights và phân công nhóm
├── .gitignore              # Loại trừ cache, môi trường ảo, archive cục bộ và file tạm LaTeX
├── src/                    # [5.1] Mã nguồn xử lý tách theo mô-đun
│   ├── __init__.py
│   ├── stitching.py        # Bước 1: SIFT, RANSAC, Warp, kiểm duyệt & Feather Blending
│   ├── restore.py          # Bước 2: NLM (Baseline), Wavelet BayesShrink & PSNR/SSIM
│   ├── depth.py            # Bước 3: Depth Anything V2 Small, Soft Mask, Canny & Bokeh
│   └── search.py           # Bước 4: Multilingual CLIP (+2_Dense), JSON & ZIP export/import
├── sample_data/            # [5.2] Bộ ảnh mẫu tự chụp (3 ảnh ấm siêu tốc) & DATA_SOURCE.md
├── results/                # [5.2] Hình kết quả minh họa, ảnh UI Gradio & metrics_summary.json
│   └── ui_screenshots/     # 6 ảnh chụp màn hình giao diện thực tế (luồng chính & ca lỗi)
├── report/                 # [5.3] Báo cáo đồ án cuối kỳ (LaTeX + build_assets.py + main.pdf)
│   ├── main.pdf            # Báo cáo hoàn chỉnh (2 chương, 9 trang nội dung chính + TLTK + Phụ lục)
│   ├── main.tex, content.tex, metadata.tex, config.tex, titlepage.tex
│   ├── build_assets.py     # Script chạy pipeline thật tái lập hình, bảng và macros
│   ├── images/             # Logo & ảnh chụp màn hình giao diện Gradio
│   └── generated/          # Tài nguyên tự sinh cho báo cáo
├── demo/                   # [5.4] Hướng dẫn chạy demo trực tiếp & kịch bản trình diễn
├── archive/                # Thư mục tự sinh lưu ảnh kết quả & index.json (gitignored)
└── hf_cache/               # Bộ nhớ đệm mô hình Hugging Face cục bộ (gitignored)
```

---

## 5. Bảng phân công đóng góp (Nhóm 3 sinh viên)

| STT | Họ và Tên | MSSV | Nhiệm vụ phụ trách | Tỷ lệ đóng góp |
|:---:|-----------|:----:|--------------------|:-------------:|
| 1 | Nguyễn Hữu Nhất Vũ | `23200035` | Thiết kế & cài đặt **Bước 1** (SIFT, RANSAC, ghép ảnh, xử lý ngoại lệ `rejected`/`fallback`), tích hợp kiểm thử và báo cáo cuối kỳ. | 33.3% |
| 2 | Nguyễn Hữu Đức | `23200007` | Thiết kế & cài đặt **Bước 2** (NLM, Wavelet BayesShrink, PSNR/SSIM) và **Bước 3** (Depth Anything V2, Soft Mask, Bokeh). | 33.3% |
| 3 | Phạm Đăng Bảo | `23200000` | Thiết kế & cài đặt **Bước 4** (Multilingual CLIP, xuất/nhập `.zip`), xây dựng giao diện **Gradio** tổng hợp và video/slides demo. | 33.3% |

---

## 6. Liên kết tài liệu & kết quả

- **Báo cáo cuối kỳ (PDF):** [`report/main.pdf`](report/main.pdf) *(2 chương, 9 trang nội dung chính; Tài liệu tham khảo và Phụ lục A–C tính riêng)*.
- **Slides thuyết trình:** *(đặt tại `report/slides.pdf` khi hoàn thiện)*.
- **Nguồn dữ liệu kiểm thử:** [`sample_data/DATA_SOURCE.md`](sample_data/DATA_SOURCE.md).
- **Kết quả minh họa & số liệu:** [`results/README.md`](results/README.md).
- **Hướng dẫn demo:** [`demo/README.md`](demo/README.md).

---

## 7. Một số hạn chế quan sát được

- **Bóng ma (Ghosting) & viền đen chéo ở Bước 1:** Homography 2D gây bóng đôi trên vật thể tiền cảnh (dây điện) khi camera có dịch chuyển thị sai (parallax); ảnh sau warp chưa tự cắt viền đen.
- **Rò biên chiều sâu trên vật thể trong suốt/phản xạ:** Thân ấm thủy tinh và nền gạch bóng làm vùng chọn mềm có khe cắt nhẹ dù quai và nắp tách tốt.
- **Biên độ điểm Tiếng Việt hẹp hơn Tiếng Anh:** Bộ mã hóa văn bản đa ngôn ngữ chưng cất đôi khi có khoảng cách giữa hạng 1 và hạng 2 sát hơn truy vấn Tiếng Anh.
- **Tốc độ xử lý trên CPU & khử nhiễu ở ngưỡng cao:** Wavelet BayesShrink hơi làm mềm chi tiết mảnh ở cường độ cao (`h = 15`) và chưa tích hợp mạng học sâu (DnCNN/NAFNet); thời gian suy luận trên CPU dao động tùy tải máy (~1.1–2.6 s ở Bước 3 và ~5.8–9.5 s ở Bước 2 trên ảnh lớn `1510×1754`).
- **Tìm kiếm tuyến tính JSON:** Phù hợp quy mô nhỏ; cần FAISS/HNSW khi mở rộng kho lưu trữ lớn.
