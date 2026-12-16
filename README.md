# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ học phần **Nhập môn Xử lý Ảnh và Video**.  
Ứng dụng web khép kín (End-to-End Pipeline) cho phép ghép nối nhiều ảnh chụp cùng cảnh bị lệch góc, khử nhiễu phục hồi chất lượng ảnh, tạo hiệu ứng làm mờ hậu cảnh theo chiều sâu và tìm kiếm cảnh trong bộ sưu tập bằng câu mô tả ngôn ngữ tự nhiên.

---

## 1. Kiến trúc hệ thống & Quy trình 4 bước

1. **Bước 1 — Căn chỉnh & Hợp nhất (Image Alignment & Stitching):**
   - Trích xuất đặc trưng cục bộ bằng **SIFT**, so khớp điểm với **BFMatcher + Lowe's Ratio Test** và ước lượng ma trận biến đổi phối cảnh bằng **RANSAC**.
   - Tự động kiểm duyệt trạng thái `ACCEPTED` / `REJECTED` dựa trên số lượng và tỷ lệ điểm hợp lệ (*inliers*). Hỗ trợ cơ chế dự phòng (*fallback*) dùng trực tiếp ảnh tham chiếu nếu ghép thất bại.
   - Trộn mượt vùng chồng lấp bằng **Feather Blending** (Distance Transform).
2. **Bước 2 — Phục hồi ảnh (Image Denoising):**
   - Tập trung xử lý suy biến **nhiễu Gaussian**.
   - So sánh trực quan giữa phương pháp cổ điển làm mốc (**Non-Local Means**) và phương pháp nâng cao (**Wavelet BayesShrink** / mạng học sâu **DnCNN**).
   - Hiển thị vùng chi tiết phóng to (*Zoom-in patch*), bản đồ nhiệt sai khác (*Difference Map*) và tính toán chỉ số định lượng **PSNR / SSIM** khi có ảnh sạch đối chiếu.
3. **Bước 3 — Xử lý theo chiều sâu (Depth-based Portrait / Bokeh):**
   - Ước lượng bản đồ độ sâu tương đối (*Relative Depth*) bằng mô hình **Depth Anything V2 (Small)**.
   - Tạo mặt nạ vùng chọn mềm (*Soft Mask*) với mép chuyển mờ dần bằng Gaussian Blur, cho phép tùy chỉnh ngưỡng lấy nét và cường độ xóa phông theo thời gian thực.
4. **Bước 4 — Tìm ảnh bằng câu mô tả (Semantic Image Search):**
   - Trích xuất vector đặc trưng đa phương thức bằng **Multilingual CLIP** (`openai/clip-vit-base-patch32` & `sentence-transformers/clip-ViT-B-32-multilingual-v1`).
   - Hỗ trợ truy vấn tìm kiếm bằng **Tiếng Việt** và **Tiếng Anh**, sắp xếp kết quả theo độ tương đồng **Cosine Similarity**.
   - Hỗ trợ xuất/nhập toàn bộ kho lưu trữ và chỉ mục tìm kiếm dưới dạng tệp nén `.zip`.

---

## 2. Yêu cầu môi trường & Cài đặt

- **Ngôn ngữ:** Python 3.10+ (Khuyến nghị Python 3.10 – 3.12).
- **Phần cứng:** CPU đa nhân (hoặc GPU NVIDIA hỗ trợ CUDA để tăng tốc Bước 3 và Bước 4).

### Các bước cài đặt

1. **Clone repository về máy:**
   ```bash
   git clone <LINK_REPOSITORY_CUA_NHOM>
   cd media_studio
   ```

2. **Tạo và kích hoạt môi trường ảo (khuyến nghị):**
   ```bash
   python -m venv .venv
   # Trên Windows:
   .venv\Scripts\activate
   # Trên macOS/Linux:
   source .venv/bin/activate
   ```

3. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 3. Hướng dẫn chạy ứng dụng Local & Tải Model

### Chạy ứng dụng Web
Tại thư mục gốc chứa file `app.py`, chạy lệnh:
```bash
python app.py
```
Sau khi khởi chạy thành công, mở trình duyệt và truy cập địa chỉ: **`http://127.0.0.1:7860`**

### Thông tin về Pretrained Weights / Models
Ứng dụng không yêu cầu tải thủ công các file weights nặng từ bên ngoài. Trong lần đầu tiên chạy **Bước 3** và **Bước 4**, thư viện `transformers` sẽ tự động tải và lưu cache các mô hình từ Hugging Face:
- **Depth Estimation (Bước 3):** `depth-anything/Depth-Anything-V2-Small-hf` (~98 MB)
- **Image Encoder (Bước 4):** `openai/clip-vit-base-patch32` (~605 MB)
- **Multilingual Text Encoder (Bước 4):** `sentence-transformers/clip-ViT-B-32-multilingual-v1` (~540 MB)

*(Lưu ý: Đảm bảo kết nối Internet ổn định trong lần chạy đầu tiên để quá trình tải model không bị gián đoạn).*

---

## 4. Cấu trúc thư mục dự án

```text
media_studio/
├── app.py                  # Giao diện Web Gradio & điều phối luồng dữ liệu 4 bước
├── requirements.txt        # Danh sách các thư viện Python phụ thuộc
├── README.md               # Tài liệu hướng dẫn cài đặt, sử dụng và phân công nhóm
├── .gitignore              # Cấu hình loại trừ file tạm khi đẩy lên Git
├── src/
│   ├── __init__.py
│   ├── stitching.py        # Module Bước 1: SIFT, RANSAC, Warp & Feather Blending
│   ├── restore.py          # Module Bước 2: Khử nhiễu & tính toán PSNR/SSIM
│   ├── depth.py            # Module Bước 3: Depth Anything V2 & hiệu ứng Bokeh
│   └── search.py           # Module Bước 4: Multilingual CLIP & lưu trữ JSON/ZIP
├── sample_data/            # Dữ liệu ảnh mẫu dùng để kiểm thử
└── archive/                # Thư mục tự động sinh ra để lưu ảnh kết quả & index.json
```

---

## 5. Bảng phân công đóng góp (Nhóm 3 sinh viên)

| STT | Họ và Tên | MSSV | Nhiệm vụ phụ trách | Tỷ lệ đóng góp |
|:---:|-----------|:----:|--------------------|:-------------:|
| 1 | *[Điền tên Thành viên 1]* | *[MSSV]* | Thiết kế & cài đặt **Bước 1** (Căn chỉnh, RANSAC, ghép ảnh, xử lý ngoại lệ `rejected`/`fallback`). | 33.3% |
| 2 | *[Điền tên Thành viên 2]* | *[MSSV]* | Thiết kế & cài đặt **Bước 2** (Khử nhiễu, so sánh Baseline, PSNR/SSIM) và **Bước 3** (Ước lượng độ sâu, Soft Mask, Bokeh). | 33.3% |
| 3 | *[Điền tên Thành viên 3]* | *[MSSV]* | Thiết kế & cài đặt **Bước 4** (Tìm kiếm ngữ nghĩa CLIP, xuất/nhập chỉ mục), xây dựng giao diện **Gradio** tổng hợp, kiểm thử và viết báo cáo. | 33.3% |

---

## 6. Một số hạn chế quan sát được

- **Hiện tượng bóng ma (Ghosting) khi ghép ảnh:** Phép biến đổi Homography 2D hoạt động tốt nhất trên cảnh phẳng hoặc khi camera chỉ xoay quanh tâm quang học. Nếu người chụp di chuyển vị trí camera gây thị sai (parallax) giữa vật thể gần và nền xa, vật thể nổi có thể xuất hiện bóng mờ nhẹ tại vùng chồng lấp.
- **Tốc độ xử lý trên CPU:** Các mô hình Transformer ở Bước 3 và Bước 4 mất khoảng 2–5 giây cho mỗi lượt suy luận nếu chạy thuần trên CPU (chạy dưới 0.5 giây nếu có GPU).