# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ học phần Nhập môn xử lý ảnh và video (Trường ĐH Khoa học Tự nhiên, ĐHQG-HCM).  
Ứng dụng web cho phép ghép nối 1 đến 3 ảnh chụp cùng cảnh có vùng chồng lấp, khử nhiễu phục hồi chất lượng ảnh, làm mờ hậu cảnh theo chiều sâu và tìm kiếm cảnh trong bộ sưu tập bằng câu mô tả tiếng Việt hoặc tiếng Anh.

---

## 1. Kiến trúc hệ thống và quy trình 4 bước

1. **Bước 1 (Căn chỉnh và hợp nhất, `src/stitching.py`):**
   - Trích xuất đặc trưng cục bộ bằng SIFT (Scale-Invariant Feature Transform), so khớp bằng BFMatcher (`knnMatch`, `k=2`) kết hợp lọc tỷ lệ khoảng cách Lowe (`0.75`) và ước lượng ma trận Homography bằng RANSAC (`reprojThresh = 5.0 px`).
   - Kiểm duyệt trạng thái `ACCEPTED` hoặc `REJECTED` (`min_inliers = 15`, `min_ratio = 0.20`). Khi ghép thất bại, giao diện mở nút dự phòng (`FALLBACK`) để tiếp tục bằng ảnh tham chiếu.
   - Trộn mượt vùng chồng lấp bằng Feather Blending dựa trên Distance Transform.
2. **Bước 2 (Phục hồi ảnh, `src/restore.py`):**
   - Tập trung xử lý nhiễu cộng Gaussian.
   - Đối chiếu phương pháp cơ sở Non-Local Means (NLM) với phương pháp Wavelet BayesShrink trên không gian YCbCr (có chú thích vị trí mở rộng cho DnCNN hoặc NAFNet).
   - Hiển thị vùng chi tiết trung tâm phóng to 256×256, bản đồ sai khác (nhân 4 theo thang màu JET) và tính PSNR, SSIM khi có ảnh sạch đối chiếu.
3. **Bước 3 (Xử lý theo chiều sâu, `src/depth.py`):**
   - Ước lượng bản đồ độ sâu tương đối bằng mô hình Depth Anything V2 (Small).
   - Tạo mặt nạ mềm làm mịn bằng Gaussian, trích biên Canny (50, 150) và cho phép chỉnh ngưỡng lấy nét (`focus_thresh`), cường độ làm mờ hậu cảnh (`blur_intensity`) và độ mượt chuyển biên (`softness`).
4. **Bước 4 (Tìm ảnh bằng câu mô tả, `src/search.py`):**
   - Dùng không gian biểu diễn chung 512 chiều của CLIP ViT-B/32: nhánh ảnh lấy từ `openai/clip-vit-base-patch32`, còn nhánh văn bản dùng `sentence-transformers/clip-ViT-B-32-multilingual-v1` (mô hình đa ngôn ngữ được chưng cất tri thức khớp với không gian ảnh CLIP, kèm tầng chiếu tuyến tính `2_Dense/model.safetensors` chiếu từ 768 xuống 512 chiều).
   - Hỗ trợ truy vấn tiếng Việt và tiếng Anh, sắp xếp kết quả theo Cosine Similarity. Mặc định lập chỉ mục ảnh đã phục hồi (`restored`), tùy chọn chuyển sang ảnh có hiệu ứng (`bokeh`).
   - Lưu trữ cục bộ trong `archive/index.json` và hỗ trợ xuất/nhập kho ảnh kèm chỉ mục dưới dạng tệp `.zip`.

---

## 2. Yêu cầu môi trường và cài đặt

- **Ngôn ngữ:** Python 3.10 đến 3.12 (đã kiểm thử với Python `3.12.9`, PyTorch `2.15.0+cpu`, OpenCV `5.1.0`, Transformers `4.57.6`, Gradio `5.50.0`).
- **Phần cứng:** CPU đa nhân (hoặc GPU NVIDIA hỗ trợ CUDA để tăng tốc Bước 3 và Bước 4).

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

---

## 3. Hướng dẫn chạy cục bộ và tải tệp trọng số

Tại thư mục gốc chứa `app.py`, chạy lệnh:

```powershell
python app.py
```

Mở trình duyệt và truy cập `http://127.0.0.1:7860`.

### Tệp trọng số mô hình pretrained
Người dùng không cần tải thủ công tệp trọng số. Biến môi trường `HF_HOME` trong `app.py` trỏ về thư mục `hf_cache/`. Trong lần chạy đầu tiên của Bước 3 và Bước 4, thư viện tự động tải và lưu đệm ba mô hình từ Hugging Face:

| Bước | Định danh Hugging Face | Vai trò và kích thước ước tính |
|:---:|---|---|
| Bước 3 | `depth-anything/Depth-Anything-V2-Small-hf` | Ước lượng bản đồ độ sâu tương đối (~98 MB) |
| Bước 4 | `openai/clip-vit-base-patch32` | Nhánh ảnh CLIP xuất vector 512 chiều (~605 MB) |
| Bước 4 | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Nhánh văn bản đa ngôn ngữ kèm `2_Dense/model.safetensors` (~540 MB) |

---

## 4. Cấu trúc thư mục dự án (theo Mục 5 đề bài)

```text
final_group_<ID>/
├── app.py                  # [5.1] Giao diện web Gradio và điều phối 4 bước (gr.State)
├── requirements.txt        # [5.1] Danh sách thư viện Python phụ thuộc
├── README.md               # [5.1] Hướng dẫn cài đặt, chạy cục bộ, trọng số và phân công nhóm
├── .gitignore              # Loại trừ cache, môi trường ảo, archive cục bộ và tệp tạm LaTeX
├── src/                    # [5.1] Mã nguồn xử lý tách theo mô-đun
│   ├── __init__.py
│   ├── stitching.py        # Bước 1: SIFT, RANSAC, warp, kiểm duyệt và Feather Blending
│   ├── restore.py          # Bước 2: NLM, Wavelet BayesShrink và PSNR/SSIM
│   ├── depth.py            # Bước 3: Depth Anything V2 Small, mặt nạ mềm, biên Canny và Bokeh
│   └── search.py           # Bước 4: CLIP đa ngôn ngữ (+2_Dense), JSON và xuất/nhập tệp .zip
├── sample_data/            # [5.2] Bộ ảnh mẫu tự chụp (3 ảnh ấm siêu tốc) và DATA_SOURCE.md
├── results/                # [5.2] Hình kết quả minh họa, ảnh giao diện Gradio và metrics_summary.json
│   └── ui_screenshots/     # 6 ảnh chụp màn hình giao diện thực tế (luồng chính và ca lỗi)
├── report/                 # [5.3] Báo cáo cuối kỳ (LaTeX, build_assets.py và main.pdf)
│   ├── main.pdf            # Báo cáo hoàn chỉnh (2 chương, 10 trang nội dung chính, TLTK và Phụ lục)
│   ├── main.tex, content.tex, metadata.tex, config.tex, titlepage.tex
│   ├── build_assets.py     # Kịch bản chạy pipeline thật tái lập hình, bảng và macros
│   ├── images/             # Logo và ảnh chụp màn hình giao diện Gradio
│   └── generated/          # Tài nguyên tự sinh cho báo cáo
├── demo/                   # [5.4] Hướng dẫn demo cục bộ, kịch bản chạy và nơi đặt video demo
├── archive/                # Thư mục tự sinh lưu ảnh kết quả và index.json (gitignored)
└── hf_cache/               # Bộ nhớ đệm mô hình Hugging Face cục bộ (gitignored)
```

---

## 5. Bảng phân công đóng góp (Nhóm 3 sinh viên)

| STT | Họ và Tên | MSSV | Nhiệm vụ phụ trách | Tỷ lệ đóng góp |
|:---:|-----------|:----:|--------------------|:-------------:|
| 1 | Nguyễn Hữu Nhất Vũ | `23200035` | Thiết kế và cài đặt Bước 1 (SIFT, RANSAC, ghép ảnh, xử lý ngoại lệ `rejected`/`fallback`), tích hợp kiểm thử và báo cáo cuối kỳ. | 33.3% |
| 2 | Nguyễn Hữu Đức | `23200007` | Thiết kế và cài đặt Bước 2 (NLM, Wavelet BayesShrink, PSNR/SSIM) và Bước 3 (Depth Anything V2, mặt nạ mềm, Bokeh). | 33.3% |
| 3 | Trần Đăng Bảo | `23200000` | Thiết kế và cài đặt Bước 4 (CLIP đa ngôn ngữ, xuất/nhập tệp `.zip`), xây dựng giao diện Gradio tổng hợp và video/slides demo. | 33.3% |

*(Lưu ý: cần thay MSSV giữ chỗ `23200000` của thành viên thứ ba trước khi đóng gói nộp bài).*

---

## 6. Liên kết tài liệu và kết quả

- **Báo cáo cuối kỳ (PDF):** [`report/main.pdf`](report/main.pdf). Báo cáo gồm 2 chương trong 10 trang nội dung chính, tài liệu tham khảo và Phụ lục A đến C tính riêng.
- **Tệp bài chiếu thuyết trình (PDF):** cần bổ sung tại `report/slides.pdf` trước khi nộp bài theo Mục 5.3.
- **Nguồn dữ liệu kiểm thử:** [`sample_data/DATA_SOURCE.md`](sample_data/DATA_SOURCE.md).
- **Kết quả minh họa và số liệu:** [`results/README.md`](results/README.md).
- **Hướng dẫn demo và video:** [`demo/README.md`](demo/README.md). Theo Mục 5.4, nếu không gửi đường dẫn web công khai thì cần quay và đính kèm tệp video demo trong thư mục `demo/`.

---

## 7. Hạn chế quan sát được

- **Bóng ma, mặt nạ điểm đen và khung warp ở Bước 1:** Homography 2D gây bóng đôi trên dây điện tiền cảnh khi có thị sai (parallax) và chưa tự cắt viền đen chéo. Mặt nạ `mask_mov` lọc theo mức xám lớn hơn 0 có thể bỏ sót điểm ảnh đen thật bên trong balo hoặc dây điện, khung warp chưa vẽ chồng lên ảnh tham chiếu và khi ghép 3 ảnh giao diện chỉ giữ ảnh trung gian của lượt ghép cuối.
- **Lệch khung đo ở chế độ Demo Bước 2 và tốc độ trên CPU:** Chế độ Demo cộng nhiễu trước Bước 1 nên khung ảnh ghép nhiễu lệch nhẹ so với ảnh ghép sạch khi tính PSNR trên giao diện, đồng thời Tab 2 chưa đặt khung ảnh nhiễu toàn cảnh cạnh hai ảnh sau khử nhiễu. Wavelet BayesShrink làm mờ nhẹ chi tiết mảnh ở `h = 15`. Thời gian chạy trên CPU dao động tùy tải máy (khoảng 1.1 đến 2.6 giây ở Bước 3 và 5.8 đến 9.5 giây ở Bước 2 trên ảnh 1510×1754).
- **Hụt độ sâu trên bề mặt trong suốt và phản xạ ở Bước 3:** Vỏ thủy tinh trong suốt của ấm và nền gạch phản chiếu ánh sáng làm mô hình ước lượng hụt độ sâu, khiến mặt nạ mềm bị khuyết nhẹ ở phần thân ấm.
- **Chưa bắt ngoại lệ khi thiếu mô hình và giới hạn kho tìm kiếm ở Bước 4:** Các hàm nạp mô hình trong `src/depth.py` và `src/search.py` chưa bọc `try/except` để báo lỗi tiếng Việt qua `gr.Error` khi máy mất mạng và chưa có bộ nhớ đệm. Mô hình mã hóa văn bản đa ngôn ngữ được rút gọn bằng kỹ thuật chưng cất tri thức cho biên độ điểm tiếng Việt hẹp hơn tiếng Anh ở truy vấn tách cà phê, còn cách lưu phẳng trong `index.json` chỉ phù hợp kho ảnh nhỏ.
