# Intelligent Media Restoration & Semantic Archiving Studio

Đồ án cuối kỳ học phần Nhập môn xử lý ảnh và video tại Trường Đại học Khoa học Tự nhiên thuộc Đại học Quốc gia Thành phố Hồ Chí Minh.  
Ứng dụng web cho phép ghép nối 1 đến 3 ảnh chụp cùng cảnh có vùng chồng lấp, khử nhiễu phục hồi chất lượng ảnh, làm mờ hậu cảnh theo độ sâu tương đối và tìm kiếm lại cảnh trong bộ sưu tập bằng câu mô tả tiếng Việt hoặc tiếng Anh.

---

## 1. Kiến trúc ứng dụng và quy trình 4 bước

1. Bước 1 căn chỉnh và hợp nhất ảnh trong `src/stitching.py`:
   - Trích xuất đặc trưng cục bộ bằng `SIFT`, so khớp bằng `BFMatcher` với `k = 2` kết hợp lọc tỷ lệ khoảng cách `Lowe` ở ngưỡng `0,75` và ước lượng ma trận biến đổi phối cảnh `Homography` bằng `RANSAC` ở ngưỡng sai số chiếu lại `5,0 px`.
   - Kiểm duyệt kết quả ghép qua hai ngưỡng `min_inliers = 15` và `min_ratio = 0,20` để gán trạng thái `ACCEPTED` hoặc `REJECTED`. Khi ghép thất bại, giao diện mở nút dự phòng để người dùng tiếp tục quy trình chỉ với ảnh tham chiếu đầu tiên.
   - Hiển thị cặp điểm khớp trước và sau lọc `RANSAC`, ảnh chồng sau biến đổi phối cảnh, mặt nạ vùng điểm ảnh hợp lệ biến đổi từ mặt nạ trắng và ảnh ghép hoàn chỉnh bằng `Feather Blending` dựa trên `Distance Transform`.
2. Bước 2 phục hồi ảnh khử nhiễu trong `src/restore.py`:
   - Tập trung xử lý suy biến nhiễu cộng Gaussian.
   - Đặt song song toàn cảnh ảnh bị nhiễu, kết quả của phương pháp cơ sở `Non-Local Means` viết tắt là `NLM` và kết quả của phương pháp `Wavelet BayesShrink` trên không gian màu `YCbCr`.
   - Hiển thị cùng một vùng chi tiết trung tâm phóng to lên `256×256` điểm ảnh, bản đồ sai khác nhân 4 theo thang màu `JET` và tính chỉ số `PSNR`, `SSIM` khi có ảnh sạch đối chiếu.
3. Bước 3 xử lý theo chiều sâu trong `src/depth.py`:
   - Ước lượng bản đồ độ sâu tương đối từ một ảnh đơn bằng mô hình `Depth Anything V2 Small`.
   - Tạo mặt nạ mềm làm mịn biên bằng bộ lọc Gaussian, trích biên đối tượng bằng bộ dò biên `Canny` ở ngưỡng `50` và `150`, cho phép chỉnh ngưỡng lấy nét `focus_thresh`, cường độ làm mờ hậu cảnh `blur_intensity` cùng độ mượt chuyển biên `softness`, đồng thời lưu riêng tệp ảnh đã phục hồi và tệp ảnh có hiệu ứng.
4. Bước 4 tìm ảnh bằng câu mô tả trong `src/search.py`:
   - Dùng chung không gian biểu diễn 512 chiều của mô hình `CLIP ViT-B/32`. Nhánh ảnh lấy từ `openai/clip-vit-base-patch32`, còn nhánh văn bản dùng `sentence-transformers/clip-ViT-B-32-multilingual-v1` là bộ mã hóa đa ngôn ngữ được chưng cất tri thức khớp vào không gian ảnh `CLIP` kèm tầng chiếu tuyến tính `2_Dense/model.safetensors` hạ từ 768 xuống 512 chiều.
   - Hỗ trợ truy vấn tiếng Việt và tiếng Anh, xếp hạng theo độ tương đồng `Cosine Similarity`. Mặc định ứng dụng lập chỉ mục trên ảnh đã phục hồi `restored` và cho phép chuyển sang ảnh có hiệu ứng `bokeh`.
   - Bắt ngoại lệ `ModelNotAvailableError` ở cả Bước 3 và Bước 4 để báo lỗi tiếng Việt rõ ràng trên trình duyệt khi thiếu tệp trọng số hoặc mất kết nối mạng ở lần tải đầu, đồng thời hỗ trợ xuất và khôi phục toàn bộ kho ảnh kèm tệp chỉ mục `archive/index.json` qua tệp nén `.zip`.

---

## 2. Yêu cầu môi trường và cài đặt

- Ngôn ngữ lập trình là Python từ bản 3.10 đến 3.12.
- Phần cứng chạy được trực tiếp trên bộ xử lý đa nhân thông thường hoặc tăng tốc bằng card đồ họa hỗ trợ `CUDA`.

```powershell
# 1. Tạo và kích hoạt môi trường ảo trên Windows
python -m venv .venv
.venv\Scripts\activate

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

Trên hệ điều hành macOS hoặc Linux, câu lệnh kích hoạt môi trường ảo là `source .venv/bin/activate`.

---

## 3. Hướng dẫn chạy cục bộ và lấy tệp trọng số mô hình

Tại thư mục gốc chứa tệp `app.py`, người dùng chạy lệnh:

```powershell
python app.py
```

Sau đó mở trình duyệt web tại địa chỉ `http://127.0.0.1:7860`.

### Cách lấy tệp trọng số mô hình học sâu

Người dùng không cần tải thủ công các tệp trọng số rời bên ngoài. Trong lần chạy đầu tiên của Bước 3 và Bước 4 khi máy có kết nối mạng, thư viện tự động tải ba mô hình từ Hugging Face và lưu vào bộ nhớ đệm cục bộ hoặc thư mục `hf_cache/`:

| Bước sử dụng | Định danh kho mô hình trên Hugging Face | Vai trò và dung lượng ước tính |
|:---:|---|---|
| Bước 3 | `depth-anything/Depth-Anything-V2-Small-hf` | Ước lượng bản đồ độ sâu tương đối, khoảng 98 MB |
| Bước 4 | `openai/clip-vit-base-patch32` | Nhánh mã hóa ảnh của `CLIP` xuất vector 512 chiều, khoảng 605 MB |
| Bước 4 | `sentence-transformers/clip-ViT-B-32-multilingual-v1` | Nhánh mã hóa văn bản đa ngôn ngữ kèm tầng `2_Dense/model.safetensors`, khoảng 540 MB |

Nếu máy chạy ngoại tuyến mà chưa có sẵn bộ nhớ đệm mô hình, giao diện web sẽ bắt ngoại lệ và hiện thông báo hướng dẫn người dùng kiểm tra lại kết nối mạng hoặc thư mục `hf_cache/`.

---

## 4. Cấu trúc thư mục dự án theo Mục 5 đề bài

```text
final_group_<ID>/
├── app.py                  # Giao diện web Gradio 4 tab và điều phối trạng thái gr.State
├── requirements.txt        # Danh sách thư viện Python phụ thuộc
├── README.md               # Hướng dẫn cài đặt, chạy cục bộ, trọng số và phân công nhóm
├── .gitignore              # Loại trừ bộ nhớ đệm, môi trường ảo, archive cục bộ và tệp tạm LaTeX
├── src/                    # Mã nguồn xử lý tách riêng theo từng bước
│   ├── __init__.py
│   ├── stitching.py        # Bước 1 gồm SIFT, RANSAC, ảnh chồng sau warp và Feather Blending
│   ├── restore.py          # Bước 2 gồm NLM, Wavelet BayesShrink, PSNR, SSIM và bản đồ sai khác
│   ├── depth.py            # Bước 3 gồm Depth Anything V2 Small, mặt nạ mềm, biên Canny và làm mờ nền
│   └── search.py           # Bước 4 gồm CLIP đa ngôn ngữ kèm 2_Dense, chỉ mục JSON và xuất nhập .zip
├── sample_data/            # Bộ 3 ảnh tự chụp cùng cảnh và tệp thuyết minh nguồn ảnh DATA_SOURCE.md
├── results/                # Hình phân tích 4 bước, ảnh chụp giao diện web và metrics_summary.json
│   └── ui_screenshots/     # 6 ảnh chụp màn hình giao diện thực tế cho lượt chạy chính và ca lỗi
├── report/                 # Báo cáo cuối kỳ LaTeX, kịch bản tái lập build_assets.py và main.pdf
│   ├── main.pdf            # Báo cáo hoàn chỉnh tối đa 10 trang nội dung chính, tài liệu tham khảo và phụ lục
│   ├── main.tex, content.tex, metadata.tex, config.tex, titlepage.tex
│   ├── build_assets.py     # Kịch bản chạy mã nguồn thật để sinh hình, bảng số liệu và đoạn mã trích dẫn
│   ├── images/             # Biểu trưng trường và ảnh chụp màn hình giao diện web
│   └── generated/          # Bảng, hình và đoạn mã tự động sinh cho báo cáo
├── demo/                   # Hướng dẫn chạy trình diễn cục bộ, kịch bản thao tác và nơi lưu video demo
├── archive/                # Thư mục tự sinh khi người dùng lưu cảnh và tệp chỉ mục index.json
└── hf_cache/               # Thư mục bộ nhớ đệm mô hình Hugging Face cục bộ tùy chọn
```

---

## 5. Bảng phân công đóng góp của nhóm 3 sinh viên

| Số thứ tự | Họ và tên | Mã số sinh viên | Nhiệm vụ phụ trách | Tỷ lệ đóng góp |
|:---:|-----------|:----:|--------------------|:-------------:|
| 1 | Nguyễn Hữu Nhất Vũ | `23200035` | Thiết kế và cài đặt Bước 1 gồm `SIFT`, `RANSAC`, ghép ảnh, xử lý trạng thái `REJECTED` cùng chế độ dự phòng, tích hợp kiểm thử và biên soạn báo cáo cuối kỳ. | 33,3% |
| 2 | Nguyễn Hữu Đức | `23200007` | Thiết kế và cài đặt Bước 2 gồm `NLM`, `Wavelet BayesShrink`, chỉ số `PSNR`, `SSIM` và Bước 3 gồm `Depth Anything V2`, mặt nạ mềm, hiệu ứng làm mờ hậu cảnh. | 33,3% |
| 3 | Trần Đăng Bảo | | Thiết kế và cài đặt Bước 4 gồm `CLIP` đa ngôn ngữ kèm tầng `2_Dense`, sao lưu tệp `.zip`, xây dựng giao diện `Gradio` 4 bước và chuẩn bị học liệu trình diễn. | 33,3% |

---

## 6. Tài liệu báo cáo, dữ liệu và trình diễn

- Báo cáo cuối kỳ dạng `PDF` đặt tại [report/main.pdf](report/main.pdf), gồm 2 chương gói gọn trong giới hạn tối đa 10 trang nội dung chính, phần tài liệu tham khảo và các Phụ lục A, B, C tính riêng.
- Tệp bài chiếu thuyết trình dạng `PDF` đặt tại `report/slides.pdf` khi đóng gói bài nộp theo Mục 5.3.
- Thuyết minh nguồn gốc dữ liệu mẫu đặt tại [sample_data/DATA_SOURCE.md](sample_data/DATA_SOURCE.md).
- Mô tả hình kết quả và số liệu thực nghiệm đặt tại [results/README.md](results/README.md).
- Hướng dẫn trình diễn và yêu cầu quay video cục bộ theo Mục 5.4 đặt tại [demo/README.md](demo/README.md).

---

## 7. Hạn chế quan sát được qua thực nghiệm

- Hiện tượng bóng đôi do thị sai ở Bước 1 xuất hiện trên đoạn dây điện tiền cảnh khi người chụp dịch chuyển vị trí máy ảnh giữa các lần bấm máy vì một ma trận `Homography` phẳng không bù được chênh lệch độ sâu cảnh ba chiều, đồng thời khung ảnh sau ghép còn giữ viền đen chéo ngoài vùng giao.
- Đánh đổi giữa độ mịn và chi tiết mảnh ở Bước 2 thể hiện khi nâng cường độ lọc lên `h = 15` làm các rãnh mạch gạch mảnh hơi mờ đi, còn thuật toán `NLM` chạy trên `CPU` tốn nhiều thời gian khi kích thước ảnh ghép lớn.
- Ước lượng độ sâu trên vật liệu trong suốt và phản xạ ở Bước 3 bị hụt nhẹ trên lớp vỏ thủy tinh của thân ấm và nền gạch bóng, tạo vết khuyết nhỏ ở mép mặt nạ mềm quanh thân ấm.
- Khoảng cách điểm tương đồng ở Bước 4 với câu tiếng Việt ngắn như truy vấn tách cà phê hẹp hơn câu tiếng Anh tương ứng do đặc thù rút gọn bằng chưng cất tri thức, và cách quét tuyến tính trên tệp `index.json` chỉ phù hợp với kho lưu trữ quy mô nhỏ đến vừa.
