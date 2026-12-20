# Kết quả minh họa (`results/`)

Toàn bộ tệp trong thư mục này được sinh trực tiếp từ mã nguồn ứng dụng (`app.py`, `src/*.py`) trên bộ ảnh mẫu tại [`../sample_data/`](../sample_data/DATA_SOURCE.md) thông qua kịch bản [`../report/build_assets.py`](../report/build_assets.py).

## 1. Hình phân tích từng bước xử lý

| Tệp | Nội dung chính | Chỉ số ghi nhận |
|---|---|---|
| `step1_stitching.png` | Ba ảnh đầu vào, cặp điểm trước và sau lọc RANSAC của lượt ghép 1, ảnh warp cùng mặt nạ hợp lệ của lượt ghép 2 và ảnh ghép Feather Blending. | Cặp 1 đạt `148/209` (`70,8%`), cặp 2 đạt `69/173` (`39,9%`), khung ảnh `1510×1754` px (`ACCEPTED`). |
| `step2_denoising.png` | So sánh ảnh nhiễu Gaussian ($\sigma=25$), NLM ($h=10$), Wavelet BayesShrink ($h=10$), vùng phóng to 256×256 và bản đồ sai khác. | Ảnh nhiễu đạt `20,96 dB`, NLM đạt `25,39 dB` (`SSIM 0,5237`), Wavelet BayesShrink đạt `30,82 dB` (`SSIM 0,5806`). |
| `step3_depth.png` | Bản đồ độ sâu Depth Anything V2 Small (Inferno), mặt nạ mềm, biên Canny và hiệu ứng Bokeh tại `k = 9, 25, 51`. | Hậu cảnh mờ dần theo cường độ trong khi chi tiết tiền cảnh giữ độ nét. |
| `step4_search.png` | Xếp hạng tìm kiếm tiếng Việt và tiếng Anh trên kho 3 cảnh (`sample_data/` và 2 ảnh nguồn mở CC0). | Cả 6 truy vấn đều xếp đúng cảnh mục tiêu ở hạng 1. Ảnh `restored` cho điểm cao hơn ảnh `bokeh` từ `0,0014` đến `0,0148`. |
| `error_rejected.png` | Minh họa ca lỗi 2 ảnh khác cảnh (ấm siêu tốc và tách cà phê `skimage`). | Chỉ đạt `7/44` inliers (`15,9% < 20%`), trả về `REJECTED` kèm nhánh dự phòng. |
| `metrics_summary.json` | Bản JSON ghi thông số phần cứng, PSNR, SSIM, Cosine Similarity và thời gian đo. | Dùng đối chiếu trực tiếp với báo cáo [`../report/main.pdf`](../report/main.pdf). |

## 2. Ảnh chụp màn hình giao diện Gradio (`ui_screenshots/`)

| Tệp | Màn hình |
|---|---|
| `ui_step1_accepted.png` | Tab Bước 1 ghép thành công 3 ảnh cùng cảnh (`ACCEPTED`). |
| `ui_step1_rejected.png` | Tab Bước 1 từ chối ghép 2 ảnh khác cảnh (`REJECTED`, cảnh báo và nút dự phòng). |
| `ui_step2_restore.png` | Tab Bước 2 khử nhiễu, khung phóng to, bản đồ sai khác và hộp chỉ số PSNR/SSIM. |
| `ui_step3_depth.png` | Tab Bước 3 ước lượng độ sâu, mặt nạ mềm, biên đối tượng và ảnh Bokeh. |
| `ui_step4_search.png` | Tab Bước 4 tìm kiếm cảnh đã lưu bằng câu mô tả tiếng Việt. |
| `ui_step4_empty_error.png` | Tab Bước 4 báo lỗi cảnh báo khi gửi truy vấn trống. |
