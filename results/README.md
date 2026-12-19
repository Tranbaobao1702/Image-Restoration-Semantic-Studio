# Kết quả minh họa (`results/`)

Toàn bộ tệp trong thư mục này được sinh trực tiếp từ mã nguồn ứng dụng (`app.py`, `src/*.py`) trên bộ dữ liệu mẫu tại [`../sample_data/`](../sample_data/DATA_SOURCE.md) bởi kịch bản [`../report/build_assets.py`](../report/build_assets.py).

## 1. Hình phân tích từng bước xử lý

| Tệp | Nội dung chính | Chỉ số nổi bật |
|---|---|---|
| `step1_stitching.png` | Ba ảnh đầu vào, cặp điểm trước/sau lọc RANSAC, warp, valid mask và ảnh ghép Feather Blending. | Cặp 1: `148/209` (`70,8%`), Cặp 2: `69/173` (`39,9%`), Canvas `1510×1754` px (`ACCEPTED`) |
| `step2_denoising.png` | So sánh ảnh nhiễu Gaussian ($\sigma=25$), Baseline NLM ($h=10$), Wavelet BayesShrink ($h=10$), Zoom-in $256\times 256$ và Heatmap sai khác. | Nhiễu `20,96 dB` → NLM `25,39 dB` (`0,5237`) → **Wavelet `30,82 dB` (`0,5806`)** |
| `step3_depth.png` | Bản đồ độ sâu Depth Anything V2 Small (Inferno), Soft Mask, biên Canny và Bokeh ở $k = 9, 25, 51$. | Tách chủ thể theo chiều sâu mềm, điều chỉnh cường độ mờ trực tiếp |
| `step4_search.png` | Xếp hạng tìm kiếm song ngữ Việt–Anh trên kho 3 cảnh (`sample_data/` + 2 ảnh mở rộng CC0). | **Top-1: `6/6`**; ảnh `restored` mặc định luôn cao điểm hơn `bokeh` |
| `error_rejected.png` | Minh họa ca lỗi 2 ảnh khác cảnh (ấm siêu tốc vs tách cà phê `skimage`). | `7/44` inliers (`15,9% < 20%`) → `REJECTED` + Fallback |
| `metrics_summary.json` | Bản JSON ghi đầy đủ thông số phần cứng, PSNR/SSIM, Cosine Similarity và thời gian đo. | Dùng đối chiếu trực tiếp với báo cáo [`../report/main.pdf`](../report/main.pdf) |

## 2. Ảnh chụp màn hình giao diện Gradio (`ui_screenshots/`)

| Tệp | Màn hình |
|---|---|
| `ui_step1_accepted.png` | Tab Bước 1 ghép thành công 3 ảnh cùng cảnh (`ACCEPTED`). |
| `ui_step1_rejected.png` | Tab Bước 1 từ chối ghép 2 ảnh khác cảnh (`REJECTED` + cảnh báo + nút Fallback). |
| `ui_step2_restore.png` | Tab Bước 2 khử nhiễu, Zoom-in, Heatmap và hộp chỉ số PSNR/SSIM. |
| `ui_step3_depth.png` | Tab Bước 3 ước lượng độ sâu, Soft Mask, biên đối tượng và Bokeh. |
| `ui_step4_search.png` | Tab Bước 4 tìm kiếm cảnh đã lưu bằng câu mô tả Tiếng Việt. |
| `ui_step4_empty_error.png` | Tab Bước 4 báo lỗi cảnh báo khi gửi truy vấn trống. |
