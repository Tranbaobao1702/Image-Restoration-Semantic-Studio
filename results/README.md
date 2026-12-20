# Kết quả minh họa trong `results/`

Toàn bộ tệp trong thư mục này được sinh trực tiếp từ mã nguồn ứng dụng tại `app.py` và `src/` trên bộ ảnh mẫu ở `sample_data/` thông qua kịch bản `report/build_assets.py`.

## 1. Hình phân tích từng bước xử lý

| Tệp | Nội dung chính | Kết quả ghi nhận |
|---|---|---|
| `step1_stitching.png` | Ba ảnh đầu vào, cặp điểm trước và sau lọc `RANSAC` của lượt ghép thứ hai, ảnh chồng sau biến đổi, mặt nạ vùng điểm ảnh hợp lệ và ảnh ghép `Feather Blending`. | Lượt 1 đạt `145/209` tương ứng `69,4%`, lượt 2 đạt `67/186` tương ứng `36,0%`, khung ảnh ghép đạt `1483×1576` điểm ảnh với trạng thái `ACCEPTED`. |
| `step2_denoising.png` | So sánh toàn cảnh ảnh nhiễu Gaussian ở `sigma = 25`, ảnh khử nhiễu `NLM` ở `h = 10`, ảnh `Wavelet BayesShrink` ở `h = 10`, vùng phóng to `256×256` và bản đồ sai khác. | Ảnh nhiễu đạt `20,87 dB`, phương pháp cơ sở `NLM` đạt `25,41 dB` với `SSIM 0,5431`, còn `Wavelet BayesShrink` đạt `31,10 dB` với `SSIM 0,6251`. |
| `step3_depth.png` | Bản đồ độ sâu tương đối từ `Depth Anything V2 Small` theo thang màu `Inferno`, mặt nạ mềm, biên đối tượng `Canny` và ảnh làm mờ hậu cảnh ở các mức nhân `9`, `25`, `51`. | Vùng hậu cảnh mờ dần rõ rệt khi tăng kích thước nhân lọc trong khi nhãn chữ và dây điện ở tiền cảnh giữ được độ nét. |
| `step4_search.png` | Kết quả xếp hạng tìm kiếm bằng tiếng Việt và tiếng Anh trên kho 3 cảnh gồm bộ ảnh tự chụp trong `sample_data/` và 2 ảnh nguồn mở CC0. | Cả 6 câu truy vấn đều xếp đúng cảnh mục tiêu ở vị trí đầu tiên. Chỉ mục mặc định `restored` đạt điểm tương đồng cao hơn chỉ mục `bokeh` từ `0,0015` đến `0,0266`. |
| `error_rejected.png` | Minh họa tình huống lỗi khi ghép hai ảnh khác cảnh gồm ảnh ấm siêu tốc và ảnh tách cà phê từ `scikit-image`. | Số điểm khớp hợp lệ chỉ đạt `7/44` tương ứng `15,9%`, thấp hơn ngưỡng `20%` nên trả về `REJECTED` và mở nút dùng ảnh tham chiếu. |
| `metrics_summary.json` | Tệp dữ liệu định dạng `JSON` lưu cấu hình phần cứng, chỉ số `PSNR`, `SSIM`, điểm `Cosine Similarity` và thời gian chạy từng bước. | Dùng để đối chiếu số liệu trực tiếp với các bảng trong báo cáo `report/main.pdf`. |

## 2. Ảnh chụp màn hình giao diện web trong `ui_screenshots/`

| Tệp | Nội dung giao diện |
|---|---|
| `ui_step1_accepted.png` | Giao diện Tab Bước 1 khi ghép thành công 3 ảnh cùng cảnh với trạng thái `ACCEPTED` và khung ảnh chồng sau biến đổi. |
| `ui_step1_rejected.png` | Giao diện Tab Bước 1 khi từ chối ghép 2 ảnh khác cảnh với trạng thái `REJECTED`, hộp cảnh báo và nút dùng ảnh tham chiếu. |
| `ui_step2_restore.png` | Giao diện Tab Bước 2 hiển thị 3 khung ảnh toàn cảnh, vùng phóng to trung tâm, bản đồ sai khác và hộp chỉ số `PSNR`, `SSIM` đồng bộ tọa độ. |
| `ui_step3_depth.png` | Giao diện Tab Bước 3 hiển thị bản đồ độ sâu tương đối, mặt nạ mềm, biên đối tượng và ảnh làm mờ hậu cảnh. |
| `ui_step4_search.png` | Giao diện Tab Bước 4 khi tìm kiếm cảnh đã lưu bằng câu mô tả tiếng Việt. |
| `ui_step4_empty_error.png` | Giao diện Tab Bước 4 khi hiện cảnh báo lỗi do người dùng gửi câu truy vấn trống. |
