# Kết quả minh họa trong `results/`

Các hình trong `figures/` và tệp `metrics_summary.json` được sinh trực tiếp từ mã nguồn ứng dụng tại `app.py` và `src/` trên các ảnh ở `input/` thông qua kịch bản `tools/build_assets.py`.

## 1. Hình từng bước xử lý trong `figures/`

| Tệp | Nội dung chính | Kết quả ghi nhận |
|---|---|---|
| `step1_input_*.jpg`, `step1_matches_*.jpg` | Ba ảnh tượng đầu vào, cặp điểm trước và sau khi lọc ở lượt ghép thứ hai. | Lượt 1 giữ `275/577` cặp, lượt 2 giữ `293/650` cặp. |
| `step1_warped_*.jpg`, `step1_overlay.jpg`, `step1_valid_mask.jpg` | Hai ảnh trên khung chung, ảnh chồng và vùng điểm ảnh hợp lệ. | Khung chung `4967×2402` điểm ảnh. |
| `step1_blended.jpg`, `step1_stitched.jpg` | Ảnh ghép trước và sau khi cắt viền trống. | Còn `4902×1774` điểm ảnh sau khi cắt. |
| `step2_clean.jpg`, `step2_noisy.jpg`, `step2_nlm.jpg`, `step2_wavelet.jpg` | `origin.jpg`, ảnh này sau khi cộng nhiễu Gaussian mức 25 và hai kết quả. | PSNR lần lượt là `21,62`, `27,07` và `28,63 dB` với ảnh nhiễu, NLM và Wavelet. |
| `step2_*_zoom.jpg`, `step2_difference_*.jpg` | Vùng giữa phóng to và ảnh sai khác so với ảnh sạch. | SSIM là `0,2416`, `0,5825` và `0,6370`. |
| `step3_*.jpg` | Ảnh `dof.jpg` đã phục hồi, bản đồ độ sâu, mặt nạ cứng, mặt nạ mềm, biên đối tượng, ảnh có hiệu ứng và hai hình phóng to ở cường độ 9 và 61. | Ngưỡng lấy nét `0,40`. |
| `step4_desk.jpg`, `step4_statue.jpg` | Cảnh bàn làm việc và cảnh tượng. Hai cảnh còn lại là `step2_wavelet.jpg` và `step3_input.jpg`. | Câu "bàn phím máy tính" đưa cảnh bàn làm việc lên đầu. |
| `run_blur_9.jpg`, `run_blur_61.jpg` | Hậu cảnh của ảnh tượng trong lượt chạy hoàn chỉnh. | Cường độ làm mờ `9` và `61`. |
| `error_stitch_*.jpg` | Hai ảnh khác cảnh, cùng chụp chuột máy tính. | Chỉ giữ được `5/77` cặp nên ứng dụng từ chối ghép. |
| `error_noise_*.jpg` | `origin.jpg`, `noise.jpg`, hai kết quả lọc và vùng phóng to ở mặt bên tòa nhà. | PSNR là `29,34`, `29,46` và `29,39 dB` với ảnh nhiễu, NLM và Wavelet. |
| `error_depth_*.jpg` | Tấm bảng chữ cái phẳng. | Mặt nạ chọn `86%` ảnh và cắt ngang tấm bảng. |
| `metrics_summary.json` | Các con số trong báo cáo. | Dùng để đối chiếu với `report/main.pdf`. |

## 2. Ảnh chụp màn hình giao diện web trong `ui_screenshots/`

| Tệp | Nội dung giao diện |
|---|---|
| `ui_run_step1.png` | Bước 1 của lượt chạy hoàn chỉnh, ghép ba ảnh tượng và cộng nhiễu mức 25. |
| `ui_run_step2.png` | Bước 2, khử nhiễu ảnh ghép và hiện `PSNR`, `SSIM`. |
| `ui_run_step3_blur9.png`, `ui_run_step3_blur61.png` | Bước 3 trên ảnh đã phục hồi với cường độ làm mờ 9 và 61. |
| `ui_run_step4.png`, `ui_run_step4_keyboard.png` | Bước 4, tìm lại cảnh tượng và tìm "bàn phím máy tính". |
| `ui_step2_upload.png` | Tab 2 khi tải thẳng `noise.jpg` và `origin.jpg`. |
| `ui_step4_backup.png` | Tab 4 khi xuất kho ảnh ra tệp `.zip`. |
| `ui_error_step1.png`, `ui_error_step1_fallback.png` | Từ chối ghép hai ảnh khác cảnh, rồi tiếp tục chỉ với ảnh tham chiếu. |
| `ui_error_step3.png` | Bước 3 với ảnh chụp một mặt phẳng. |
| `ui_error_step4.png` | Tìm "con chó" khi kho không có vật này. |
| `ui_error_empty.png` | Cảnh báo khi để trống câu mô tả. |
