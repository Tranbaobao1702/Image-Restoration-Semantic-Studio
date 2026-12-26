# Hướng dẫn trình diễn ứng dụng trong `demo/`

Thư mục này phục vụ phần trình diễn ứng dụng theo Mục 5.4 của đề bài đồ án cuối kỳ. Đề bài quy định nhóm cần gửi đường dẫn web công khai chạy trực tiếp, hoặc nộp ứng dụng web chạy cục bộ kèm tệp video quay quá trình hoạt động nếu việc triển khai trực tuyến gặp giới hạn tài nguyên.

## 1. Trạng thái trình diễn và yêu cầu trước khi nộp

- Đường dẫn web công khai hiện chưa triển khai.
- Tệp video quay quá trình chạy ứng dụng cục bộ là thành phần bắt buộc phải bổ sung vào `demo/demo_video.mp4` trước khi nén gói bài nộp `final_group_<ID>.zip`.

## 2. Khởi chạy ứng dụng trực tiếp trên máy cục bộ

Tại thư mục gốc chứa tệp `app.py`, người dùng kích hoạt môi trường ảo và chạy lệnh sau:

```powershell
.venv\Scripts\activate
python app.py
```

Sau khi ứng dụng khởi động, người dùng mở trình duyệt tại địa chỉ `http://127.0.0.1:7860`. Các mô hình học sâu đã tải ở lần chạy đầu sẽ được đọc lại từ bộ nhớ đệm cục bộ nên những lần chạy tiếp theo không cần tải lại.

## 3. Kịch bản quay video trình diễn từ 3 đến 5 phút

1. Bước 1 ghép 3 ảnh cùng cảnh đạt trạng thái `ACCEPTED` bằng cách tải 3 ảnh trong `input/stitching/`, bật tùy chọn cộng nhiễu Gaussian giả lập ở mức `sigma = 25`, rồi nhấn nút “1. Chạy căn chỉnh và ghép ảnh”.
2. Bước 2 phục hồi ảnh bằng cách chuyển sang Tab 2 và nhấn nút “2. Chạy khử nhiễu” để đối chiếu ảnh nhiễu toàn cảnh, ảnh khử nhiễu `NLM`, ảnh khử nhiễu `Wavelet BayesShrink`, vùng phóng to trung tâm, bản đồ sai khác cùng hai chỉ số `PSNR` và `SSIM`.
3. Bước 3 xử lý theo chiều sâu bằng cách chuyển sang Tab 3, kéo thanh cường độ làm mờ hậu cảnh từ `9` lên `25` rồi `61`, nhấn nút “3. Tạo hiệu ứng chiều sâu”, sau đó đặt tên cảnh và nhấn nút lưu vào kho tìm kiếm.
4. Bước 4 tìm ảnh bằng câu mô tả bằng cách chuyển sang Tab 4, nhập câu tiếng Anh “a figure of a man wearing a hat” để tìm lại cảnh tượng và câu tiếng Việt “bàn phím máy tính” để tìm ảnh bàn làm việc. Trước khi quay, tải `input/search/search.jpg` lên Tab 2, chạy Bước 2, Bước 3 và lưu vào kho, nhấn nút “4. Tìm kiếm cảnh”, rồi thực hiện xuất kho ra tệp `.zip` và khôi phục lại chỉ mục từ tệp `.zip` vừa xuất.
5. Kiểm tra các tình huống lỗi bắt buộc gồm:
   - Tải 2 ảnh `frame1_stitiching.jpg` và `frame2_stitching.jpg` trong `input/Error/` ở Tab 1 để minh họa trạng thái `REJECTED`, thông báo lý do và thao tác nhấn nút “Tiếp tục chỉ với ảnh tham chiếu”.
   - Để trống ô câu mô tả ở Tab 4 và nhấn nút tìm kiếm để minh họa thông báo cảnh báo đầu vào không hợp lệ.
