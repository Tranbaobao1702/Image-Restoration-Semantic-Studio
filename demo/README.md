# Demo ứng dụng (`demo/`)

Thư mục này phục vụ phần trình diễn ứng dụng theo **Mục 5.4** của đề bài đồ án cuối kỳ (*"Gửi link web công khai chạy trực tiếp. Nếu hosting hoặc quota cản trở việc truy cập, nộp ứng dụng web chạy local kèm video."*).

## 1. Trạng thái trình diễn và yêu cầu bắt buộc

- **Đường dẫn web công khai:** chưa triển khai.
- **Video quay chạy ứng dụng cục bộ (bắt buộc khi không có đường dẫn công khai):** cần quay video ngắn minh họa đủ lượt chạy 4 bước cùng các tình huống lỗi và lưu tại `demo/demo_video.mp4` trước khi đóng gói nộp bài `final_group_<ID>.zip`.

## 2. Chạy ứng dụng trực tiếp trên máy cục bộ

Tại thư mục gốc của dự án (chứa tệp `app.py`), chạy các lệnh sau:

```powershell
.venv\Scripts\activate
python app.py
```

Sau khi khởi động, mở trình duyệt tại `http://127.0.0.1:7860`. Các mô hình pretrained đã lưu đệm sẵn trong thư mục `hf_cache/` ở thư mục gốc nên không cần tải lại trong những lần chạy sau.

## 3. Kịch bản quay video và trình diễn (3 đến 5 phút)

1. **Bước 1 (Ghép 3 ảnh cùng cảnh, `ACCEPTED`):** Tải 3 ảnh trong `../sample_data/` (`photo_6134256787222369303_y.jpg`, `...304_y.jpg`, `...305_y.jpg`), có thể bật chế độ Demo thêm nhiễu Gaussian ($\sigma = 25$), rồi nhấn nút **1. Chạy Căn chỉnh & Ghép ảnh**.
2. **Bước 2 (Phục hồi ảnh):** Chuyển sang Tab 2 và nhấn **2. Chạy Khử nhiễu** để đối chiếu NLM với Wavelet BayesShrink qua khung phóng to chi tiết.
3. **Bước 3 (Xử lý theo chiều sâu):** Chuyển sang Tab 3, thử thay đổi thanh cường độ làm mờ hậu cảnh (ví dụ từ `9` lên `51`), nhấn **3. Tạo hiệu ứng chiều sâu**, sau đó đặt tên và lưu vào kho tìm kiếm.
4. **Bước 4 (Tìm ảnh bằng câu mô tả và xuất/nhập tệp `.zip`):** Chuyển sang Tab 4, nhập câu truy vấn tiếng Việt (ví dụ `"ấm đun nước thủy tinh trên nền gạch"`) và tiếng Anh (`"glass electric kettle on tiled floor"`), nhấn **4. Tìm kiếm cảnh**. Tiếp theo minh họa xuất kho ra tệp `.zip` và khôi phục lại chỉ mục từ tệp `.zip`.
5. **Các tình huống lỗi bắt buộc:**
   - **Hai ảnh khác cảnh (`REJECTED` và nút dự phòng):** Tải 1 ảnh ấm trong `../sample_data/` kèm 1 ảnh khác cảnh (ví dụ ảnh tách cà phê), cho thấy trạng thái `REJECTED`, cảnh báo lỗi và nút **Tiếp tục chỉ với ảnh tham chiếu (Khi bị Rejected)**.
   - **Truy vấn trống:** Xóa trắng ô nhập câu mô tả ở Tab 4 và nhấn **4. Tìm kiếm cảnh** để minh họa thông báo cảnh báo.
