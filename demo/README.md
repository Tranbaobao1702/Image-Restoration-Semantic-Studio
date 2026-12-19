# Demo ứng dụng (`demo/`)

Thư mục này dành cho phần trình diễn ứng dụng theo **Mục 5.4** của đồ án cuối kỳ (*"Đường dẫn dùng thử công khai hoặc demo chạy trực tiếp trên máy; nhóm có thể chuẩn bị thêm video quay ngắn để dự phòng"*).

## 1. Chạy demo trực tiếp trên máy cục bộ

Tại thư mục gốc dự án (`d:\CV_finalterm\`):

```powershell
.venv\Scripts\activate
python app.py
```

Sau đó mở trình duyệt tại **`http://127.0.0.1:7860`**.

- Các mô hình pretrained đã được tải sẵn trong `hf_cache/` ở thư mục gốc nên có thể trình diễn mượt khi chạy cục bộ (không phải chờ tải lại).
- Đường dẫn dùng thử công khai *(tùy chọn, điền nếu có)*: `[Chưa triển khai link công khai — chạy demo trực tiếp trên máy cục bộ]`
- Video quay dự phòng *(tùy chọn)*: đặt tệp video ngắn tại `demo/demo_video.mp4` nếu cần dự phòng khi thuyết trình.

## 2. Kịch bản trình diễn nhanh (3–5 phút)

1. **Bước 1 — Ghép 3 ảnh cùng cảnh (`ACCEPTED`):** Tải 3 ảnh trong `../sample_data/` (`photo_6134256787222369303_y.jpg`, `...304_y.jpg`, `...305_y.jpg`), tùy chọn bật *Chế độ Demo* thêm nhiễu Gaussian ($\sigma = 25$), nhấn **1. Chạy Căn chỉnh & Ghép ảnh**.
2. **Bước 2 — Phục hồi ảnh:** Chuyển sang Tab 2, nhấn **2. Chạy Khử nhiễu** để so sánh Baseline (Non-Local Means) và Wavelet BayesShrink qua khung Zoom-in.
3. **Bước 3 — Xử lý theo chiều sâu:** Chuyển sang Tab 3, thử kéo thanh *Cường độ làm mờ hậu cảnh* (ví dụ từ `9` lên `51`), nhấn **3. Tạo hiệu ứng chiều sâu**, sau đó đặt tên và lưu vào kho.
4. **Bước 4 — Tìm ảnh song ngữ & xuất/nhập `.zip`:** Chuyển sang Tab 4, nhập truy vấn Tiếng Việt (ví dụ: `"ấm đun nước thủy tinh trên nền gạch"`) hoặc Tiếng Anh (`"glass electric kettle on tiled floor"`), nhấn **4. Tìm kiếm cảnh**; minh họa xuất/khôi phục chỉ mục `.zip`.
5. **Tình huống lỗi bắt buộc:**
   - **2 ảnh khác cảnh (`REJECTED` + Fallback):** Tải 1 ảnh ấm trong `../sample_data/` kèm 1 ảnh khác cảnh bất kỳ (ví dụ ảnh tách cà phê), cho thấy thông báo `REJECTED` và nút **Tiếp tục chỉ với ảnh tham chiếu**.
   - **Truy vấn trống:** Xóa trắng ô tìm kiếm ở Tab 4 và nhấn **4. Tìm kiếm cảnh** để thấy cảnh báo lỗi.
