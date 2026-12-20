# Nguồn gốc dữ liệu kiểm thử trong `sample_data/`

Thư mục này chứa bộ ảnh mẫu dùng cho lượt chạy kiểm thử chính của đồ án cuối kỳ môn Nhập môn xử lý ảnh và video.

## 1. Bộ ảnh tự chụp cho cảnh chính

| Tệp | Kích thước tính bằng điểm ảnh | Mô tả nội dung | Nguồn và giấy phép | Mục đích kiểm thử |
|---|:---:|---|---|---|
| `photo_6134256787222369303_y.jpg` | `720×1280` | Ấm siêu tốc thủy tinh 2.0L, ổ cắm điện, dây nguồn và balo đen trên nền gạch ở góc chụp thứ nhất. | Tự chụp bởi nhóm thực hiện | Ảnh tham chiếu cho Bước 1 đến Bước 4 |
| `photo_6134256787222369304_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L nhưng lệch góc chụp và có vùng chồng lấp với ảnh thứ nhất. | Tự chụp bởi nhóm thực hiện | Ghép ảnh ở Bước 1 đến Bước 4 và ca lỗi hai ảnh khác cảnh |
| `photo_6134256787222369305_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L với góc chụp mở rộng về phía phải và phía dưới. | Tự chụp bởi nhóm thực hiện | Lượt chạy hoàn chỉnh từ Bước 1 đến Bước 4 |

## 2. Ảnh nguồn mở bổ sung khi chạy kịch bản kiểm thử

Trong kịch bản sinh kết quả `report/build_assets.py`, nhóm nạp trực tiếp thêm hai ảnh chuẩn có sẵn trong thư viện `scikit-image` mà không cần lưu bản sao trùng lặp vào `sample_data/`:

| Định danh hàm nạp | Kích thước tính bằng điểm ảnh | Nguồn và giấy phép | Mục đích kiểm thử |
|---|:---:|---|---|
| `skimage.data.coffee()` | `600×400` | Thư viện `scikit-image`, giấy phép CC0 | Ca lỗi ghép hai ảnh khác cảnh trả về `REJECTED` và tìm kiếm nhiều cảnh |
| `skimage.data.chelsea()` | `451×300` | Thư viện `scikit-image`, giấy phép CC0 | Tìm kiếm ngữ nghĩa nhiều cảnh bằng tiếng Việt và tiếng Anh |
