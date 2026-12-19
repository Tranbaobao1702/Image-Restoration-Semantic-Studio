# Nguồn gốc dữ liệu kiểm thử (`sample_data/`)

Thư mục này chứa bộ ảnh mẫu dùng cho lượt chạy kiểm thử chính của đồ án cuối kỳ **Intelligent Media Restoration & Semantic Archiving Studio**.

## 1. Bộ ảnh tự chụp trong thư mục này (Cảnh chính)

| Tệp | Kích thước | Mô tả nội dung | Nguồn / Giấy phép | Mục đích |
|---|:---:|---|---|---|
| `photo_6134256787222369303_y.jpg` | `720×1280` | Ấm siêu tốc thủy tinh 2.0L, ổ cắm điện, dây nguồn và balo đen trên nền gạch (góc chụp 1). | Tự chụp bởi nhóm thực hiện | Bước 1–4 (ảnh tham chiếu) |
| `photo_6134256787222369304_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L, lệch góc chụp có vùng chồng lấp với ảnh 1. | Tự chụp bởi nhóm thực hiện | Bước 1–4 & ca lỗi ghép 2 ảnh khác cảnh |
| `photo_6134256787222369305_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L, lệch góc chụp mở rộng về phía phải/dưới. | Tự chụp bởi nhóm thực hiện | Bước 1–4 |

## 2. Ảnh chuẩn mã nguồn mở bổ sung khi chạy kịch bản kiểm thử

Trong kịch bản sinh kết quả [`report/build_assets.py`](../report/build_assets.py), nhóm nạp trực tiếp thêm hai ảnh chuẩn offline từ thư viện `scikit-image` (không cần lưu bản sao trùng lặp vào `sample_data/`):

| Định danh | Kích thước | Nguồn / Giấy phép | Mục đích kiểm thử |
|---|:---:|---|---|
| `skimage.data.coffee()` | `600×400` | `scikit-image` (CC0 / Public Domain) | Ca lỗi 2 ảnh khác cảnh (`REJECTED`) và xếp hạng tìm kiếm đa cảnh |
| `skimage.data.chelsea()` | `451×300` | `scikit-image` (CC0 / Public Domain) | Xếp hạng tìm kiếm ngữ nghĩa đa cảnh (Tiếng Việt / Tiếng Anh) |
