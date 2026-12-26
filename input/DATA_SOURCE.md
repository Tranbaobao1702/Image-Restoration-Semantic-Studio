# Nguồn gốc ảnh trong `input/`

Ảnh trong báo cáo nằm ở mục 2. Bộ `sample/` là ba ảnh nhỏ cùng cảnh để thử nhanh ứng dụng.

## 1. Bộ ảnh nhỏ trong `sample/`

| Tệp | Kích thước tính bằng điểm ảnh | Mô tả nội dung | Nguồn và giấy phép | Mục đích kiểm thử |
|---|:---:|---|---|---|
| `photo_6134256787222369303_y.jpg` | `720×1280` | Ấm siêu tốc thủy tinh 2.0L, ổ cắm điện, dây nguồn và balo đen trên nền gạch ở góc chụp thứ nhất. | Tự chụp bởi nhóm thực hiện | Ảnh tham chiếu cho Bước 1 đến Bước 4 |
| `photo_6134256787222369304_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L nhưng lệch góc chụp và có vùng chồng lấp với ảnh thứ nhất. | Tự chụp bởi nhóm thực hiện | Ghép ảnh ở Bước 1 đến Bước 4 và ca lỗi hai ảnh khác cảnh |
| `photo_6134256787222369305_y.jpg` | `720×1280` | Cùng cảnh ấm siêu tốc 2.0L với góc chụp mở rộng về phía phải và phía dưới. | Tự chụp bởi nhóm thực hiện | Lượt chạy hoàn chỉnh từ Bước 1 đến Bước 4 |

## 2. Ảnh dùng trong báo cáo

Nhóm cần điền nguồn của từng ảnh trước khi nộp.

| Tệp | Kích thước tính bằng điểm ảnh | Nội dung | Nguồn | Dùng ở |
|---|:---:|---|---|---|
| `stitching/anh1.jpg` | `2560×1920` | Bức tượng nhân vật, góc chụp thứ nhất | Chưa điền | Bước 1, ảnh tham chiếu |
| `stitching/anh2.jpg` | `2560×1920` | Cùng bức tượng, góc chụp thứ hai | Chưa điền | Bước 1 |
| `stitching/anh3.jpg` | `2560×1920` | Cùng bức tượng, góc chụp thứ ba | Chưa điền | Bước 1 |
| `restore/origin.jpg` | `4350×2718` | Tòa nhà sáng đèn ban đêm | Chưa điền | Bước 2, ảnh sạch để cộng nhiễu |
| `restore/noise.jpg` | `4350×2718` | Cùng tòa nhà, có nhiễu dạng đốm lớn | Chưa điền | Hạn chế của Bước 2 |
| `dof/dof.jpg` | `2560×1920` | Mô hình nhân vật trước căn bếp | Chưa điền | Bước 3 |
| `search/search.jpg` | `2560×1920` | Bàn làm việc có bàn phím | Chưa điền | Bước 4 |
| `Error/frame1_stitiching.jpg` | `2560×1920` | Chuột máy tính ở chỗ thứ nhất | Chưa điền | Lỗi ghép hai ảnh khác cảnh |
| `Error/frame2_stitching.jpg` | `2560×1920` | Chuột máy tính ở chỗ thứ hai | Chưa điền | Lỗi ghép hai ảnh khác cảnh |
| `Error/dof_error.jpg` | `1920×2560` | Tấm bảng chữ cái phẳng | Chưa điền | Lỗi tạo hiệu ứng trên mặt phẳng |
| `Error/search_without_obj.jpg` | `2560×1920` | Trùng với `search/search.jpg` | Chưa điền | Tìm vật không có trong ảnh |
