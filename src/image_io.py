"""Đọc và ghi ảnh. Mọi ảnh trong ứng dụng đều ở hệ màu RGB."""
import cv2
import numpy as np


def read_image(path):
    """Đọc ảnh RGB, trả về None nếu tệp không phải ảnh.

    cv2.imread không mở được đường dẫn có dấu tiếng Việt trên Windows,
    nên hàm đọc byte bằng NumPy rồi mới giải mã.
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path, image):
    """Ghi ảnh RGB ra tệp PNG."""
    _, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    data.tofile(path)
