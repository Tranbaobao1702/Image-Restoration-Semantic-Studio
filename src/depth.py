"""Bước 3: ước lượng độ sâu và làm mờ hậu cảnh."""
import cv2
import numpy as np
from PIL import Image

from src.models import load_depth_model


def estimate_depth(image):
    """Trả về bản đồ độ sâu tương đối từ 0 (xa nhất) đến 1 (gần nhất)."""
    depth = np.array(load_depth_model()(Image.fromarray(image))["depth"], dtype=np.float32)
    return (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)


def make_masks(depth, focus_threshold, softness):
    """Chọn vùng gần hơn ngưỡng, rồi làm mượt mép để có mặt nạ mềm."""
    hard_mask = (depth >= focus_threshold).astype(np.float32)
    soft_mask = cv2.GaussianBlur(hard_mask, (softness, softness), 0)
    return hard_mask, soft_mask


def draw_edges(image, hard_mask):
    """Vẽ biên của vùng lấy nét bằng màu xanh lá. Ảnh càng lớn thì nét càng dày."""
    edges = cv2.Canny((hard_mask * 255).astype(np.uint8), 50, 150)
    thickness = max(1, image.shape[1] // 400)
    edges = cv2.dilate(edges, np.ones((thickness, thickness), np.uint8))
    result = image.copy()
    result[edges > 0] = (0, 255, 0)
    return result


def blur_background(image, soft_mask, blur_size):
    """Giữ nét vùng được chọn và làm mờ phần còn lại."""
    blurred = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
    alpha = soft_mask[:, :, None]
    return (image * alpha + blurred * (1 - alpha)).round().astype(np.uint8)


def colorize_depth(depth):
    """Tô màu bản đồ độ sâu. Màu sáng là gần."""
    colored = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def apply_depth_effect(image, focus_threshold=0.4, blur_size=25, softness=31):
    """Chạy trọn Bước 3. blur_size và softness là kích thước nhân lọc nên phải là số lẻ."""
    depth = estimate_depth(image)
    hard_mask, soft_mask = make_masks(depth, focus_threshold, softness)
    return (
        colorize_depth(depth),
        (soft_mask * 255).astype(np.uint8),
        draw_edges(image, hard_mask),
        blur_background(image, soft_mask, blur_size),
    )
