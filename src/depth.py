import cv2
import torch
import numpy as np
from PIL import Image
from transformers import pipeline

_depth_pipe = None

def get_depth_pipeline():
    global _depth_pipe
    if _depth_pipe is None:
        device = 0 if torch.cuda.is_available() else -1
        _depth_pipe = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=device
        )
    return _depth_pipe

def apply_depth_effect(restored_bgr, focus_thresh=0.5, blur_intensity=25, softness=31):
    pipe = get_depth_pipeline()
    img_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 1. Ước lượng độ sâu tương đối
    result = pipe(pil_img)
    depth_raw = np.array(result["depth"], dtype=np.float32)
    depth_norm = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)

    # Heatmap bản đồ độ sâu
    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    # 2. Tạo vùng chọn mềm (Soft Mask) với mép chuyển mờ dần
    hard_mask = (depth_norm >= focus_thresh).astype(np.float32)
    k_soft = int(softness) if int(softness) % 2 == 1 else int(softness) + 1
    k_soft = max(3, k_soft)
    soft_mask = cv2.GaussianBlur(hard_mask, (k_soft, k_soft), 0)

    mask_vis = (soft_mask * 255).astype(np.uint8)

    # Tìm biên đối tượng (Contour) để hiển thị minh họa
    edges = cv2.Canny((hard_mask * 255).astype(np.uint8), 50, 150)
    edge_vis = restored_bgr.copy()
    edge_vis[edges > 0] = [0, 255, 0]

    # 3. Áp hiệu ứng làm mờ hậu cảnh theo cường độ
    k_blur = int(blur_intensity) if int(blur_intensity) % 2 == 1 else int(blur_intensity) + 1
    if k_blur <= 1:
        bokeh_bgr = restored_bgr.copy()
    else:
        blurred_bg = cv2.GaussianBlur(restored_bgr, (k_blur, k_blur), 0)
        alpha = soft_mask[:, :, None]
        bokeh_bgr = (restored_bgr * alpha + blurred_bg * (1.0 - alpha)).astype(np.uint8)

    return depth_vis, mask_vis, edge_vis, bokeh_bgr