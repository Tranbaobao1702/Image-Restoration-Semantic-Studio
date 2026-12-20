import os
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import AutoConfig, pipeline

_depth_pipe = None


class ModelNotAvailableError(RuntimeError):
    """Ngoại lệ khi thiếu tệp trọng số mô hình hoặc không thể tải mô hình."""


def get_depth_pipeline():
    global _depth_pipe
    if _depth_pipe is None:
        model_id = os.environ.get("DEPTH_MODEL_ID", "depth-anything/Depth-Anything-V2-Small-hf")
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        try:
            if local_only:
                AutoConfig.from_pretrained(model_id, local_files_only=True)
            device = 0 if torch.cuda.is_available() else -1
            _depth_pipe = pipeline(
                task="depth-estimation",
                model=model_id,
                device=device,
            )
        except Exception as exc:
            _depth_pipe = None
            raise ModelNotAvailableError(
                f"Thiếu mô hình ước lượng độ sâu '{model_id}' hoặc không thể kết nối tải trọng số. "
                "Vui lòng kiểm tra kết nối mạng ở lần chạy đầu hoặc thư mục lưu đệm hf_cache/."
            ) from exc
    return _depth_pipe


def apply_depth_effect(restored_bgr, focus_thresh=0.5, blur_intensity=25, softness=31):
    pipe = get_depth_pipeline()
    img_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 1. Ước lượng bản đồ độ sâu tương đối
    result = pipe(pil_img)
    depth_raw = np.array(result["depth"], dtype=np.float32)
    depth_norm = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)

    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    # 2. Tạo mặt nạ mềm với mép chuyển mờ dần
    hard_mask = (depth_norm >= focus_thresh).astype(np.float32)
    k_soft = int(softness) if int(softness) % 2 == 1 else int(softness) + 1
    k_soft = max(3, k_soft)
    soft_mask = cv2.GaussianBlur(hard_mask, (k_soft, k_soft), 0)

    mask_vis = (soft_mask * 255).astype(np.uint8)

    # Trích biên đối tượng từ mặt nạ nhị phân để minh họa vùng lấy nét
    edges = cv2.Canny((hard_mask * 255).astype(np.uint8), 50, 150)
    edge_vis = restored_bgr.copy()
    edge_vis[edges > 0] = [0, 255, 0]

    # 3. Làm mờ hậu cảnh theo cường độ đã chọn
    k_blur = int(blur_intensity) if int(blur_intensity) % 2 == 1 else int(blur_intensity) + 1
    if k_blur <= 1:
        bokeh_bgr = restored_bgr.copy()
    else:
        blurred_bg = cv2.GaussianBlur(restored_bgr, (k_blur, k_blur), 0)
        alpha = soft_mask[:, :, None]
        bokeh_bgr = (restored_bgr * alpha + blurred_bg * (1.0 - alpha)).astype(np.uint8)

    return depth_vis, mask_vis, edge_vis, bokeh_bgr
