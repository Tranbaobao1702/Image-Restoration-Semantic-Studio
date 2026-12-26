"""Nạp các mô hình học sâu có sẵn từ Hugging Face.

Mỗi hàm chỉ nạp mô hình ở lần gọi đầu tiên, các lần sau dùng lại bản đã nạp.
"""
from functools import lru_cache

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    CLIPImageProcessor,
    CLIPVisionModelWithProjection,
    pipeline,
)

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
CLIP_IMAGE_MODEL = "openai/clip-vit-base-patch32"
CLIP_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


class ModelNotAvailableError(RuntimeError):
    """Thiếu trọng số mô hình và không tải được từ Hugging Face."""

    def __init__(self, model_name):
        super().__init__(
            f"Thiếu mô hình '{model_name}' và không tải được trọng số. "
            "Vui lòng kiểm tra kết nối mạng ở lần chạy đầu hoặc thư mục hf_cache/."
        )


@lru_cache(maxsize=1)
def load_depth_model():
    """Bước 3: mô hình ước lượng độ sâu từ một ảnh."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return pipeline("depth-estimation", model=DEPTH_MODEL, device=device)
    except Exception as error:
        raise ModelNotAvailableError(DEPTH_MODEL) from error


@lru_cache(maxsize=1)
def load_clip_image_model():
    """Bước 4: nhánh ảnh của CLIP."""
    try:
        model = CLIPVisionModelWithProjection.from_pretrained(CLIP_IMAGE_MODEL)
        processor = CLIPImageProcessor.from_pretrained(CLIP_IMAGE_MODEL)
    except Exception as error:
        raise ModelNotAvailableError(CLIP_IMAGE_MODEL) from error
    return model, processor


@lru_cache(maxsize=1)
def load_clip_text_model():
    """Bước 4: nhánh văn bản đa ngôn ngữ và ma trận chiếu từ 768 xuống 512 chiều."""
    try:
        model = AutoModel.from_pretrained(CLIP_TEXT_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(CLIP_TEXT_MODEL)
        projection_file = hf_hub_download(CLIP_TEXT_MODEL, "2_Dense/model.safetensors")
    except Exception as error:
        raise ModelNotAvailableError(CLIP_TEXT_MODEL) from error
    projection = load_file(projection_file)["linear.weight"]
    return model, tokenizer, projection
