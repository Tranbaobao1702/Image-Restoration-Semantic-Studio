import os
import json
import uuid
import shutil
import zipfile
import cv2
import torch
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import CLIPProcessor, CLIPModel, AutoTokenizer, AutoModel

_clip_img_model = None
_clip_img_proc = None
_clip_txt_model = None
_clip_txt_tok = None
_clip_txt_proj_w = None
_clip_txt_proj_b = None

def load_search_models():
    global _clip_img_model, _clip_img_proc, _clip_txt_model, _clip_txt_tok, _clip_txt_proj_w, _clip_txt_proj_b
    if _clip_img_model is None:
        _clip_img_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_img_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        txt_repo = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
        _clip_txt_model = AutoModel.from_pretrained(txt_repo)
        _clip_txt_tok = AutoTokenizer.from_pretrained(txt_repo)
        # Nạp tầng chiếu tuyến tính 2_Dense (768 -> 512) để khớp không gian CLIP ViT-B/32
        proj_path = hf_hub_download(repo_id=txt_repo, filename="2_Dense/model.safetensors")
        proj_tensors = load_file(proj_path)
        _clip_txt_proj_w = proj_tensors["linear.weight"]
        _clip_txt_proj_b = proj_tensors.get("linear.bias", None)

def encode_image(img_bgr):
    load_search_models()
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inputs = _clip_img_proc(images=Image.fromarray(img_rgb), return_tensors="pt")
    with torch.no_grad():
        emb = _clip_img_model.get_image_features(**inputs)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy().tolist()

def encode_text(query):
    load_search_models()
    inputs = _clip_txt_tok([query], padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = _clip_txt_model(**inputs)
        # Mean pooling (768-d) rồi chiếu tuyến tính qua tầng 2_Dense (768 -> 512)
        mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        emb = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        emb = torch.nn.functional.linear(emb, _clip_txt_proj_w, _clip_txt_proj_b)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()

class SemanticArchive:
    def __init__(self, base_dir="archive"):
        self.base_dir = base_dir
        self.index_file = os.path.join(base_dir, "index.json")
        os.makedirs(base_dir, exist_ok=True)
        self.records = self._load_index()

    def _load_index(self):
        if os.path.exists(self.index_file):
            with open(self.index_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_index(self):
        with open(self.index_file, "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def add_scene(self, restored_bgr, bokeh_bgr, scene_name=""):
        scene_id = str(uuid.uuid4())[:8]
        restored_path = os.path.join(self.base_dir, f"{scene_id}_restored.png")
        bokeh_path = os.path.join(self.base_dir, f"{scene_id}_effect.png")

        cv2.imwrite(restored_path, restored_bgr)
        cv2.imwrite(bokeh_path, bokeh_bgr)

        emb_restored = encode_image(restored_bgr)
        emb_bokeh = encode_image(bokeh_bgr)

        self.records.append({
            "id": scene_id,
            "name": scene_name or f"Scene_{scene_id}",
            "restored_path": restored_path,
            "bokeh_path": bokeh_path,
            "emb_restored": emb_restored,
            "emb_bokeh": emb_bokeh
        })
        self._save_index()
        return scene_id

    def search(self, query, search_on="restored", top_k=5):
        if not query or not query.strip():
            return None, "Lỗi: Câu mô tả tìm kiếm không được để trống."
        if len(self.records) == 0:
            return None, "Kho lưu trữ hiện đang trống. Hãy xử lý và lưu ít nhất 1 cảnh trước."

        q_vec = encode_text(query.strip())
        results = []
        for rec in self.records:
            img_vec = np.array(rec["emb_restored"] if search_on == "restored" else rec["emb_bokeh"])
            score = float(np.dot(q_vec, img_vec))
            img_path = rec["restored_path"] if search_on == "restored" else rec["bokeh_path"]
            if os.path.exists(img_path):
                results.append((img_path, f"{rec['name']} | Độ tương đồng: {score:.4f}", score))

        results.sort(key=lambda x: x[2], reverse=True)
        gallery_items = [(r[0], r[1]) for r in results[:top_k]]
        return gallery_items, f"Tìm thấy {len(gallery_items)} kết quả phù hợp."

    def export_zip(self, out_zip="archive_export.zip"):
        with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(self.base_dir):
                for file in files:
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, self.base_dir)
                    zf.write(full_path, rel_path)
        return out_zip

    def import_zip(self, zip_path):
        if not zip_path:
            return "Chưa chọn file zip để khôi phục."
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(self.base_dir)
        self.records = self._load_index()
        return f"Đã khôi phục thành công {len(self.records)} cảnh vào chỉ mục tìm kiếm."