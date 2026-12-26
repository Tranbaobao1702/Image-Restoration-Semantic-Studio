"""Bước 4: lưu cảnh vào kho và tìm lại bằng câu mô tả."""
import json
import shutil
import uuid
import zipfile
from pathlib import Path

import numpy as np
import torch

from src.image_io import save_image
from src.models import load_clip_image_model, load_clip_text_model

# Mỗi cảnh có hai ảnh: ảnh đã phục hồi và ảnh có hiệu ứng chiều sâu
FILE_SUFFIX = {"restored": "restored", "bokeh": "effect"}


def normalize(vector):
    """Đưa vector về độ dài 1 để tích vô hướng bằng Cosine Similarity."""
    return (vector / vector.norm()).numpy()


@torch.no_grad()
def encode_image(image):
    """Biến ảnh thành vector 512 chiều."""
    model, processor = load_clip_image_model()
    inputs = processor(images=image, return_tensors="pt")
    return normalize(model(**inputs).image_embeds[0])


@torch.no_grad()
def encode_text(text):
    """Biến câu mô tả tiếng Việt hoặc tiếng Anh thành vector 512 chiều."""
    model, tokenizer, projection = load_clip_text_model()
    inputs = tokenizer(text, truncation=True, return_tensors="pt")
    sentence = model(**inputs).last_hidden_state[0].mean(dim=0)
    return normalize(projection @ sentence)


class SemanticArchive:
    """Kho ảnh trên đĩa, gồm các tệp PNG và chỉ mục index.json."""

    def __init__(self, base_dir="archive"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.base_dir / "index.json"
        self.records = []
        if self.index_file.exists():
            self.records = json.loads(self.index_file.read_text(encoding="utf-8"))

    def image_path(self, scene_id, source):
        return self.base_dir / f"{scene_id}_{FILE_SUFFIX[source]}.png"

    def save_index(self):
        text = json.dumps(self.records, ensure_ascii=False, indent=2)
        self.index_file.write_text(text, encoding="utf-8")

    def add_scene(self, restored, bokeh, name=""):
        """Lưu riêng hai ảnh của một cảnh kèm vector của từng ảnh."""
        scene_id = uuid.uuid4().hex[:8]
        record = {
            "id": scene_id,
            "name": name or f"Cảnh {scene_id}",
            "emb_restored": encode_image(restored).tolist(),
            "emb_bokeh": encode_image(bokeh).tolist(),
        }
        save_image(self.image_path(scene_id, "restored"), restored)
        save_image(self.image_path(scene_id, "bokeh"), bokeh)
        self.records.append(record)
        self.save_index()
        return scene_id

    def search(self, query, source="restored", top_k=5):
        """Trả về các bộ (đường dẫn ảnh, tên cảnh, điểm) xếp từ giống nhất."""
        query_vector = encode_text(query)
        results = []
        for record in self.records:
            score = float(np.dot(query_vector, record[f"emb_{source}"]))
            results.append((str(self.image_path(record["id"], source)), record["name"], score))
        results.sort(key=lambda item: item[2], reverse=True)
        return results[:top_k]

    def export_zip(self, output_name="archive_export"):
        """Nén toàn bộ kho và trả về đường dẫn tệp .zip."""
        return shutil.make_archive(output_name, "zip", self.base_dir)

    def import_zip(self, zip_path):
        """Thêm các cảnh trong tệp .zip vào kho, bỏ qua cảnh đã có. Trả về số cảnh được thêm."""
        known_ids = {record["id"] for record in self.records}
        added = 0
        with zipfile.ZipFile(zip_path) as archive:
            for record in json.loads(archive.read("index.json")):
                if record["id"] in known_ids:
                    continue
                for source in FILE_SUFFIX:
                    archive.extract(self.image_path(record["id"], source).name, self.base_dir)
                self.records.append(record)
                added += 1
        self.save_index()
        return added
