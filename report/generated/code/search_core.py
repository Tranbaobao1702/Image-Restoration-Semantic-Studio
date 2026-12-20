# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/search.py

def load_search_models():
    global _clip_img_model, _clip_img_proc, _clip_txt_model, _clip_txt_tok, _clip_txt_proj_w, _clip_txt_proj_b
    if _clip_img_model is None or _clip_txt_proj_w is None:
        img_repo = os.environ.get("CLIP_IMAGE_MODEL_ID", "openai/clip-vit-base-patch32")
        txt_repo = os.environ.get("CLIP_TEXT_MODEL_ID", "sentence-transformers/clip-ViT-B-32-multilingual-v1")
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        try:
            _clip_img_model = CLIPModel.from_pretrained(img_repo, local_files_only=local_only)
            _clip_img_proc = CLIPProcessor.from_pretrained(img_repo, local_files_only=local_only)
            _clip_txt_model = AutoModel.from_pretrained(txt_repo, local_files_only=local_only)
            _clip_txt_tok = AutoTokenizer.from_pretrained(txt_repo, local_files_only=local_only)
            # N(*@{\ttfamily \color{CodeComment}ạ}@*)p t(*@{\ttfamily \color{CodeComment}ầ}@*)ng chi(*@{\ttfamily \color{CodeComment}ế}@*)u tuy(*@{\ttfamily \color{CodeComment}ế}@*)n t(*@{\ttfamily \color{CodeComment}í}@*)nh 2_Dense chi(*@{\ttfamily \color{CodeComment}ế}@*)u t(*@{\ttfamily \color{CodeComment}ừ}@*) 768 xu(*@{\ttfamily \color{CodeComment}ố}@*)ng 512 chi(*@{\ttfamily \color{CodeComment}ề}@*)u kh(*@{\ttfamily \color{CodeComment}ớ}@*)p kh(*@{\ttfamily \color{CodeComment}ô}@*)ng gian CLIP ViT-B/32
            proj_path = hf_hub_download(
                repo_id=txt_repo,
                filename="2_Dense/model.safetensors",
                local_files_only=local_only,
            )
            proj_tensors = load_file(proj_path)
            _clip_txt_proj_w = proj_tensors["linear.weight"]
            _clip_txt_proj_b = proj_tensors.get("linear.bias", None)
        except Exception as exc:
            _clip_img_model = None
            _clip_img_proc = None
            _clip_txt_model = None
            _clip_txt_tok = None
            _clip_txt_proj_w = None
            _clip_txt_proj_b = None
            raise ModelNotAvailableError(
                f"Thi(*@{\ttfamily \color{CodeString}ế}@*)u m(*@{\ttfamily \color{CodeString}ô}@*) h(*@{\ttfamily \color{CodeString}ì}@*)nh t(*@{\ttfamily \color{CodeString}ì}@*)m ki(*@{\ttfamily \color{CodeString}ế}@*)m CLIP '{img_repo}' ho(*@{\ttfamily \color{CodeString}ặ}@*)c '{txt_repo}', ho(*@{\ttfamily \color{CodeString}ặ}@*)c kh(*@{\ttfamily \color{CodeString}ô}@*)ng th(*@{\ttfamily \color{CodeString}ể}@*) k(*@{\ttfamily \color{CodeString}ế}@*)t n(*@{\ttfamily \color{CodeString}ố}@*)i t(*@{\ttfamily \color{CodeString}ả}@*)i tr(*@{\ttfamily \color{CodeString}ọ}@*)ng s(*@{\ttfamily \color{CodeString}ố}@*). "
                "Vui l(*@{\ttfamily \color{CodeString}ò}@*)ng ki(*@{\ttfamily \color{CodeString}ể}@*)m tra k(*@{\ttfamily \color{CodeString}ế}@*)t n(*@{\ttfamily \color{CodeString}ố}@*)i m(*@{\ttfamily \color{CodeString}ạ}@*)ng (*@{\ttfamily \color{CodeString}ở}@*) l(*@{\ttfamily \color{CodeString}ầ}@*)n ch(*@{\ttfamily \color{CodeString}ạ}@*)y (*@{\ttfamily \color{CodeString}đầ}@*)u ho(*@{\ttfamily \color{CodeString}ặ}@*)c th(*@{\ttfamily \color{CodeString}ư}@*) m(*@{\ttfamily \color{CodeString}ụ}@*)c l(*@{\ttfamily \color{CodeString}ư}@*)u (*@{\ttfamily \color{CodeString}đệ}@*)m hf_cache/."
            ) from exc

def encode_image(img_bgr):
    load_search_models()
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    inputs = _clip_img_proc(images=Image.fromarray(img_rgb), return_tensors="pt")
    with torch.no_grad():
        # T(*@{\ttfamily \color{CodeComment}í}@*)nh tr(*@{\ttfamily \color{CodeComment}ự}@*)c ti(*@{\ttfamily \color{CodeComment}ế}@*)p qua vision_model v(*@{\ttfamily \color{CodeComment}à}@*) visual_projection (*@{\ttfamily \color{CodeComment}để}@*) kh(*@{\ttfamily \color{CodeComment}ô}@*)ng ph(*@{\ttfamily \color{CodeComment}ụ}@*) thu(*@{\ttfamily \color{CodeComment}ộ}@*)c ki(*@{\ttfamily \color{CodeComment}ể}@*)u tr(*@{\ttfamily \color{CodeComment}ả}@*) v(*@{\ttfamily \color{CodeComment}ề}@*) c(*@{\ttfamily \color{CodeComment}ủ}@*)a get_image_features
        vision_out = _clip_img_model.vision_model(pixel_values=inputs["pixel_values"])
        emb = _clip_img_model.visual_projection(vision_out.pooler_output)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy().tolist()

def encode_text(query):
    load_search_models()
    inputs = _clip_txt_tok([query], padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = _clip_txt_model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        emb = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        emb = torch.nn.functional.linear(emb, _clip_txt_proj_w, _clip_txt_proj_b)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()

    def search(self, query, search_on="restored", top_k=5):
        if not query or not query.strip():
            return None, "C(*@{\ttfamily \color{CodeString}â}@*)u m(*@{\ttfamily \color{CodeString}ô}@*) t(*@{\ttfamily \color{CodeString}ả}@*) t(*@{\ttfamily \color{CodeString}ì}@*)m ki(*@{\ttfamily \color{CodeString}ế}@*)m kh(*@{\ttfamily \color{CodeString}ô}@*)ng (*@{\ttfamily \color{CodeString}đượ}@*)c (*@{\ttfamily \color{CodeString}để}@*) tr(*@{\ttfamily \color{CodeString}ố}@*)ng."
        if len(self.records) == 0:
            return None, "Kho l(*@{\ttfamily \color{CodeString}ư}@*)u tr(*@{\ttfamily \color{CodeString}ữ}@*) hi(*@{\ttfamily \color{CodeString}ệ}@*)n (*@{\ttfamily \color{CodeString}đ}@*)ang tr(*@{\ttfamily \color{CodeString}ố}@*)ng. H(*@{\ttfamily \color{CodeString}ã}@*)y x(*@{\ttfamily \color{CodeString}ử}@*) l(*@{\ttfamily \color{CodeString}ý}@*) v(*@{\ttfamily \color{CodeString}à}@*) l(*@{\ttfamily \color{CodeString}ư}@*)u (*@{\ttfamily \color{CodeString}í}@*)t nh(*@{\ttfamily \color{CodeString}ấ}@*)t 1 c(*@{\ttfamily \color{CodeString}ả}@*)nh tr(*@{\ttfamily \color{CodeString}ướ}@*)c."

        q_vec = encode_text(query.strip())
        results = []
        for rec in self.records:
            img_vec = np.array(rec["emb_restored"] if search_on == "restored" else rec["emb_bokeh"])
            score = float(np.dot(q_vec, img_vec))
            img_path = rec["restored_path"] if search_on == "restored" else rec["bokeh_path"]
            if not os.path.exists(img_path):
                candidate = os.path.join(self.base_dir, os.path.basename(img_path))
                if os.path.exists(candidate):
                    img_path = candidate
            if os.path.exists(img_path):
                results.append((img_path, f"{rec['name']} c(*@{\ttfamily \color{CodeString}ó}@*) (*@{\ttfamily \color{CodeString}độ}@*) t(*@{\ttfamily \color{CodeString}ươ}@*)ng (*@{\ttfamily \color{CodeString}đồ}@*)ng {score:.4f}", score))

        results.sort(key=lambda x: x[2], reverse=True)
        gallery_items = [(r[0], r[1]) for r in results[:top_k]]
        return gallery_items, f"T(*@{\ttfamily \color{CodeString}ì}@*)m th(*@{\ttfamily \color{CodeString}ấ}@*)y {len(gallery_items)} k(*@{\ttfamily \color{CodeString}ế}@*)t qu(*@{\ttfamily \color{CodeString}ả}@*) ph(*@{\ttfamily \color{CodeString}ù}@*) h(*@{\ttfamily \color{CodeString}ợ}@*)p."
