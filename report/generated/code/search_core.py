# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/search.py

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
        # Mean pooling (768-d) r(*@{\ttfamily \color{CodeComment}ồ}@*)i chi(*@{\ttfamily \color{CodeComment}ế}@*)u tuy(*@{\ttfamily \color{CodeComment}ế}@*)n t(*@{\ttfamily \color{CodeComment}í}@*)nh qua t(*@{\ttfamily \color{CodeComment}ầ}@*)ng 2_Dense (768 -> 512)
        mask = inputs['attention_mask'].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
        emb = torch.sum(outputs.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        emb = torch.nn.functional.linear(emb, _clip_txt_proj_w, _clip_txt_proj_b)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    return emb.squeeze(0).cpu().numpy()

    def search(self, query, search_on="restored", top_k=5):
        if not query or not query.strip():
            return None, "L(*@{\ttfamily \color{CodeString}ỗ}@*)i: C(*@{\ttfamily \color{CodeString}â}@*)u m(*@{\ttfamily \color{CodeString}ô}@*) t(*@{\ttfamily \color{CodeString}ả}@*) t(*@{\ttfamily \color{CodeString}ì}@*)m ki(*@{\ttfamily \color{CodeString}ế}@*)m kh(*@{\ttfamily \color{CodeString}ô}@*)ng (*@{\ttfamily \color{CodeString}đượ}@*)c (*@{\ttfamily \color{CodeString}để}@*) tr(*@{\ttfamily \color{CodeString}ố}@*)ng."
        if len(self.records) == 0:
            return None, "Kho l(*@{\ttfamily \color{CodeString}ư}@*)u tr(*@{\ttfamily \color{CodeString}ữ}@*) hi(*@{\ttfamily \color{CodeString}ệ}@*)n (*@{\ttfamily \color{CodeString}đ}@*)ang tr(*@{\ttfamily \color{CodeString}ố}@*)ng. H(*@{\ttfamily \color{CodeString}ã}@*)y x(*@{\ttfamily \color{CodeString}ử}@*) l(*@{\ttfamily \color{CodeString}ý}@*) v(*@{\ttfamily \color{CodeString}à}@*) l(*@{\ttfamily \color{CodeString}ư}@*)u (*@{\ttfamily \color{CodeString}í}@*)t nh(*@{\ttfamily \color{CodeString}ấ}@*)t 1 c(*@{\ttfamily \color{CodeString}ả}@*)nh tr(*@{\ttfamily \color{CodeString}ướ}@*)c."

        q_vec = encode_text(query.strip())
        results = []
        for rec in self.records:
            img_vec = np.array(rec["emb_restored"] if search_on == "restored" else rec["emb_bokeh"])
            score = float(np.dot(q_vec, img_vec))
            img_path = rec["restored_path"] if search_on == "restored" else rec["bokeh_path"]
            if os.path.exists(img_path):
                results.append((img_path, f"{rec['name']} | (*@{\ttfamily \color{CodeString}Độ}@*) t(*@{\ttfamily \color{CodeString}ươ}@*)ng (*@{\ttfamily \color{CodeString}đồ}@*)ng: {score:.4f}", score))

        results.sort(key=lambda x: x[2], reverse=True)
        gallery_items = [(r[0], r[1]) for r in results[:top_k]]
        return gallery_items, f"T(*@{\ttfamily \color{CodeString}ì}@*)m th(*@{\ttfamily \color{CodeString}ấ}@*)y {len(gallery_items)} k(*@{\ttfamily \color{CodeString}ế}@*)t qu(*@{\ttfamily \color{CodeString}ả}@*) ph(*@{\ttfamily \color{CodeString}ù}@*) h(*@{\ttfamily \color{CodeString}ợ}@*)p."
