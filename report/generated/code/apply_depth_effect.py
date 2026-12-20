# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/depth.py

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
                f"Thi(*@{\ttfamily \color{CodeString}ế}@*)u m(*@{\ttfamily \color{CodeString}ô}@*) h(*@{\ttfamily \color{CodeString}ì}@*)nh (*@{\ttfamily \color{CodeString}ướ}@*)c l(*@{\ttfamily \color{CodeString}ượ}@*)ng (*@{\ttfamily \color{CodeString}độ}@*) s(*@{\ttfamily \color{CodeString}â}@*)u '{model_id}' ho(*@{\ttfamily \color{CodeString}ặ}@*)c kh(*@{\ttfamily \color{CodeString}ô}@*)ng th(*@{\ttfamily \color{CodeString}ể}@*) k(*@{\ttfamily \color{CodeString}ế}@*)t n(*@{\ttfamily \color{CodeString}ố}@*)i t(*@{\ttfamily \color{CodeString}ả}@*)i tr(*@{\ttfamily \color{CodeString}ọ}@*)ng s(*@{\ttfamily \color{CodeString}ố}@*). "
                "Vui l(*@{\ttfamily \color{CodeString}ò}@*)ng ki(*@{\ttfamily \color{CodeString}ể}@*)m tra k(*@{\ttfamily \color{CodeString}ế}@*)t n(*@{\ttfamily \color{CodeString}ố}@*)i m(*@{\ttfamily \color{CodeString}ạ}@*)ng (*@{\ttfamily \color{CodeString}ở}@*) l(*@{\ttfamily \color{CodeString}ầ}@*)n ch(*@{\ttfamily \color{CodeString}ạ}@*)y (*@{\ttfamily \color{CodeString}đầ}@*)u ho(*@{\ttfamily \color{CodeString}ặ}@*)c th(*@{\ttfamily \color{CodeString}ư}@*) m(*@{\ttfamily \color{CodeString}ụ}@*)c l(*@{\ttfamily \color{CodeString}ư}@*)u (*@{\ttfamily \color{CodeString}đệ}@*)m hf_cache/."
            ) from exc
    return _depth_pipe

def apply_depth_effect(restored_bgr, focus_thresh=0.5, blur_intensity=25, softness=31):
    pipe = get_depth_pipeline()
    img_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 1. (*@{\ttfamily \color{CodeComment}Ướ}@*)c l(*@{\ttfamily \color{CodeComment}ượ}@*)ng b(*@{\ttfamily \color{CodeComment}ả}@*)n (*@{\ttfamily \color{CodeComment}đồ}@*) (*@{\ttfamily \color{CodeComment}độ}@*) s(*@{\ttfamily \color{CodeComment}â}@*)u t(*@{\ttfamily \color{CodeComment}ươ}@*)ng (*@{\ttfamily \color{CodeComment}đố}@*)i
    result = pipe(pil_img)
    depth_raw = np.array(result["depth"], dtype=np.float32)
    depth_norm = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)

    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    # 2. T(*@{\ttfamily \color{CodeComment}ạ}@*)o m(*@{\ttfamily \color{CodeComment}ặ}@*)t n(*@{\ttfamily \color{CodeComment}ạ}@*) m(*@{\ttfamily \color{CodeComment}ề}@*)m v(*@{\ttfamily \color{CodeComment}ớ}@*)i m(*@{\ttfamily \color{CodeComment}é}@*)p chuy(*@{\ttfamily \color{CodeComment}ể}@*)n m(*@{\ttfamily \color{CodeComment}ờ}@*) d(*@{\ttfamily \color{CodeComment}ầ}@*)n
    hard_mask = (depth_norm >= focus_thresh).astype(np.float32)
    k_soft = int(softness) if int(softness) % 2 == 1 else int(softness) + 1
    k_soft = max(3, k_soft)
    soft_mask = cv2.GaussianBlur(hard_mask, (k_soft, k_soft), 0)

    mask_vis = (soft_mask * 255).astype(np.uint8)

    # Tr(*@{\ttfamily \color{CodeComment}í}@*)ch bi(*@{\ttfamily \color{CodeComment}ê}@*)n (*@{\ttfamily \color{CodeComment}đố}@*)i t(*@{\ttfamily \color{CodeComment}ượ}@*)ng t(*@{\ttfamily \color{CodeComment}ừ}@*) m(*@{\ttfamily \color{CodeComment}ặ}@*)t n(*@{\ttfamily \color{CodeComment}ạ}@*) nh(*@{\ttfamily \color{CodeComment}ị}@*) ph(*@{\ttfamily \color{CodeComment}â}@*)n (*@{\ttfamily \color{CodeComment}để}@*) minh h(*@{\ttfamily \color{CodeComment}ọ}@*)a v(*@{\ttfamily \color{CodeComment}ù}@*)ng l(*@{\ttfamily \color{CodeComment}ấ}@*)y n(*@{\ttfamily \color{CodeComment}é}@*)t
    edges = cv2.Canny((hard_mask * 255).astype(np.uint8), 50, 150)
    edge_vis = restored_bgr.copy()
    edge_vis[edges > 0] = [0, 255, 0]

    # 3. L(*@{\ttfamily \color{CodeComment}à}@*)m m(*@{\ttfamily \color{CodeComment}ờ}@*) h(*@{\ttfamily \color{CodeComment}ậ}@*)u c(*@{\ttfamily \color{CodeComment}ả}@*)nh theo c(*@{\ttfamily \color{CodeComment}ườ}@*)ng (*@{\ttfamily \color{CodeComment}độ}@*) (*@{\ttfamily \color{CodeComment}đã}@*) ch(*@{\ttfamily \color{CodeComment}ọ}@*)n
    k_blur = int(blur_intensity) if int(blur_intensity) % 2 == 1 else int(blur_intensity) + 1
    if k_blur <= 1:
        bokeh_bgr = restored_bgr.copy()
    else:
        blurred_bg = cv2.GaussianBlur(restored_bgr, (k_blur, k_blur), 0)
        alpha = soft_mask[:, :, None]
        bokeh_bgr = (restored_bgr * alpha + blurred_bg * (1.0 - alpha)).astype(np.uint8)

    return depth_vis, mask_vis, edge_vis, bokeh_bgr
