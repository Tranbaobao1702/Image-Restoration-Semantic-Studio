# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/depth.py

def apply_depth_effect(restored_bgr, focus_thresh=0.5, blur_intensity=25, softness=31):
    pipe = get_depth_pipeline()
    img_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # 1. (*@{\ttfamily \color{CodeComment}Ướ}@*)c l(*@{\ttfamily \color{CodeComment}ượ}@*)ng (*@{\ttfamily \color{CodeComment}độ}@*) s(*@{\ttfamily \color{CodeComment}â}@*)u t(*@{\ttfamily \color{CodeComment}ươ}@*)ng (*@{\ttfamily \color{CodeComment}đố}@*)i
    result = pipe(pil_img)
    depth_raw = np.array(result["depth"], dtype=np.float32)
    depth_norm = (depth_raw - depth_raw.min()) / (depth_raw.max() - depth_raw.min() + 1e-6)

    # Heatmap b(*@{\ttfamily \color{CodeComment}ả}@*)n (*@{\ttfamily \color{CodeComment}đồ}@*) (*@{\ttfamily \color{CodeComment}độ}@*) s(*@{\ttfamily \color{CodeComment}â}@*)u
    depth_vis = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    # 2. T(*@{\ttfamily \color{CodeComment}ạ}@*)o v(*@{\ttfamily \color{CodeComment}ù}@*)ng ch(*@{\ttfamily \color{CodeComment}ọ}@*)n m(*@{\ttfamily \color{CodeComment}ề}@*)m (Soft Mask) v(*@{\ttfamily \color{CodeComment}ớ}@*)i m(*@{\ttfamily \color{CodeComment}é}@*)p chuy(*@{\ttfamily \color{CodeComment}ể}@*)n m(*@{\ttfamily \color{CodeComment}ờ}@*) d(*@{\ttfamily \color{CodeComment}ầ}@*)n
    hard_mask = (depth_norm >= focus_thresh).astype(np.float32)
    k_soft = int(softness) if int(softness) % 2 == 1 else int(softness) + 1
    k_soft = max(3, k_soft)
    soft_mask = cv2.GaussianBlur(hard_mask, (k_soft, k_soft), 0)

    mask_vis = (soft_mask * 255).astype(np.uint8)

    # T(*@{\ttfamily \color{CodeComment}ì}@*)m bi(*@{\ttfamily \color{CodeComment}ê}@*)n (*@{\ttfamily \color{CodeComment}đố}@*)i t(*@{\ttfamily \color{CodeComment}ượ}@*)ng (Contour) (*@{\ttfamily \color{CodeComment}để}@*) hi(*@{\ttfamily \color{CodeComment}ể}@*)n th(*@{\ttfamily \color{CodeComment}ị}@*) minh h(*@{\ttfamily \color{CodeComment}ọ}@*)a
    edges = cv2.Canny((hard_mask * 255).astype(np.uint8), 50, 150)
    edge_vis = restored_bgr.copy()
    edge_vis[edges > 0] = [0, 255, 0]

    # 3. (*@{\ttfamily \color{CodeComment}Á}@*)p hi(*@{\ttfamily \color{CodeComment}ệ}@*)u (*@{\ttfamily \color{CodeComment}ứ}@*)ng l(*@{\ttfamily \color{CodeComment}à}@*)m m(*@{\ttfamily \color{CodeComment}ờ}@*) h(*@{\ttfamily \color{CodeComment}ậ}@*)u c(*@{\ttfamily \color{CodeComment}ả}@*)nh theo c(*@{\ttfamily \color{CodeComment}ườ}@*)ng (*@{\ttfamily \color{CodeComment}độ}@*)
    k_blur = int(blur_intensity) if int(blur_intensity) % 2 == 1 else int(blur_intensity) + 1
    if k_blur <= 1:
        bokeh_bgr = restored_bgr.copy()
    else:
        blurred_bg = cv2.GaussianBlur(restored_bgr, (k_blur, k_blur), 0)
        alpha = soft_mask[:, :, None]
        bokeh_bgr = (restored_bgr * alpha + blurred_bg * (1.0 - alpha)).astype(np.uint8)

    return depth_vis, mask_vis, edge_vis, bokeh_bgr
