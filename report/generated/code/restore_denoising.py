# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/restore.py

def restore_denoising(noisy_bgr, clean_bgr=None, strength=10):
    # 1. Ph(*@{\ttfamily \color{CodeComment}ươ}@*)ng ph(*@{\ttfamily \color{CodeComment}á}@*)p c(*@{\ttfamily \color{CodeComment}ổ}@*) (*@{\ttfamily \color{CodeComment}đ}@*)i(*@{\ttfamily \color{CodeComment}ể}@*)n (Baseline): Non-Local Means
    baseline_bgr = cv2.fastNlMeansDenoisingColored(
        noisy_bgr, None, h=strength, hColor=strength, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Ph(*@{\ttfamily \color{CodeComment}ươ}@*)ng ph(*@{\ttfamily \color{CodeComment}á}@*)p n(*@{\ttfamily \color{CodeComment}â}@*)ng cao (C(*@{\ttfamily \color{CodeComment}ó}@*) th(*@{\ttfamily \color{CodeComment}ể}@*) thay th(*@{\ttfamily \color{CodeComment}ế}@*) b(*@{\ttfamily \color{CodeComment}ằ}@*)ng inference model NAFNet/DnCNN PyTorch t(*@{\ttfamily \color{CodeComment}ạ}@*)i (*@{\ttfamily \color{CodeComment}đâ}@*)y)
    img_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sigma_est = estimate_sigma(img_rgb, channel_axis=-1, average_sigmas=True)
    denoised_rgb = denoise_wavelet(
        img_rgb, channel_axis=-1, convert2ycbcr=True,
        method='BayesShrink', mode='soft', sigma=sigma_est * (strength / 10.0)
    )
    advanced_bgr = (np.clip(denoised_rgb, 0, 1) * 255).astype(np.uint8)
    advanced_bgr = cv2.cvtColor(advanced_bgr, cv2.COLOR_RGB2BGR)

    # 3. C(*@{\ttfamily \color{CodeComment}ắ}@*)t v(*@{\ttfamily \color{CodeComment}ù}@*)ng chi ti(*@{\ttfamily \color{CodeComment}ế}@*)t (Zoom-in patch (*@{\ttfamily \color{CodeComment}ở}@*) trung t(*@{\ttfamily \color{CodeComment}â}@*)m (*@{\ttfamily \color{CodeComment}ả}@*)nh)
    h, w = noisy_bgr.shape[:2]
    ch, cw = max(64, h // 4), max(64, w // 4)
    y1, x1 = h // 2 - ch // 2, w // 2 - cw // 2
    
    patch_noisy = cv2.resize(noisy_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_base = cv2.resize(baseline_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_adv = cv2.resize(advanced_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_compare = np.hstack([patch_noisy, patch_base, patch_adv])

    # 4. T(*@{\ttfamily \color{CodeComment}í}@*)nh (*@{\ttfamily \color{CodeComment}ả}@*)nh sai kh(*@{\ttfamily \color{CodeComment}á}@*)c & PSNR/SSIM n(*@{\ttfamily \color{CodeComment}ế}@*)u c(*@{\ttfamily \color{CodeComment}ó}@*) (*@{\ttfamily \color{CodeComment}ả}@*)nh s(*@{\ttfamily \color{CodeComment}ạ}@*)ch
    diff_map = None
    metrics_text = "Kh(*@{\ttfamily \color{CodeString}ô}@*)ng c(*@{\ttfamily \color{CodeString}ó}@*) (*@{\ttfamily \color{CodeString}ả}@*)nh s(*@{\ttfamily \color{CodeString}ạ}@*)ch (Ground Truth) (*@{\ttfamily \color{CodeString}để}@*) t(*@{\ttfamily \color{CodeString}í}@*)nh PSNR/SSIM."
    if clean_bgr is not None:
        clean_resized = cv2.resize(clean_bgr, (w, h))
        diff = cv2.absdiff(clean_resized, advanced_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        # Nh(*@{\ttfamily \color{CodeComment}â}@*)n h(*@{\ttfamily \color{CodeComment}ệ}@*) s(*@{\ttfamily \color{CodeComment}ố}@*) 4 (*@{\ttfamily \color{CodeComment}để}@*) nh(*@{\ttfamily \color{CodeComment}ì}@*)n r(*@{\ttfamily \color{CodeComment}õ}@*) sai kh(*@{\ttfamily \color{CodeComment}á}@*)c tr(*@{\ttfamily \color{CodeComment}ê}@*)n heatmap
        diff_map = cv2.applyColorMap(np.clip(diff_gray * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)

        p_noisy = psnr(clean_resized, noisy_bgr)
        p_base = psnr(clean_resized, baseline_bgr)
        p_adv = psnr(clean_resized, advanced_bgr)

        s_base = ssim(clean_resized, baseline_bgr, channel_axis=-1)
        s_adv = ssim(clean_resized, advanced_bgr, channel_axis=-1)

        metrics_text = (
            f"(*@{\ttfamily \color{CodeString}•}@*) (*@{\ttfamily \color{CodeString}Ả}@*)nh nhi(*@{\ttfamily \color{CodeString}ễ}@*)u: PSNR = {p_noisy:.2f} dB\n"
            f"(*@{\ttfamily \color{CodeString}•}@*) Baseline (NLM): PSNR = {p_base:.2f} dB | SSIM = {s_base:.4f}\n"
            f"(*@{\ttfamily \color{CodeString}•}@*) Ph(*@{\ttfamily \color{CodeString}ươ}@*)ng ph(*@{\ttfamily \color{CodeString}á}@*)p ch(*@{\ttfamily \color{CodeString}ọ}@*)n: PSNR = {p_adv:.2f} dB | SSIM = {s_adv:.4f}"
        )

    return baseline_bgr, advanced_bgr, patch_compare, diff_map, metrics_text
