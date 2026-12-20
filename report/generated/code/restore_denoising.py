# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/restore.py

def restore_denoising(noisy_bgr, clean_bgr=None, strength=10):
    # 1. Ph(*@{\ttfamily \color{CodeComment}ươ}@*)ng ph(*@{\ttfamily \color{CodeComment}á}@*)p c(*@{\ttfamily \color{CodeComment}ơ}@*) s(*@{\ttfamily \color{CodeComment}ở}@*) NLM
    baseline_bgr = cv2.fastNlMeansDenoisingColored(
        noisy_bgr, None, h=strength, hColor=strength, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Ph(*@{\ttfamily \color{CodeComment}ươ}@*)ng ph(*@{\ttfamily \color{CodeComment}á}@*)p Wavelet BayesShrink tr(*@{\ttfamily \color{CodeComment}ê}@*)n kh(*@{\ttfamily \color{CodeComment}ô}@*)ng gian YCbCr
    img_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sigma_est = estimate_sigma(img_rgb, channel_axis=-1, average_sigmas=True)
    denoised_rgb = denoise_wavelet(
        img_rgb, channel_axis=-1, convert2ycbcr=True,
        method="BayesShrink", mode="soft", sigma=sigma_est * (strength / 10.0)
    )
    advanced_bgr = (np.clip(denoised_rgb, 0, 1) * 255).astype(np.uint8)
    advanced_bgr = cv2.cvtColor(advanced_bgr, cv2.COLOR_RGB2BGR)

    # 3. C(*@{\ttfamily \color{CodeComment}ắ}@*)t c(*@{\ttfamily \color{CodeComment}ù}@*)ng m(*@{\ttfamily \color{CodeComment}ộ}@*)t v(*@{\ttfamily \color{CodeComment}ù}@*)ng chi ti(*@{\ttfamily \color{CodeComment}ế}@*)t trung t(*@{\ttfamily \color{CodeComment}â}@*)m v(*@{\ttfamily \color{CodeComment}à}@*) ph(*@{\ttfamily \color{CodeComment}ó}@*)ng to l(*@{\ttfamily \color{CodeComment}ê}@*)n 256x256
    h, w = noisy_bgr.shape[:2]
    ch, cw = max(64, h // 4), max(64, w // 4)
    y1, x1 = h // 2 - ch // 2, w // 2 - cw // 2

    patch_noisy = cv2.resize(noisy_bgr[y1:y1 + ch, x1:x1 + cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_base = cv2.resize(baseline_bgr[y1:y1 + ch, x1:x1 + cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_adv = cv2.resize(advanced_bgr[y1:y1 + ch, x1:x1 + cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_compare = np.hstack([patch_noisy, patch_base, patch_adv])

    # 4. T(*@{\ttfamily \color{CodeComment}í}@*)nh b(*@{\ttfamily \color{CodeComment}ả}@*)n (*@{\ttfamily \color{CodeComment}đồ}@*) sai kh(*@{\ttfamily \color{CodeComment}á}@*)c, PSNR v(*@{\ttfamily \color{CodeComment}à}@*) SSIM khi c(*@{\ttfamily \color{CodeComment}ó}@*) (*@{\ttfamily \color{CodeComment}ả}@*)nh s(*@{\ttfamily \color{CodeComment}ạ}@*)ch (*@{\ttfamily \color{CodeComment}đố}@*)i chi(*@{\ttfamily \color{CodeComment}ế}@*)u
    diff_map = None
    metrics_text = "Ch(*@{\ttfamily \color{CodeString}ư}@*)a c(*@{\ttfamily \color{CodeString}ó}@*) (*@{\ttfamily \color{CodeString}ả}@*)nh s(*@{\ttfamily \color{CodeString}ạ}@*)ch (*@{\ttfamily \color{CodeString}đố}@*)i chi(*@{\ttfamily \color{CodeString}ế}@*)u (*@{\ttfamily \color{CodeString}để}@*) t(*@{\ttfamily \color{CodeString}í}@*)nh PSNR v(*@{\ttfamily \color{CodeString}à}@*) SSIM."
    if clean_bgr is not None:
        clean_aligned = clean_bgr if clean_bgr.shape[:2] == (h, w) else cv2.resize(clean_bgr, (w, h))
        diff = cv2.absdiff(clean_aligned, advanced_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        diff_map = cv2.applyColorMap(np.clip(diff_gray * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)

        p_noisy = psnr(clean_aligned, noisy_bgr)
        s_noisy = ssim(clean_aligned, noisy_bgr, channel_axis=-1)
        p_base = psnr(clean_aligned, baseline_bgr)
        s_base = ssim(clean_aligned, baseline_bgr, channel_axis=-1)
        p_adv = psnr(clean_aligned, advanced_bgr)
        s_adv = ssim(clean_aligned, advanced_bgr, channel_axis=-1)

        metrics_text = (
            f"(*@{\ttfamily \color{CodeString}Ả}@*)nh nhi(*@{\ttfamily \color{CodeString}ễ}@*)u (*@{\ttfamily \color{CodeString}đạ}@*)t PSNR = {p_noisy:.2f} dB, SSIM = {s_noisy:.4f}\n"
            f"Ph(*@{\ttfamily \color{CodeString}ươ}@*)ng ph(*@{\ttfamily \color{CodeString}á}@*)p c(*@{\ttfamily \color{CodeString}ơ}@*) s(*@{\ttfamily \color{CodeString}ở}@*) NLM (*@{\ttfamily \color{CodeString}đạ}@*)t PSNR = {p_base:.2f} dB, SSIM = {s_base:.4f}\n"
            f"Wavelet BayesShrink (*@{\ttfamily \color{CodeString}đạ}@*)t PSNR = {p_adv:.2f} dB, SSIM = {s_adv:.4f}"
        )

    return baseline_bgr, advanced_bgr, patch_compare, diff_map, metrics_text
