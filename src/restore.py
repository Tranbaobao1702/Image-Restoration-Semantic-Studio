import cv2
import numpy as np
from skimage.restoration import denoise_wavelet, estimate_sigma
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def add_synthetic_noise(img_bgr, sigma=25):
    """Hàm hỗ trợ tạo nhiễu Gaussian giả lập từ ảnh sạch để test"""
    noise = np.random.normal(0, sigma, img_bgr.shape).astype(np.float32)
    noisy = np.clip(img_bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy

def restore_denoising(noisy_bgr, clean_bgr=None, strength=10):
    # 1. Phương pháp cổ điển (Baseline): Non-Local Means
    baseline_bgr = cv2.fastNlMeansDenoisingColored(
        noisy_bgr, None, h=strength, hColor=strength, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Phương pháp nâng cao (Có thể thay thế bằng inference model NAFNet/DnCNN PyTorch tại đây)
    img_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    sigma_est = estimate_sigma(img_rgb, channel_axis=-1, average_sigmas=True)
    denoised_rgb = denoise_wavelet(
        img_rgb, channel_axis=-1, convert2ycbcr=True,
        method='BayesShrink', mode='soft', sigma=sigma_est * (strength / 10.0)
    )
    advanced_bgr = (np.clip(denoised_rgb, 0, 1) * 255).astype(np.uint8)
    advanced_bgr = cv2.cvtColor(advanced_bgr, cv2.COLOR_RGB2BGR)

    # 3. Cắt vùng chi tiết (Zoom-in patch ở trung tâm ảnh)
    h, w = noisy_bgr.shape[:2]
    ch, cw = max(64, h // 4), max(64, w // 4)
    y1, x1 = h // 2 - ch // 2, w // 2 - cw // 2
    
    patch_noisy = cv2.resize(noisy_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_base = cv2.resize(baseline_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_adv = cv2.resize(advanced_bgr[y1:y1+ch, x1:x1+cw], (256, 256), interpolation=cv2.INTER_NEAREST)
    patch_compare = np.hstack([patch_noisy, patch_base, patch_adv])

    # 4. Tính ảnh sai khác & PSNR/SSIM nếu có ảnh sạch
    diff_map = None
    metrics_text = "Không có ảnh sạch (Ground Truth) để tính PSNR/SSIM."
    if clean_bgr is not None:
        clean_resized = cv2.resize(clean_bgr, (w, h))
        diff = cv2.absdiff(clean_resized, advanced_bgr)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        # Nhân hệ số 4 để nhìn rõ sai khác trên heatmap
        diff_map = cv2.applyColorMap(np.clip(diff_gray * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)

        p_noisy = psnr(clean_resized, noisy_bgr)
        p_base = psnr(clean_resized, baseline_bgr)
        p_adv = psnr(clean_resized, advanced_bgr)

        s_base = ssim(clean_resized, baseline_bgr, channel_axis=-1)
        s_adv = ssim(clean_resized, advanced_bgr, channel_axis=-1)

        metrics_text = (
            f"• Ảnh nhiễu: PSNR = {p_noisy:.2f} dB\n"
            f"• Baseline (NLM): PSNR = {p_base:.2f} dB | SSIM = {s_base:.4f}\n"
            f"• Phương pháp chọn: PSNR = {p_adv:.2f} dB | SSIM = {s_adv:.4f}"
        )

    return baseline_bgr, advanced_bgr, patch_compare, diff_map, metrics_text