"""Bước 2: khử nhiễu Gaussian, so sánh NLM với Wavelet BayesShrink."""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_wavelet, estimate_sigma

PATCH_SIZE = 256


def add_gaussian_noise(image, sigma, seed=42):
    """Cộng nhiễu Gaussian giả lập vào ảnh sạch để kiểm thử."""
    noise = np.random.default_rng(seed).normal(0, sigma, image.shape)
    return np.clip(image + noise, 0, 255).round().astype(np.uint8)


def estimate_noise(image):
    """Ước lượng độ lệch chuẩn của nhiễu theo thang 0 đến 255."""
    return estimate_sigma(image.astype(np.float32), channel_axis=-1, average_sigmas=True)


def denoise_with_nlm(image, sigma):
    """Phương pháp cơ sở: Non-Local Means với h bằng mức nhiễu."""
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr, None, h=sigma, hColor=sigma, templateWindowSize=7, searchWindowSize=21
    )
    return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)


def denoise_with_wavelet(image, sigma):
    """Phương pháp nhóm chọn: Wavelet BayesShrink trên không gian màu YCbCr."""
    denoised = denoise_wavelet(
        image.astype(np.float32) / 255, sigma=sigma / 255, method="BayesShrink", mode="soft",
        convert2ycbcr=True, channel_axis=-1,
    )
    return (np.clip(denoised, 0, 1) * 255).round().astype(np.uint8)


def restore_image(noisy, strength=1.0):
    """Khử nhiễu bằng cả hai phương pháp ở cùng một mức nhiễu.

    strength là hệ số nhân với mức nhiễu ước lượng. Hai phương pháp nhận cùng
    một mức nhiễu nên kết quả so sánh không phụ thuộc cách chọn tham số riêng.
    """
    sigma = strength * estimate_noise(noisy)
    return denoise_with_nlm(noisy, sigma), denoise_with_wavelet(noisy, sigma)


def compare_center_patch(images):
    """Cắt cùng một vùng giữa của các ảnh, phóng to và đặt cạnh nhau."""
    height, width = images[0].shape[:2]
    size = min(height, width) // 4
    top, left = (height - size) // 2, (width - size) // 2
    patches = []
    for image in images:
        patch = image[top:top + size, left:left + size]
        patches.append(cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_NEAREST))
    return np.hstack(patches)


def difference_map(clean, restored):
    """Vẽ độ lệch tuyệt đối so với ảnh sạch, nhân 4 để dễ nhìn. Màu đỏ là lệch nhiều."""
    difference = cv2.cvtColor(cv2.absdiff(clean, restored), cv2.COLOR_RGB2GRAY)
    amplified = cv2.convertScaleAbs(difference, alpha=4)
    return cv2.cvtColor(cv2.applyColorMap(amplified, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def measure_quality(clean, image):
    """Trả về PSNR tính bằng dB và SSIM so với ảnh sạch."""
    psnr = peak_signal_noise_ratio(clean, image)
    ssim = structural_similarity(clean, image, channel_axis=-1)
    return psnr, ssim
