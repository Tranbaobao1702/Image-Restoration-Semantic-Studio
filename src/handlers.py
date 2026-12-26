"""Nối giao diện với phần xử lý: nhận dữ liệu từ các nút bấm và trả kết quả để hiển thị."""
import zipfile

import gradio as gr

from src.depth import apply_depth_effect
from src.image_io import read_image
from src.models import ModelNotAvailableError
from src.restore import (
    add_gaussian_noise,
    compare_center_patch,
    difference_map,
    measure_quality,
    restore_image,
)
from src.search import SemanticArchive
from src.stitching import run_stitching

MAX_IMAGES = 3

archive = SemanticArchive()


def prepare_step2_input(image, add_noise, sigma):
    """Trả về ảnh đưa vào Bước 2 và ảnh sạch đối chiếu nếu có cộng nhiễu giả lập."""
    if add_noise:
        return add_gaussian_noise(image, sigma), image
    return image, None


# ---------------------------------------------------------------- Bước 1

def stitch_images(files, add_noise, sigma, progress=gr.Progress()):
    if not files or len(files) > MAX_IMAGES:
        raise gr.Error(f"Vui lòng tải lên từ 1 đến {MAX_IMAGES} ảnh cùng cảnh!")
    images = [read_image(path) for path in files]
    if any(image is None for image in images):
        raise gr.Error("Có tệp không đọc được, vui lòng chọn lại ảnh.")

    progress(0.3, desc="Đang căn chỉnh và ghép ảnh")
    result = run_stitching(images)
    accepted = result.status == "accepted"
    output, clean = None, None
    if accepted:
        output, clean = prepare_step2_input(result.image, add_noise, sigma)
    else:
        gr.Warning(f"Ghép ảnh thất bại. {result.message}")

    return (
        f"Trạng thái `{result.status.upper()}`. {result.message}",
        result.matches_before, result.matches_after, result.overlay, result.valid_mask, output,
        gr.update(visible=not accepted),   # Nút dùng ảnh tham chiếu
        images[0], output, clean,          # Trạng thái cho Bước 2
        None, None,                        # Xóa kết quả cũ của Bước 2 và Bước 3
    )


def use_reference_image(reference, add_noise, sigma):
    output, clean = prepare_step2_input(reference, add_noise, sigma)
    return (
        "Trạng thái `FALLBACK`. Chỉ dùng ảnh tham chiếu đầu tiên.",
        output, gr.update(visible=False), output, clean,
    )


# ---------------------------------------------------------------- Bước 2

def denoise_image(noisy, clean, noisy_file, clean_file, strength, progress=gr.Progress()):
    """Khử nhiễu tệp tải lên ở Bước 2, nếu không có tệp thì dùng ảnh từ Bước 1."""
    if noisy_file:
        noisy, clean = read_image(noisy_file), None
        if noisy is None:
            raise gr.Error("Không đọc được ảnh cần khử nhiễu, vui lòng chọn lại ảnh.")
    if noisy is None:
        raise gr.Error("Chưa có ảnh đầu vào. Hãy tải ảnh cần khử nhiễu lên hoặc chạy Bước 1 trước.")
    if clean_file:
        clean = read_image(clean_file)
        if clean is None or clean.shape != noisy.shape:
            gr.Warning("Ảnh sạch không đọc được hoặc khác kích thước với ảnh đầu vào nên bị bỏ qua.")
            clean = None

    progress(0.3, desc="Đang khử nhiễu bằng NLM và Wavelet")
    nlm, wavelet = restore_image(noisy, strength)
    difference = None
    metrics = "Chưa có ảnh sạch đối chiếu để tính PSNR và SSIM."
    if clean is not None:
        difference = difference_map(clean, wavelet)
        lines = []
        for name, image in [("Ảnh đầu vào", noisy), ("NLM", nlm), ("Wavelet BayesShrink", wavelet)]:
            psnr, ssim = measure_quality(clean, image)
            lines.append(f"{name} đạt PSNR = {psnr:.2f} dB, SSIM = {ssim:.4f}")
        metrics = "\n".join(lines)

    return (
        noisy, nlm, wavelet, compare_center_patch([noisy, nlm, wavelet]), difference, metrics,
        wavelet,   # Trạng thái cho Bước 3
        None,      # Xóa ảnh hiệu ứng cũ của Bước 3
    )


# ---------------------------------------------------------------- Bước 3

def create_depth_effect(restored, focus_threshold, blur_size, softness, progress=gr.Progress()):
    if restored is None:
        raise gr.Error("Chưa có ảnh phục hồi từ Bước 2!")
    progress(0.3, desc="Đang ước lượng độ sâu")
    try:
        depth, mask, edges, bokeh = apply_depth_effect(
            restored, focus_threshold, blur_size, softness
        )
    except ModelNotAvailableError as error:
        raise gr.Error(str(error))
    return depth, mask, edges, bokeh, bokeh


def save_scene(restored, bokeh, name):
    if bokeh is None:
        raise gr.Error("Cần hoàn thành Bước 2 và Bước 3 trước khi lưu vào kho!")
    try:
        scene_id = archive.add_scene(restored, bokeh, name)
    except ModelNotAvailableError as error:
        raise gr.Error(str(error))
    return f"Đã lưu cảnh với mã `{scene_id}`. Kho hiện có {len(archive.records)} cảnh."


# ---------------------------------------------------------------- Bước 4

def search_scenes(query, source):
    message = None
    if not query.strip():
        message = "Câu mô tả tìm kiếm không được để trống."
    elif not archive.records:
        message = "Kho lưu trữ đang trống. Hãy xử lý và lưu ít nhất 1 cảnh trước."
    if message:
        gr.Warning(message)
        return [], message

    try:
        results = archive.search(query, source)
    except ModelNotAvailableError as error:
        raise gr.Error(str(error))
    gallery = [(path, f"{name}, {score:.4f}") for path, name, score in results]
    return gallery, f"Có {len(gallery)} cảnh, xếp từ giống nhất đến ít giống nhất."


def export_archive():
    return archive.export_zip()


def import_archive(zip_file):
    if not zip_file:
        raise gr.Error("Chưa chọn tệp .zip để khôi phục.")
    try:
        added = archive.import_zip(zip_file)
    except (zipfile.BadZipFile, KeyError):
        raise gr.Error("Tệp .zip không hợp lệ. Hãy chọn tệp được xuất từ ứng dụng này.")
    return f"Đã thêm {added} cảnh. Kho hiện có {len(archive.records)} cảnh."
