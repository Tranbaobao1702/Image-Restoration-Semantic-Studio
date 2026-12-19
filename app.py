import os

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache"))

import cv2
import gradio as gr
import numpy as np
from src.stitching import run_stitching
from src.restore import restore_denoising, add_synthetic_noise
from src.depth import apply_depth_effect
from src.search import SemanticArchive

archive = SemanticArchive()

def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None

def step1_handler(files, add_noise_demo, noise_sigma):
    if not files:
        raise gr.Error("Vui lòng tải lên từ 1 đến 3 ảnh cùng cảnh!")
    
    imgs_bgr = []
    for f in files[:3]:
        img = cv2.imread(f.name)
        if img is not None:
            if add_noise_demo:
                img = add_synthetic_noise(img, sigma=noise_sigma)
            imgs_bgr.append(img)

    if not imgs_bgr:
        raise gr.Error("Không đọc được định dạng ảnh hợp lệ.")

    ref_img = imgs_bgr[0]
    stitched, status, reason, vis_b, vis_a, warped, v_mask = run_stitching(imgs_bgr)

    status_msg = f"**Trạng thái:** `{status.upper()}` — {reason}"
    if status == "rejected":
        gr.Warning(f"Ghép ảnh thất bại: {reason}. Bạn có thể bấm nút 'Dùng ảnh tham chiếu' để tiếp tục.")
        return (
            status_msg, bgr2rgb(vis_b), bgr2rgb(vis_a), bgr2rgb(warped), v_mask, None,
            ref_img, None, gr.update(visible=True)
        )

    return (
        status_msg, bgr2rgb(vis_b), bgr2rgb(vis_a), bgr2rgb(warped), v_mask, bgr2rgb(stitched),
        ref_img, stitched, gr.update(visible=False)
    )

def fallback_use_ref(ref_img):
    if ref_img is None:
        raise gr.Error("Không có ảnh tham chiếu.")
    return "**Trạng thái:** `FALLBACK` — Đã chuyển sang dùng ảnh tham chiếu đầu tiên.", bgr2rgb(ref_img), ref_img, gr.update(visible=False)

def step2_handler(stitched_bgr, clean_file, strength):
    if stitched_bgr is None:
        raise gr.Error("Chưa có ảnh đầu vào từ Bước 1!")
    clean_bgr = cv2.imread(clean_file.name) if clean_file is not None else None
    base_bgr, adv_bgr, patch_cmp, diff_map, metrics = restore_denoising(stitched_bgr, clean_bgr, strength)
    return bgr2rgb(base_bgr), bgr2rgb(adv_bgr), bgr2rgb(patch_cmp), bgr2rgb(diff_map), metrics, adv_bgr

def step3_handler(restored_bgr, focus_thresh, blur_intensity, softness):
    if restored_bgr is None:
        raise gr.Error("Chưa có ảnh phục hồi từ Bước 2!")
    depth_vis, mask_vis, edge_vis, bokeh_bgr = apply_depth_effect(restored_bgr, focus_thresh, blur_intensity, softness)
    return bgr2rgb(depth_vis), mask_vis, bgr2rgb(edge_vis), bgr2rgb(bokeh_bgr), bokeh_bgr

def save_to_archive_handler(restored_bgr, bokeh_bgr, scene_name):
    if restored_bgr is None or bokeh_bgr is None:
        raise gr.Error("Cần hoàn thành Bước 2 và Bước 3 trước khi lưu vào bộ sưu tập!")
    sid = archive.add_scene(restored_bgr, bokeh_bgr, scene_name)
    return f"Đã lưu cảnh vào bộ sưu tập (ID: `{sid}`). Tổng số cảnh hiện có: {len(archive.records)}."

def search_handler(query, search_target):
    gallery, msg = archive.search(query, search_on=search_target)
    if gallery is None:
        gr.Warning(msg)
        return [], msg
    return gallery, msg

with gr.Blocks(title="Intelligent Media Restoration & Semantic Archiving Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Intelligent Media Restoration & Semantic Archiving Studio")
    gr.Markdown("**Ngôn ngữ truy vấn hỗ trợ:** Tiếng Việt, Tiếng Anh (Multilingual CLIP).")

    # State lưu trữ ảnh xuyên suốt 4 bước
    state_ref_bgr = gr.State(None)
    state_stitched_bgr = gr.State(None)
    state_restored_bgr = gr.State(None)
    state_bokeh_bgr = gr.State(None)

    with gr.Tabs():
        # --- TAB 1: CĂN CHỈNH & HỢP NHẤT ---
        with gr.Tab("Bước 1: Căn chỉnh & Hợp nhất"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_files = gr.File(file_count="multiple", file_types=["image"], label="Tải lên 1 đến 3 ảnh cùng cảnh")
                    add_noise_chk = gr.Checkbox(label="[Chế độ Demo] Thêm nhiễu Gaussian giả lập vào ảnh đầu vào", value=False)
                    noise_slider = gr.Slider(5, 50, value=25, step=5, label="Mức nhiễu giả lập (Sigma)")
                    btn_step1 = gr.Button("1. Chạy Căn chỉnh & Ghép ảnh", variant="primary")
                    btn_fallback = gr.Button("Tiếp tục chỉ với ảnh tham chiếu (Khi bị Rejected)", visible=False, variant="secondary")
                    status_out = gr.Markdown("Trạng thái: Chờ dữ liệu...")
                with gr.Column(scale=2):
                    with gr.Row():
                        img_matches_before = gr.Image(label="Cặp điểm trước lọc")
                        img_matches_after = gr.Image(label="Cặp điểm Inlier sau RANSAC")
                    with gr.Row():
                        img_warped = gr.Image(label="Ảnh sau biến đổi (Warp)")
                        img_valid_mask = gr.Image(label="Vùng pixel hợp lệ")
                    img_stitched_out = gr.Image(label="Ảnh ghép hoàn chỉnh (Đầu ra Bước 1)")

        # --- TAB 2: PHỤC HỒI ẢNH (KHỬ NHIỄU) ---
        with gr.Tab("Bước 2: Phục hồi ảnh (Khử nhiễu)"):
            with gr.Row():
                with gr.Column(scale=1):
                    clean_gt_file = gr.File(file_count="single", file_types=["image"], label="(Tùy chọn) Tải ảnh sạch gốc để tính PSNR/SSIM & Ảnh sai khác")
                    denoise_strength = gr.Slider(3, 25, value=10, step=1, label="Cường độ khử nhiễu")
                    btn_step2 = gr.Button("2. Chạy Khử nhiễu", variant="primary")
                    metrics_out = gr.Textbox(label="Đánh giá chất lượng (PSNR / SSIM)", lines=4)
                with gr.Column(scale=2):
                    with gr.Row():
                        img_base_out = gr.Image(label="Phương pháp cổ điển (Non-Local Means)")
                        img_adv_out = gr.Image(label="Phương pháp nâng cao (Đầu ra Bước 2)")
                    with gr.Row():
                        img_patch_out = gr.Image(label="So sánh chi tiết Zoom-in (Nhiễu | Cổ điển | Nâng cao)")
                        img_diff_out = gr.Image(label="Ảnh sai khác so với ảnh sạch (Heatmap)")

        # --- TAB 3: XỬ LÝ THEO CHIỀU SÂU ---
        with gr.Tab("Bước 3: Xử lý theo chiều sâu"):
            with gr.Row():
                with gr.Column(scale=1):
                    focus_slider = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng lấy nét chủ thể (Gần -> Xa)")
                    blur_slider = gr.Slider(1, 61, value=25, step=2, label="Cường độ làm mờ hậu cảnh")
                    softness_slider = gr.Slider(3, 81, value=31, step=2, label="Độ mượt chuyển biên (Soft Mask)")
                    btn_step3 = gr.Button("3. Tạo hiệu ứng chiều sâu", variant="primary")
                    scene_name_in = gr.Textbox(label="Tên gợi nhớ cho cảnh này", placeholder="VD: Góc bàn làm việc buổi sáng")
                    btn_save_archive = gr.Button("Lưu ảnh phục hồi & hiệu ứng vào Kho tìm kiếm", variant="secondary")
                    save_status_out = gr.Markdown("")
                with gr.Column(scale=2):
                    with gr.Row():
                        img_depth_map = gr.Image(label="Bản đồ độ sâu (Depth Map)")
                        img_soft_mask = gr.Image(label="Vùng chọn mềm (Soft Mask)")
                    with gr.Row():
                        img_edge_vis = gr.Image(label="Biên đối tượng")
                        img_bokeh_out = gr.Image(label="Ảnh có hiệu ứng chiều sâu (Đầu ra Bước 3)")

        # --- TAB 4: TÌM ẢNH BẰNG CÂU MÔ TẢ ---
        with gr.Tab("Bước 4: Tìm ảnh bằng câu mô tả"):
            with gr.Row():
                with gr.Column(scale=1):
                    query_in = gr.Textbox(label="Nhập câu mô tả (Tiếng Việt hoặc Tiếng Anh)", placeholder="VD: chiếc cốc trên bàn gỗ...")
                    search_target_radio = gr.Radio(
                        choices=[("Ảnh đã phục hồi (Mặc định)", "restored"), ("Ảnh có hiệu ứng chiều sâu", "bokeh")],
                        value="restored", label="Nguồn lập chỉ mục tìm kiếm"
                    )
                    btn_search = gr.Button("4. Tìm kiếm cảnh", variant="primary")
                    search_status = gr.Markdown("")
                    gr.Markdown("---")
                    gr.Markdown("### Quản lý & Sao lưu Chỉ mục")
                    btn_export = gr.Button("Xuất bộ sưu tập & Chỉ mục (.zip)")
                    export_file_out = gr.File(label="Tải file sao lưu tại đây")
                    import_file_in = gr.File(file_types=[".zip"], label="Tải lên file .zip để dựng lại chỉ mục")
                    btn_import = gr.Button("Khôi phục chỉ mục từ file .zip")
                    import_status = gr.Markdown("")
                with gr.Column(scale=2):
                    gallery_out = gr.Gallery(label="Kết quả tìm kiếm (Sắp xếp theo độ tương đồng)", columns=2, height="auto")

    # Kết nối sự kiện
    btn_step1.click(
        step1_handler,
        inputs=[input_files, add_noise_chk, noise_slider],
        outputs=[status_out, img_matches_before, img_matches_after, img_warped, img_valid_mask, img_stitched_out, state_ref_bgr, state_stitched_bgr, btn_fallback]
    )
    btn_fallback.click(
        fallback_use_ref,
        inputs=[state_ref_bgr],
        outputs=[status_out, img_stitched_out, state_stitched_bgr, btn_fallback]
    )
    btn_step2.click(
        step2_handler,
        inputs=[state_stitched_bgr, clean_gt_file, denoise_strength],
        outputs=[img_base_out, img_adv_out, img_patch_out, img_diff_out, metrics_out, state_restored_bgr]
    )
    btn_step3.click(
        step3_handler,
        inputs=[state_restored_bgr, focus_slider, blur_slider, softness_slider],
        outputs=[img_depth_map, img_soft_mask, img_edge_vis, img_bokeh_out, state_bokeh_bgr]
    )
    btn_save_archive.click(
        save_to_archive_handler,
        inputs=[state_restored_bgr, state_bokeh_bgr, scene_name_in],
        outputs=[save_status_out]
    )
    btn_search.click(
        search_handler,
        inputs=[query_in, search_target_radio],
        outputs=[gallery_out, search_status]
    )
    btn_export.click(lambda: archive.export_zip(), outputs=[export_file_out])
    btn_import.click(lambda f: archive.import_zip(f.name if f else None), inputs=[import_file_in], outputs=[import_status])

if __name__ == "__main__":
    demo.launch()