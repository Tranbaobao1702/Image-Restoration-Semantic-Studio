import os

_local_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_cache")
_default_hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
if "HF_HOME" not in os.environ and (os.path.isdir(_local_hf_cache) or not os.path.isdir(_default_hf_hub)):
    os.environ["HF_HOME"] = _local_hf_cache

import cv2
import gradio as gr
from src.stitching import run_stitching
from src.restore import restore_denoising, add_synthetic_noise
from src.depth import apply_depth_effect, ModelNotAvailableError as DepthModelError
from src.search import SemanticArchive, ModelNotAvailableError as SearchModelError

archive = SemanticArchive()


def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def _read_file_path(file_obj):
    if file_obj is None:
        return None
    return file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", str(file_obj))


def step1_handler(files, add_noise_demo, noise_sigma):
    if not files:
        raise gr.Error("Vui lòng tải lên từ 1 đến 3 ảnh cùng cảnh!")

    imgs_bgr = []
    for f in files[:3]:
        fpath = _read_file_path(f)
        img = cv2.imread(fpath) if fpath else None
        if img is not None:
            imgs_bgr.append(img)

    if not imgs_bgr:
        raise gr.Error("Không đọc được định dạng ảnh hợp lệ.")

    ref_clean = imgs_bgr[0]
    stitched_clean, status, reason, vis_b, vis_a, warped, v_mask = run_stitching(imgs_bgr)

    if status == "rejected":
        status_msg = f"Trạng thái `{status.upper()}`. {reason}"
        gr.Warning(
            f"Ghép ảnh thất bại. {reason} Bạn có thể nhấn nút “Tiếp tục chỉ với ảnh tham chiếu” để đi tiếp."
        )
        return (
            status_msg, bgr2rgb(vis_b), bgr2rgb(vis_a), bgr2rgb(warped), v_mask, None,
            ref_clean, None, None, gr.update(visible=True)
        )

    if add_noise_demo:
        stitched_out = add_synthetic_noise(stitched_clean, sigma=noise_sigma, seed=42)
        auto_clean_bgr = stitched_clean
        status_msg = (
            f"Trạng thái `{status.upper()}`. {reason} "
            f"Đã cộng nhiễu Gaussian giả lập với sigma = {noise_sigma} lên khung ảnh ghép để thử nghiệm Bước 2."
        )
    else:
        stitched_out = stitched_clean
        auto_clean_bgr = None
        status_msg = f"Trạng thái `{status.upper()}`. {reason}"

    return (
        status_msg, bgr2rgb(vis_b), bgr2rgb(vis_a), bgr2rgb(warped), v_mask, bgr2rgb(stitched_out),
        ref_clean, stitched_out, auto_clean_bgr, gr.update(visible=False)
    )


def fallback_use_ref(ref_clean, add_noise_demo, noise_sigma):
    if ref_clean is None:
        raise gr.Error("Không có ảnh tham chiếu.")
    if add_noise_demo:
        ref_out = add_synthetic_noise(ref_clean, sigma=noise_sigma, seed=42)
        auto_clean = ref_clean
        msg = (
            f"Trạng thái `FALLBACK`. Đã chuyển sang dùng ảnh tham chiếu đầu tiên "
            f"kèm nhiễu Gaussian giả lập với sigma = {noise_sigma}."
        )
    else:
        ref_out = ref_clean
        auto_clean = None
        msg = "Trạng thái `FALLBACK`. Đã chuyển sang dùng ảnh tham chiếu đầu tiên."
    return msg, bgr2rgb(ref_out), ref_out, auto_clean, gr.update(visible=False)


def step2_handler(stitched_bgr, auto_clean_bgr, clean_file, strength):
    if stitched_bgr is None:
        raise gr.Error("Chưa có ảnh đầu vào từ Bước 1!")
    clean_path = _read_file_path(clean_file)
    clean_bgr = cv2.imread(clean_path) if clean_path else auto_clean_bgr
    base_bgr, adv_bgr, patch_cmp, diff_map, metrics = restore_denoising(stitched_bgr, clean_bgr, strength)
    return (
        bgr2rgb(stitched_bgr), bgr2rgb(base_bgr), bgr2rgb(adv_bgr),
        bgr2rgb(patch_cmp), bgr2rgb(diff_map), metrics, adv_bgr
    )


def step3_handler(restored_bgr, focus_thresh, blur_intensity, softness):
    if restored_bgr is None:
        raise gr.Error("Chưa có ảnh phục hồi từ Bước 2!")
    try:
        depth_vis, mask_vis, edge_vis, bokeh_bgr = apply_depth_effect(
            restored_bgr, focus_thresh, blur_intensity, softness
        )
    except DepthModelError as exc:
        raise gr.Error(str(exc))
    return bgr2rgb(depth_vis), mask_vis, bgr2rgb(edge_vis), bgr2rgb(bokeh_bgr), bokeh_bgr


def save_to_archive_handler(restored_bgr, bokeh_bgr, scene_name):
    if restored_bgr is None or bokeh_bgr is None:
        raise gr.Error("Cần hoàn thành Bước 2 và Bước 3 trước khi lưu vào bộ sưu tập!")
    try:
        sid = archive.add_scene(restored_bgr, bokeh_bgr, scene_name)
    except SearchModelError as exc:
        raise gr.Error(str(exc))
    return f"Đã lưu cảnh vào bộ sưu tập với mã `{sid}`. Tổng số cảnh hiện có là {len(archive.records)}."


def search_handler(query, search_target):
    try:
        gallery, msg = archive.search(query, search_on=search_target)
    except SearchModelError as exc:
        raise gr.Error(str(exc))
    if gallery is None:
        gr.Warning(msg)
        return [], msg
    return gallery, msg


def import_zip_handler(file_obj):
    fpath = _read_file_path(file_obj)
    msg = archive.import_zip(fpath)
    if not fpath or msg.startswith("Tệp"):
        gr.Warning(msg)
    return msg


with gr.Blocks(title="Intelligent Media Restoration & Semantic Archiving Studio") as demo:
    gr.Markdown("# Intelligent Media Restoration & Semantic Archiving Studio")
    gr.Markdown("Ngôn ngữ truy vấn hỗ trợ gồm tiếng Việt và tiếng Anh trên không gian chung CLIP ViT-B/32.")

    # Các biến trạng thái lưu ảnh xuyên suốt 4 bước
    state_ref_bgr = gr.State(None)
    state_stitched_bgr = gr.State(None)
    state_auto_clean_bgr = gr.State(None)
    state_restored_bgr = gr.State(None)
    state_bokeh_bgr = gr.State(None)

    with gr.Tabs():
        # TAB 1
        with gr.Tab("Bước 1. Căn chỉnh và hợp nhất"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_files = gr.File(
                        file_count="multiple", file_types=["image"], label="Tải lên 1 đến 3 ảnh cùng cảnh"
                    )
                    add_noise_chk = gr.Checkbox(
                        label="Chế độ thử nghiệm cộng nhiễu Gaussian giả lập sau khi ghép", value=False
                    )
                    noise_slider = gr.Slider(5, 50, value=25, step=5, label="Mức nhiễu giả lập sigma")
                    btn_step1 = gr.Button("1. Chạy căn chỉnh và ghép ảnh", variant="primary")
                    btn_fallback = gr.Button(
                        "Tiếp tục chỉ với ảnh tham chiếu", visible=False, variant="secondary"
                    )
                    status_out = gr.Markdown("Trạng thái đang chờ dữ liệu.")
                with gr.Column(scale=2):
                    with gr.Row():
                        img_matches_before = gr.Image(label="Cặp điểm khớp trước lọc RANSAC")
                        img_matches_after = gr.Image(label="Cặp điểm giữ lại sau RANSAC")
                    with gr.Row():
                        img_warped = gr.Image(label="Ảnh chồng sau biến đổi")
                        img_valid_mask = gr.Image(label="Mặt nạ vùng điểm ảnh hợp lệ")
                    img_stitched_out = gr.Image(label="Ảnh ghép hoàn chỉnh ở Bước 1")

        # TAB 2
        with gr.Tab("Bước 2. Phục hồi ảnh khử nhiễu"):
            with gr.Row():
                with gr.Column(scale=1):
                    clean_gt_file = gr.File(
                        file_count="single", file_types=["image"],
                        label="Tải ảnh sạch gốc tùy chọn để tính PSNR, SSIM và bản đồ sai khác"
                    )
                    denoise_strength = gr.Slider(3, 25, value=10, step=1, label="Cường độ khử nhiễu h")
                    btn_step2 = gr.Button("2. Chạy khử nhiễu", variant="primary")
                    metrics_out = gr.Textbox(label="Chỉ số đánh giá PSNR và SSIM", lines=4)
                with gr.Column(scale=2):
                    with gr.Row():
                        img_noisy_out = gr.Image(label="Ảnh đầu vào cần khử nhiễu")
                        img_base_out = gr.Image(label="Phương pháp cơ sở NLM")
                        img_adv_out = gr.Image(label="Phương pháp Wavelet BayesShrink")
                    with gr.Row():
                        img_patch_out = gr.Image(
                            label="Vùng chi tiết trung tâm phóng to gồm ảnh nhiễu, NLM và Wavelet BayesShrink"
                        )
                        img_diff_out = gr.Image(label="Bản đồ sai khác so với ảnh sạch")

        # TAB 3
        with gr.Tab("Bước 3. Xử lý theo chiều sâu"):
            with gr.Row():
                with gr.Column(scale=1):
                    focus_slider = gr.Slider(
                        0.1, 0.9, value=0.5, step=0.05, label="Ngưỡng lấy nét chủ thể từ gần đến xa"
                    )
                    blur_slider = gr.Slider(1, 61, value=25, step=2, label="Cường độ làm mờ hậu cảnh")
                    softness_slider = gr.Slider(3, 81, value=31, step=2, label="Độ mượt chuyển biên mặt nạ mềm")
                    btn_step3 = gr.Button("3. Tạo hiệu ứng chiều sâu", variant="primary")
                    scene_name_in = gr.Textbox(
                        label="Tên gợi nhớ cho cảnh này", placeholder="Ví dụ như góc bàn làm việc buổi sáng"
                    )
                    btn_save_archive = gr.Button(
                        "Lưu ảnh phục hồi và ảnh hiệu ứng vào kho tìm kiếm", variant="secondary"
                    )
                    save_status_out = gr.Markdown("")
                with gr.Column(scale=2):
                    with gr.Row():
                        img_depth_map = gr.Image(label="Bản đồ độ sâu tương đối")
                        img_soft_mask = gr.Image(label="Mặt nạ mềm")
                    with gr.Row():
                        img_edge_vis = gr.Image(label="Biên đối tượng")
                        img_bokeh_out = gr.Image(label="Ảnh có hiệu ứng chiều sâu ở Bước 3")

        # TAB 4
        with gr.Tab("Bước 4. Tìm ảnh bằng câu mô tả"):
            with gr.Row():
                with gr.Column(scale=1):
                    query_in = gr.Textbox(
                        label="Nhập câu mô tả bằng tiếng Việt hoặc tiếng Anh",
                        placeholder="Ví dụ như chiếc cốc trên bàn gỗ"
                    )
                    search_target_radio = gr.Radio(
                        choices=[
                            ("Ảnh đã phục hồi mặc định", "restored"),
                            ("Ảnh có hiệu ứng chiều sâu", "bokeh")
                        ],
                        value="restored", label="Nguồn lập chỉ mục tìm kiếm"
                    )
                    btn_search = gr.Button("4. Tìm kiếm cảnh", variant="primary")
                    search_status = gr.Markdown("")
                    gr.Markdown("---")
                    gr.Markdown("### Quản lý và sao lưu chỉ mục")
                    btn_export = gr.Button("Xuất bộ sưu tập và chỉ mục ra tệp .zip")
                    export_file_out = gr.File(label="Tải tệp sao lưu .zip tại đây")
                    import_file_in = gr.File(file_types=[".zip"], label="Tải lên tệp .zip để dựng lại chỉ mục")
                    btn_import = gr.Button("Khôi phục chỉ mục từ tệp .zip")
                    import_status = gr.Markdown("")
                with gr.Column(scale=2):
                    gallery_out = gr.Gallery(
                        label="Kết quả tìm kiếm sắp xếp theo độ tương đồng", columns=2, height="auto"
                    )

    btn_step1.click(
        step1_handler,
        inputs=[input_files, add_noise_chk, noise_slider],
        outputs=[
            status_out, img_matches_before, img_matches_after, img_warped, img_valid_mask,
            img_stitched_out, state_ref_bgr, state_stitched_bgr, state_auto_clean_bgr, btn_fallback
        ]
    )
    btn_fallback.click(
        fallback_use_ref,
        inputs=[state_ref_bgr, add_noise_chk, noise_slider],
        outputs=[status_out, img_stitched_out, state_stitched_bgr, state_auto_clean_bgr, btn_fallback]
    )
    btn_step2.click(
        step2_handler,
        inputs=[state_stitched_bgr, state_auto_clean_bgr, clean_gt_file, denoise_strength],
        outputs=[
            img_noisy_out, img_base_out, img_adv_out,
            img_patch_out, img_diff_out, metrics_out, state_restored_bgr
        ]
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
    btn_import.click(import_zip_handler, inputs=[import_file_in], outputs=[import_status])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
