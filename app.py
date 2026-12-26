"""Giao diện web 4 bước. Phần xử lý nằm trong thư mục src/."""
import os
from pathlib import Path

# Dùng bộ nhớ đệm mô hình trong dự án nếu có. Phải đặt trước khi nạp gradio và transformers.
LOCAL_CACHE = Path(__file__).parent / "hf_cache"
if LOCAL_CACHE.is_dir():
    os.environ.setdefault("HF_HOME", str(LOCAL_CACHE))

import gradio as gr

from src import handlers

# Giới hạn chiều cao ảnh dọc. Khung kết quả tìm kiếm có ba cột, ô ảnh tỷ lệ 4:3, không cuộn
CSS = """
.image-container img { max-height: 380px; object-fit: contain; }
#search-results .grid-container { grid-template-columns: repeat(3, 1fr) !important; padding-top: 36px; }
#search-results .thumbnail-lg { aspect-ratio: 4 / 3; }
#search-results .grid-wrap { max-height: none; overflow: visible; }
"""


def build_stitch_tab(reference, step2_input, clean, restored, bokeh):
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(
                file_count="multiple", file_types=["image"], label="Tải lên 1 đến 3 ảnh cùng cảnh"
            )
            add_noise = gr.Checkbox(label="Cộng nhiễu Gaussian giả lập sau khi ghép để thử Bước 2")
            sigma = gr.Slider(5, 50, value=25, step=5, label="Mức nhiễu giả lập sigma")
            run_button = gr.Button("1. Chạy căn chỉnh và ghép ảnh", variant="primary")
            reference_button = gr.Button("Tiếp tục chỉ với ảnh tham chiếu", visible=False)
            status = gr.Markdown("Trạng thái đang chờ dữ liệu.")
        with gr.Column(scale=2):
            with gr.Row():
                matches_before = gr.Image(label="Cặp điểm trước khi lọc")
                matches_after = gr.Image(label="Cặp điểm sau khi lọc")
            with gr.Row():
                overlay = gr.Image(label="Ảnh chồng sau biến đổi")
                valid_mask = gr.Image(label="Vùng điểm ảnh hợp lệ")
            stitched = gr.Image(label="Ảnh ghép hoàn chỉnh ở Bước 1")

    run_button.click(
        handlers.stitch_images,
        inputs=[files, add_noise, sigma],
        outputs=[
            status, matches_before, matches_after, overlay, valid_mask, stitched,
            reference_button, reference, step2_input, clean, restored, bokeh,
        ],
    )
    reference_button.click(
        handlers.use_reference_image,
        inputs=[reference, add_noise, sigma],
        outputs=[status, stitched, reference_button, step2_input, clean],
    )
    return run_button, reference_button


def build_restore_tab(step2_input, clean, restored, bokeh):
    with gr.Row():
        with gr.Column(scale=1):
            noisy_file = gr.File(
                file_types=["image"], label="Ảnh nhiễu, bỏ trống thì lấy từ Bước 1", height=165
            )
            clean_file = gr.File(
                file_types=["image"], label="Ảnh sạch để đối chiếu, không bắt buộc", height=165
            )
            strength = gr.Slider(
                0.5, 1.5, value=1.0, step=0.1, label="Cường độ khử nhiễu so với mức nhiễu ước lượng"
            )
            run_button = gr.Button("2. Chạy khử nhiễu", variant="primary")
            metrics = gr.Textbox(label="Chỉ số đánh giá PSNR và SSIM", lines=4)
        with gr.Column(scale=2):
            with gr.Row():
                noisy = gr.Image(label="Ảnh đầu vào")
                nlm = gr.Image(label="NLM")
                wavelet = gr.Image(label="Wavelet")
            with gr.Row():
                patches = gr.Image(label="Phóng to: đầu vào, NLM, Wavelet")
                difference = gr.Image(label="Sai khác của Wavelet")

    run_button.click(
        handlers.denoise_image,
        inputs=[step2_input, clean, noisy_file, clean_file, strength],
        outputs=[noisy, nlm, wavelet, patches, difference, metrics, restored, bokeh],
    )
    return noisy_file, clean_file


def build_depth_tab(restored, bokeh):
    with gr.Row():
        with gr.Column(scale=1):
            focus_threshold = gr.Slider(
                0.1, 0.9, value=0.4, step=0.05, label="Ngưỡng lấy nét, càng cao càng chỉ giữ vật ở gần"
            )
            blur_size = gr.Slider(1, 61, value=25, step=2, label="Cường độ làm mờ hậu cảnh")
            softness = gr.Slider(3, 81, value=31, step=2, label="Độ mượt mép của mặt nạ mềm")
            run_button = gr.Button("3. Tạo hiệu ứng chiều sâu", variant="primary")
            name = gr.Textbox(
                label="Tên gợi nhớ cho cảnh này", placeholder="Ví dụ như góc bàn làm việc buổi sáng"
            )
            save_button = gr.Button("Lưu ảnh phục hồi và ảnh hiệu ứng vào kho tìm kiếm")
            save_status = gr.Markdown()
        with gr.Column(scale=2):
            with gr.Row():
                depth_map = gr.Image(label="Bản đồ độ sâu tương đối")
                soft_mask = gr.Image(label="Mặt nạ mềm")
            with gr.Row():
                edges = gr.Image(label="Biên đối tượng")
                effect = gr.Image(label="Ảnh có hiệu ứng chiều sâu ở Bước 3")

    run_button.click(
        handlers.create_depth_effect,
        inputs=[restored, focus_threshold, blur_size, softness],
        outputs=[depth_map, soft_mask, edges, effect, bokeh],
    )
    run_button.click(lambda: "", outputs=save_status)   # Xóa thông báo lưu của cảnh trước
    save_button.click(handlers.save_scene, inputs=[restored, bokeh, name], outputs=save_status)


def build_search_tab():
    with gr.Row():
        with gr.Column(scale=1):
            query = gr.Textbox(
                label="Nhập câu mô tả bằng tiếng Việt hoặc tiếng Anh",
                placeholder="Ví dụ như chiếc cốc trên bàn gỗ",
            )
            source = gr.Radio(
                [("Ảnh đã phục hồi (mặc định)", "restored"), ("Ảnh có hiệu ứng chiều sâu", "bokeh")],
                value="restored", label="Tìm trên",
            )
            search_button = gr.Button("4. Tìm kiếm cảnh", variant="primary")
            search_status = gr.Markdown()
        with gr.Column(scale=2):
            gallery = gr.Gallery(
                label="Kết quả tìm kiếm kèm điểm tương đồng", columns=3, object_fit="contain",
                height="auto", elem_id="search-results",
            )
    with gr.Accordion("Sao lưu và khôi phục kho ảnh", open=False), gr.Row():
        with gr.Column():
            export_button = gr.Button("Xuất kho ảnh và chỉ mục ra tệp .zip")
            export_file = gr.File(label="Tải tệp sao lưu .zip tại đây", height=165)
        with gr.Column():
            import_button = gr.Button("Khôi phục chỉ mục từ tệp .zip")
            import_file = gr.File(
                file_types=[".zip"], label="Tải lên tệp .zip để dựng lại chỉ mục", height=165
            )
            import_status = gr.Markdown()

    search_button.click(
        handlers.search_scenes, inputs=[query, source], outputs=[gallery, search_status]
    )
    export_button.click(handlers.export_archive, outputs=export_file)
    import_button.click(handlers.import_archive, inputs=import_file, outputs=import_status)


def build_app():
    with gr.Blocks(title="Intelligent Media Restoration & Semantic Archiving Studio") as demo:
        gr.Markdown("# Intelligent Media Restoration & Semantic Archiving Studio")
        gr.Markdown("Câu truy vấn hỗ trợ tiếng Việt và tiếng Anh.")

        # Ảnh truyền giữa các bước
        reference = gr.State()     # Ảnh đầu tiên, dùng khi ghép thất bại
        step2_input = gr.State()   # Đầu ra Bước 1
        clean = gr.State()         # Ảnh sạch, chỉ có khi cộng nhiễu giả lập
        restored = gr.State()      # Đầu ra Bước 2
        bokeh = gr.State()         # Đầu ra Bước 3

        with gr.Tab("Bước 1. Căn chỉnh và hợp nhất"):
            stitch_buttons = build_stitch_tab(reference, step2_input, clean, restored, bokeh)
        with gr.Tab("Bước 2. Phục hồi ảnh khử nhiễu"):
            restore_files = build_restore_tab(step2_input, clean, restored, bokeh)
        with gr.Tab("Bước 3. Xử lý theo chiều sâu"):
            build_depth_tab(restored, bokeh)
        with gr.Tab("Bước 4. Tìm ảnh bằng câu mô tả"):
            build_search_tab()

        # Chạy lại Bước 1 thì bỏ tệp đã tải ở Bước 2 để Bước 2 dùng ảnh mới
        for button in stitch_buttons:
            button.click(lambda: (None, None), outputs=restore_files)
    return demo


if __name__ == "__main__":
    build_app().launch(theme=gr.themes.Soft(), css=CSS)
