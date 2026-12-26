"""Gom toàn bộ mã trong src/ và app.py thành một tệp final_project.ipynb chạy độc lập.

Chạy lại sau mỗi lần sửa mã: python tools/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT / "final_project.ipynb"

# Thứ tự này bảo đảm hàm được định nghĩa trước khi mô-đun sau dùng tới
MODULES = [
    ("image_io.py", "Đọc và ghi ảnh"),
    ("models.py", "Nạp mô hình"),
    ("stitching.py", "Bước 1. Căn chỉnh và hợp nhất"),
    ("restore.py", "Bước 2. Phục hồi ảnh khử nhiễu"),
    ("depth.py", "Bước 3. Xử lý theo chiều sâu"),
    ("search.py", "Bước 4. Tìm ảnh bằng câu mô tả"),
]

INTRO = """# Intelligent Media Restoration & Semantic Archiving Studio

Notebook này chứa toàn bộ các hàm của dự án và chạy độc lập, không cần thư mục `src/`.
Chọn **Run All** để chạy trọn bốn bước.

Để thử ảnh khác, sửa `IMAGE_FILES` trong ô "Chọn ảnh đầu vào" rồi chạy lại từ ô đó.

Tệp này do `tools/build_notebook.py` sinh ra từ mã nguồn. Hãy sửa mã trong `src/` rồi chạy lại kịch bản đó."""

INSTALL = """# Bỏ dấu # ở dòng dưới nếu máy chưa cài thư viện
# %pip install -r requirements.txt"""

SHOW = '''import matplotlib.pyplot as plt


def show(images, titles):
    """Hiển thị các ảnh trên một hàng. Bỏ qua ảnh không có."""
    pairs = [(image, title) for image, title in zip(images, titles) if image is not None]
    plt.figure(figsize=(5 * len(pairs), 5))
    for position, (image, title) in enumerate(pairs, start=1):
        plt.subplot(1, len(pairs), position)
        plt.imshow(image, cmap="gray")
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    plt.show()'''

INPUT = '''IMAGE_FILES = sorted(Path("input/stitching").glob("*.jpg"))   # 1 đến 3 ảnh cùng cảnh
SCENE_NAME = "Tượng"
QUERIES = ["tượng nhân vật đội mũ", "a figure of a man wearing a hat"]

ADD_NOISE = True          # Cộng nhiễu giả lập để đo được PSNR và SSIM
NOISE_SIGMA = 25
STRENGTH = 1.0            # Cường độ khử nhiễu so với mức nhiễu ước lượng
FOCUS_THRESHOLD = 0.4     # Càng cao càng chỉ giữ vật ở gần
BLUR_SIZE = 25            # Số lẻ
SOFTNESS = 31             # Số lẻ

images = [read_image(path) for path in IMAGE_FILES]
show(images, [path.name for path in IMAGE_FILES])'''

STEP1 = '''result = run_stitching(images)
print(result.status.upper(), result.message)
show([result.matches_before, result.matches_after], ["Trước lọc RANSAC", "Sau RANSAC"])
show([result.overlay, result.valid_mask, result.image],
     ["Ảnh chồng sau biến đổi", "Vùng điểm ảnh hợp lệ", "Ảnh ghép"])

# Ghép thất bại thì chỉ dùng ảnh tham chiếu đầu tiên
stitched = result.image if result.status == "accepted" else images[0]'''

STEP2 = '''noisy = add_gaussian_noise(stitched, NOISE_SIGMA) if ADD_NOISE else stitched
nlm, wavelet = restore_image(noisy, STRENGTH)
show([noisy, nlm, wavelet], ["Ảnh đầu vào", "NLM", "Wavelet BayesShrink"])
show([compare_center_patch([noisy, nlm, wavelet])], ["Vùng giữa phóng to: đầu vào, NLM, Wavelet"])

if ADD_NOISE:
    for name, image in [("Ảnh đầu vào", noisy), ("NLM", nlm), ("Wavelet", wavelet)]:
        psnr, ssim = measure_quality(stitched, image)
        print(f"{name}: PSNR = {psnr:.2f} dB, SSIM = {ssim:.4f}")
    show([difference_map(stitched, wavelet)], ["Bản đồ sai khác của Wavelet"])'''

STEP3 = '''depth_map, soft_mask, edges, bokeh = apply_depth_effect(
    wavelet, FOCUS_THRESHOLD, BLUR_SIZE, SOFTNESS
)
show([depth_map, soft_mask, edges, bokeh],
     ["Bản đồ độ sâu", "Mặt nạ mềm", "Biên đối tượng", "Ảnh có hiệu ứng"])'''

STEP4 = '''# Kho riêng của notebook, tách với kho của ứng dụng web
archive = SemanticArchive("archive/notebook")
archive.add_scene(wavelet, bokeh, SCENE_NAME)

for query in QUERIES:
    print(query)
    results = archive.search(query)
    for path, name, score in results:
        print(f"  {score:.4f}  {name}")
    show([read_image(path) for path, _, _ in results],
         [f"{name}, {score:.4f}" for _, name, score in results])'''

LAUNCH = '''build_app().launch(theme=gr.themes.Soft(), css=CSS)'''


def module_code(path):
    """Lấy mã của một mô-đun, bỏ các lệnh nạp từ src vì mọi hàm đã nằm chung notebook."""
    lines = []
    inside_import = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("from src"):
            inside_import = line.endswith("(")
        elif inside_import:
            inside_import = line != ")"
        else:
            lines.append(line)
    return "\n".join(lines).strip()


def app_code():
    """Lấy mã giao diện, bỏ phần chỉ dùng khi chạy app.py trực tiếp."""
    code = module_code(PROJECT / "app.py").replace("handlers.", "")
    start = code.index("import gradio as gr")
    end = code.index('if __name__ == "__main__":')
    return code[start:end].strip()


def main():
    cells = [new_markdown_cell(INTRO), new_code_cell(INSTALL)]
    cells.append(new_markdown_cell("# Phần 1. Các hàm xử lý"))
    for filename, title in MODULES:
        cells.append(new_markdown_cell(f"## {title}"))
        cells.append(new_code_cell(module_code(PROJECT / "src" / filename)))

    cells.append(new_markdown_cell("# Phần 2. Chạy thử bốn bước"))
    cells.append(new_code_cell(SHOW))
    for title, code in [
        ("Chọn ảnh đầu vào", INPUT),
        ("Chạy Bước 1", STEP1),
        ("Chạy Bước 2", STEP2),
        ("Chạy Bước 3", STEP3),
        ("Chạy Bước 4", STEP4),
    ]:
        cells.append(new_markdown_cell(f"## {title}"))
        cells.append(new_code_cell(code))

    cells.append(new_markdown_cell("# Phần 3. Giao diện web\n\nÔ cuối cùng mở ứng dụng ngay trong notebook."))
    cells.append(new_code_cell(module_code(PROJECT / "src" / "handlers.py")))
    cells.append(new_code_cell(app_code()))
    cells.append(new_code_cell(LAUNCH))

    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number}"   # Mã cố định để git không báo thay đổi giả
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.validate(notebook)
    nbformat.write(notebook, OUTPUT)
    print("Đã ghi", OUTPUT)


if __name__ == "__main__":
    main()
