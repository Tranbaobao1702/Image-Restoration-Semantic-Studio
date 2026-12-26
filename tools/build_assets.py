"""Chạy các ảnh trong input/ qua từng bước rồi sinh hình và số liệu cho báo cáo.

Chạy từ thư mục gốc dự án: python tools/build_assets.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT / "input"
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MACROS_FILE = PROJECT / "report" / "macros.tex"
MAX_FIGURE_SIDE = 1400

if (PROJECT / "hf_cache").is_dir():
    os.environ.setdefault("HF_HOME", str(PROJECT / "hf_cache"))

sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))

import numpy as np
from PIL import Image

from src import depth, restore, stitching
from src.image_io import read_image
from src.search import SemanticArchive

NOISE_SIGMA = 25
KEYBOARD_QUERY = "bàn phím máy tính"


def load_input(name):
    return read_image(INPUT_DIR / name)


def save_figure(name, image):
    """Lưu một ảnh kết quả, không thêm chữ hay khung. Tên và chú thích do LaTeX ghi."""
    figure = Image.fromarray(image)
    figure.thumbnail((MAX_FIGURE_SIDE, MAX_FIGURE_SIDE), Image.Resampling.LANCZOS)
    figure.save(FIGURES_DIR / f"{name}.jpg", quality=92)


def number(value, digits=2):
    """Viết số theo kiểu Việt Nam, dùng dấu phẩy thập phân."""
    return f"{value:.{digits}f}".replace(".", ",")


def full_mask(image):
    return np.full(image.shape[:2], 255, dtype=np.uint8)


def crop(image, top, left, height, width):
    return image[top:top + height, left:left + width]


# ---------------------------------------------------------------- Bước 1

def run_step1():
    """Ghép ba ảnh tượng. Lượt thứ hai chạy từng hàm để lưu mọi kết quả trung gian."""
    images = [load_input(f"stitching/anh{i}.jpg") for i in (1, 2, 3)]
    for i, image in enumerate(images, start=1):
        save_figure(f"step1_input_{i}", image)

    first = stitching.stitch_pair(images[0], full_mask(images[0]), images[1])
    assert first.status == "accepted", first.message
    kept_1, matched_1 = re.search(r"(\d+)/(\d+)", first.message).groups()

    reference, moving = first.image, images[2]
    points_ref, points_mov, matches = stitching.match_features(reference, first.valid_mask, moving)
    homography, inliers = stitching.estimate_homography(points_ref, points_mov, matches)
    shown = matches[:stitching.MAX_DRAWN_MATCHES]
    save_figure("step1_matches_before", stitching.draw_matches(
        reference, points_ref, moving, points_mov, shown, (0, 180, 255)))
    save_figure("step1_matches_after", stitching.draw_matches(
        reference, points_ref, moving, points_mov, inliers, (0, 255, 0)))

    warped = stitching.warp_to_common_canvas(reference, first.valid_mask, moving, homography)
    ref, ref_mask, mov, mov_mask = warped
    valid_mask = np.maximum(ref_mask, mov_mask)
    blended = stitching.feather_blend(*warped)
    stitched = stitching.crop_empty_border(blended, valid_mask)
    save_figure("step1_warped_reference", ref)
    save_figure("step1_warped_moving", mov)
    save_figure("step1_overlay", stitching.make_overlay(*warped))
    save_figure("step1_valid_mask", valid_mask)
    save_figure("step1_blended", blended)
    save_figure("step1_stitched", stitched)

    numbers = {
        "PairOneInliers": kept_1, "PairOneGood": matched_1,
        "PairTwoInliers": len(inliers), "PairTwoGood": len(matches),
        "CanvasW": blended.shape[1], "CanvasH": blended.shape[0],
        "CropW": stitched.shape[1], "CropH": stitched.shape[0],
    }
    return stitched, numbers


# ---------------------------------------------------------------- Bước 2

def measure_methods(macro, clean, noisy):
    """Khử nhiễu bằng hai phương pháp, trả về hai ảnh và PSNR, SSIM của chúng."""
    nlm, wavelet = restore.restore_image(noisy)
    numbers = {}
    for name, image in [("Nlm", nlm), ("Wavelet", wavelet)]:
        psnr, ssim = restore.measure_quality(clean, image)
        numbers[f"Psnr{macro}{name}"], numbers[f"Ssim{macro}{name}"] = number(psnr), number(ssim, 4)
    return nlm, wavelet, numbers


def run_step2():
    """Cộng nhiễu giả lập vào ảnh gốc rồi khử bằng hai phương pháp."""
    clean = load_input("restore/origin.jpg")
    noisy = restore.add_gaussian_noise(clean, NOISE_SIGMA)
    nlm, wavelet, numbers = measure_methods("", clean, noisy)

    images = {"clean": clean, "noisy": noisy, "nlm": nlm, "wavelet": wavelet}
    patches = np.hsplit(restore.compare_center_patch(list(images.values())), 4)
    for (name, image), patch in zip(images.items(), patches):
        save_figure(f"step2_{name}", image)
        save_figure(f"step2_{name}_zoom", patch)
    save_figure("step2_difference_nlm", restore.difference_map(clean, nlm))
    save_figure("step2_difference_wavelet", restore.difference_map(clean, wavelet))

    psnr, ssim = restore.measure_quality(clean, noisy)
    return wavelet, {"PsnrNoisy": number(psnr), "SsimNoisy": number(ssim, 4), **numbers}


# ---------------------------------------------------------------- Bước 3

def run_step3(restored):
    """Tạo hiệu ứng trên ảnh đã phục hồi và lưu mọi kết quả trung gian."""
    depth_map = depth.estimate_depth(restored)
    hard_mask, soft_mask = depth.make_masks(depth_map, 0.4, 31)
    effects = {size: depth.blur_background(restored, soft_mask, size) for size in (9, 25, 61)}
    save_figure("step3_input", restored)
    save_figure("step3_depth", depth.colorize_depth(depth_map))
    save_figure("step3_hard_mask", (hard_mask * 255).astype(np.uint8))
    save_figure("step3_soft_mask", (soft_mask * 255).astype(np.uint8))
    save_figure("step3_edges", depth.draw_edges(restored, hard_mask))
    save_figure("step3_effect", effects[25])
    for size in (9, 61):
        save_figure(f"step3_blur_{size}", crop(effects[size], 380, 650, 720, 960))
    return effects[25]


# ---------------------------------------------------------------- Bước 4

def run_step4(scenes, folder):
    """Lưu các cảnh vào kho rồi tìm cái bàn phím."""
    archive = SemanticArchive(folder)
    for name, (restored, effect) in scenes.items():
        archive.add_scene(restored, effect, name)
    _, name, score = archive.search(KEYBOARD_QUERY)[0]
    assert name == "Bàn làm việc", name
    return {"ScoreRight": number(score, 3)}


# ---------------------------------------------------------------- Lượt chạy hoàn chỉnh

def run_blur_comparison(stitched):
    """Ảnh ghép đi qua Bước 2 và Bước 3, phóng to hậu cảnh ở hai cường độ làm mờ."""
    noisy = restore.add_gaussian_noise(stitched, NOISE_SIGMA)
    _, restored = restore.restore_image(noisy)
    _, soft_mask = depth.make_masks(depth.estimate_depth(restored), 0.4, 31)
    for size in (9, 61):
        effect = depth.blur_background(restored, soft_mask, size)
        save_figure(f"run_blur_{size}", crop(effect, 0, 3000, 1000, 1900))


# ---------------------------------------------------------------- Các ca lỗi

def run_error_cases():
    # Hai ảnh khác cảnh
    frames = [load_input(f"Error/{name}.jpg") for name in ("frame1_stitiching", "frame2_stitching")]
    rejected = stitching.run_stitching(frames)
    assert rejected.status == "rejected", rejected.message
    kept, matched = re.search(r"(\d+)/(\d+)", rejected.message).groups()
    save_figure("error_stitch_before", rejected.matches_before)
    save_figure("error_stitch_after", rejected.matches_after)
    numbers = {"RejInliers": kept, "RejGood": matched}

    # Ảnh nhiễu thật, nhiễu là các đốm lớn chứ không phải nhiễu Gaussian
    clean, noisy = load_input("restore/origin.jpg"), load_input("restore/noise.jpg")
    numbers["PsnrRealNoisy"] = number(restore.measure_quality(clean, noisy)[0])
    nlm, wavelet, quality = measure_methods("Real", clean, noisy)
    numbers.update(quality)
    images = {"clean": clean, "noisy": noisy, "nlm": nlm, "wavelet": wavelet}
    for name, image in images.items():
        save_figure(f"error_noise_{name}", image)
        save_figure(f"error_noise_{name}_zoom", crop(image, 1000, 2720, 240, 320))

    # Tấm bảng phẳng, không có vật ở gần và vật ở xa
    flat = load_input("Error/dof_error.jpg")
    _, restored = restore.restore_image(flat)
    depth_vis, soft_mask, _, effect = depth.apply_depth_effect(restored)
    save_figure("error_depth_input", restored)
    save_figure("error_depth_map", depth_vis)
    save_figure("error_depth_mask", soft_mask)
    save_figure("error_depth_effect", effect)
    numbers["FlatRatio"] = f"{(soft_mask > 127).mean() * 100:.0f}"
    return numbers


def main():
    shutil.rmtree(FIGURES_DIR, ignore_errors=True)
    FIGURES_DIR.mkdir(parents=True)

    print("Bước 1", flush=True)
    stitched, numbers = run_step1()
    run_blur_comparison(stitched)
    print("Bước 2", flush=True)
    tower, step2 = run_step2()
    print("Bước 3", flush=True)
    _, figure = restore.restore_image(load_input("dof/dof.jpg"))
    figure_effect = run_step3(figure)
    _, statue = restore.restore_image(stitched)
    _, desk = restore.restore_image(load_input("search/search.jpg"))
    scenes = {
        "Tượng": (statue, depth.apply_depth_effect(statue)[-1]),
        "Tòa nhà": (tower, depth.apply_depth_effect(tower)[-1]),
        "Mô hình": (figure, figure_effect),
        "Bàn làm việc": (desk, depth.apply_depth_effect(desk)[-1]),
    }
    save_figure("step4_statue", statue)
    save_figure("step4_desk", desk)

    with tempfile.TemporaryDirectory() as folder:
        print("Bước 4", flush=True)
        step4 = run_step4(scenes, Path(folder) / "archive")
        print("Các ca lỗi", flush=True)
        errors = run_error_cases()

    numbers = {**numbers, **step2, **step4, **errors}
    macros = [f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in numbers.items()]
    MACROS_FILE.write_text("".join(macros), encoding="utf-8")
    summary = json.dumps(numbers, ensure_ascii=False, indent=2)
    (RESULTS_DIR / "metrics_summary.json").write_text(summary, encoding="utf-8")

    print("Đã sinh", len(list(FIGURES_DIR.iterdir())), "hình tại", FIGURES_DIR)


if __name__ == "__main__":
    main()
