"""Sinh toàn bộ hình phân tích, bảng LaTeX, macros và đoạn mã cho báo cáo cuối kỳ.

Nguồn: mã nguồn ứng dụng tại app.py và src/*.py, ảnh tự chụp trong sample_data/
và hai ảnh mở rộng CC0 từ skimage.data (coffee, chelsea).
Không sử dụng matplotlib; ghép hình và vẽ chú thích tiếng Việt bằng Pillow + OpenCV.
Chạy từ thư mục gốc dự án:
    .venv\\Scripts\\python.exe report/build_assets.py
"""
import ast
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent
PROJECT = REPORT_DIR.parent
OUT_DIR = REPORT_DIR / "generated"
CODE_DIR = OUT_DIR / "code"

os.environ.setdefault("HF_HOME", str(PROJECT / "hf_cache"))

sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))

import cv2
import gradio
import numpy as np
import skimage
import torch
import transformers
from PIL import Image, ImageDraw, ImageFont
from skimage import data as skdata
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

from src.depth import apply_depth_effect, get_depth_pipeline
from src.restore import add_synthetic_noise, restore_denoising
from src.search import SemanticArchive, encode_image, encode_text, load_search_models
from src.stitching import stitch_pair


# ---------------------------------------------------------------------------
# Tiện ích đồ họa tiếng Việt (Pillow + OpenCV)
# ---------------------------------------------------------------------------

def load_font(size=18, bold=False):
    candidates = (
        [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\tahomabd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\tahoma.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def bgr_to_pil(img):
    if img is None:
        return None
    if img.ndim == 2:
        return Image.fromarray(img).convert("RGB")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def fit_tile(img_bgr, target_w, target_h, bg=(248, 250, 252)):
    """Resize giữ nguyên tỷ lệ và đặt vào giữa khung (target_w, target_h)."""
    canvas = Image.new("RGB", (target_w, target_h), bg)
    pil = bgr_to_pil(img_bgr)
    if pil is None:
        draw = ImageDraw.Draw(canvas)
        draw.text((target_w // 2 - 40, target_h // 2 - 10), "N/A", fill=(120, 120, 120), font=load_font(20))
        return canvas
    scale = min(target_w / pil.width, target_h / pil.height)
    nw = max(1, int(round(pil.width * scale)))
    nh = max(1, int(round(pil.height * scale)))
    resized = pil.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


def labeled_panel(img_bgr, title, subtitle="", width=520, height=360, title_size=19, sub_size=15):
    header_h = 54 if subtitle else 34
    panel = Image.new("RGB", (width, height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    draw.rectangle([(0, 0), (width - 1, header_h - 1)], fill=(238, 244, 250))
    f_title = load_font(title_size, bold=True)
    draw.text((10, 6), title, fill=(21, 94, 158), font=f_title)
    if subtitle:
        f_sub = load_font(sub_size, bold=False)
        draw.text((10, 29), subtitle, fill=(55, 65, 81), font=f_sub)
    tile = fit_tile(img_bgr, width - 8, height - 8, bg=(245, 247, 250))
    panel.paste(tile, (4, header_h + 4))
    draw.rectangle([(0, 0), (width - 1, height + header_h - 1)], outline=(195, 208, 222), width=2)
    return panel


def compose_grid(rows_of_panels, pad=14, bg=(255, 255, 255)):
    row_widths = [sum(p.width for p in row) + pad * (len(row) + 1) for row in rows_of_panels]
    row_heights = [max(p.height for p in row) for row in rows_of_panels]
    total_w = max(row_widths)
    total_h = sum(row_heights) + pad * (len(rows_of_panels) + 1)
    canvas = Image.new("RGB", (total_w, total_h), bg)
    y = pad
    for row, rh in zip(rows_of_panels, row_heights):
        rw = sum(p.width for p in row) + pad * (len(row) - 1)
        x = (total_w - rw) // 2
        for p in row:
            canvas.paste(p, (x, y))
            x += p.width + pad
        y += rh + pad
    return canvas


# ---------------------------------------------------------------------------
# Trích đoạn mã Python có escape tiếng Việt cho listings
# ---------------------------------------------------------------------------

def escape_line(line):
    out, quote, comment = [], None, False
    for chunk in re.findall(r"[^\x00-\x7f]+|[\x00-\x7f]", line):
        if chunk.isascii():
            if not comment:
                if quote is None and chunk == "#":
                    comment = True
                elif quote is None and chunk in "\"'":
                    quote = chunk
                elif chunk == quote:
                    quote = None
            out.append(chunk)
        else:
            color = "CodeComment" if comment else "CodeString" if quote else None
            text = rf"\color{{{color}}}{chunk}" if color else chunk
            out.append(rf"(*@{{\ttfamily {text}}}@*)")
    return "".join(out)


def extract_code_snippet(src_rel, targets, out_name):
    src_path = PROJECT / src_rel
    source = src_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    blocks = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            blocks.append("\n".join(lines[node.lineno - 1 : node.end_lineno]))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                qualified = f"{node.name}.{sub.name}" if isinstance(sub, ast.FunctionDef) else ""
                if qualified in targets:
                    blocks.append("\n".join(lines[sub.lineno - 1 : sub.end_lineno]))
    raw = f"# Trích từ {src_rel}\n\n" + "\n\n".join(blocks)
    escaped = "\n".join(escape_line(ln) for ln in raw.splitlines())
    (CODE_DIR / out_name).write_text(escaped + "\n", encoding="utf-8")


def write_snippets():
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    extract_code_snippet("src/stitching.py", ["stitch_pair"], "stitch_pair.py")
    extract_code_snippet("src/restore.py", ["restore_denoising"], "restore_denoising.py")
    extract_code_snippet("src/depth.py", ["apply_depth_effect"], "apply_depth_effect.py")
    extract_code_snippet(
        "src/search.py",
        ["encode_image", "encode_text", "SemanticArchive.search"],
        "search_core.py",
    )


# ---------------------------------------------------------------------------
# Định dạng số / LaTeX helpers
# ---------------------------------------------------------------------------

def vn_num(x, ndigits=2):
    return f"{x:.{ndigits}f}".replace(".", ",")


def vn_pct(x, ndigits=1):
    return f"{x * 100:.{ndigits}f}\\%".replace(".", ",")


def tex_escape(text):
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def get_cpu_name():
    name = platform.processor() or "CPU x86_64"
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        if val:
            name = " ".join(val.split())
    except Exception:
        pass
    return name.replace("(R)", "").replace("(TM)", "").replace("  ", " ").strip()


def write_rows(filename, lines):
    (OUT_DIR / filename).write_text("".join(lines), encoding="utf-8")


def count_sift_matches(img_ref, img_mov):
    g1 = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    bf = cv2.BFMatcher()
    raw = bf.knnMatch(des1, des2, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    inliers = 0
    if len(good) >= 4:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.ravel().sum())
    return len(kp1), len(kp2), len(good), inliers


# ---------------------------------------------------------------------------
# Bước 1: Căn chỉnh & Hợp nhất (+ ca lỗi Rejected)
# ---------------------------------------------------------------------------

def run_step1(coffee_bgr):
    pic_dir = PROJECT / "sample_data"
    paths = sorted(pic_dir.glob("*.jpg"))
    imgs = [cv2.imread(str(p)) for p in paths]
    assert len(imgs) == 3 and all(im is not None for im in imgs), "Cần đủ 3 ảnh trong sample_data/"

    # Cặp 1: ảnh 1 + ảnh 2
    kp1_a, kp2_a, good_a, inl_a = count_sift_matches(imgs[0], imgs[1])
    t0 = time.perf_counter()
    s12, st1, rs1, vb1, va1, wp1, vm1 = stitch_pair(imgs[0], imgs[1])
    ms1 = (time.perf_counter() - t0) * 1000.0
    assert st1 == "accepted", f"Pair 1 rejected: {rs1}"

    # Cặp 2: (ảnh 1+2) + ảnh 3
    kp1_b, kp2_b, good_b, inl_b = count_sift_matches(s12, imgs[2])
    t0 = time.perf_counter()
    s123, st2, rs2, vb2, va2, wp2, vm2 = stitch_pair(s12, imgs[2])
    ms2 = (time.perf_counter() - t0) * 1000.0
    assert st2 == "accepted", f"Pair 2 rejected: {rs2}"

    # (Ảnh ghép sạch đã có trong kết quả phân tích)

    # Bảng ghép ảnh
    stitch_rows = [
        f"Cặp 1 (Ảnh 1 + Ảnh 2) & {kp1_a} / {kp2_a} & {good_a} & {inl_a} ({vn_pct(inl_a / good_a)}) & {s12.shape[1]}$\\times${s12.shape[0]} & \\texttt{{ACCEPTED}} & {ms1:.0f} \\\\\n",
        f"Cặp 2 (Ghép 1--2 + Ảnh 3) & {kp1_b} / {kp2_b} & {good_b} & {inl_b} ({vn_pct(inl_b / good_b)}) & {s123.shape[1]}$\\times${s123.shape[0]} & \\texttt{{ACCEPTED}} & {ms2:.0f} \\\\\n",
    ]
    write_rows("stitch_rows.tex", stitch_rows)

    # Hình 3 ảnh đầu vào đặt ngang trong 1 ô
    gap = np.full((imgs[0].shape[0], 30, 3), 245, dtype=np.uint8)
    inputs_strip = np.hstack([imgs[0], gap, imgs[1], gap, imgs[2]])

    # Ghép hình step1_stitching.png (lưới 2x3)
    w, h = 520, 330
    p_in = labeled_panel(inputs_strip, "(a) Ba ảnh đầu vào cùng cảnh", "720×1280 px mỗi ảnh (sample_data/)", w, h)
    p_vb = labeled_panel(vb1, "(b) Cặp điểm trước lọc (Cặp 1)", f"Lowe's Ratio 0,75: {good_a} cặp (vẽ tối đa 100)", w, h)
    p_va = labeled_panel(va1, "(c) Cặp điểm Inlier sau RANSAC (Cặp 1)", f"{inl_a}/{good_a} inliers ({inl_a/good_a:.1%})", w, h)
    p_wp = labeled_panel(wp2, "(d) Ảnh sau biến đổi Warp (Cặp 2)", f"Canvas: {wp2.shape[1]}×{wp2.shape[0]} px", w, h)
    p_vm = labeled_panel(vm2, "(e) Vùng pixel hợp lệ (Valid Mask)", "Hợp của mặt nạ ảnh gốc và ảnh warp", w, h)
    p_st = labeled_panel(s123, "(f) Ảnh ghép hoàn chỉnh (3 ảnh)", f"Feather Blending — {s123.shape[1]}×{s123.shape[0]} px", w, h)
    compose_grid([[p_in, p_vb, p_va], [p_wp, p_vm, p_st]]).save(OUT_DIR / "step1_stitching.png", optimize=True)

    # Ca lỗi: 2 ảnh khác cảnh (ảnh ấm 304 + tách cà phê skimage)
    kpr1, kpr2, good_r, inl_r = count_sift_matches(imgs[1], coffee_bgr)
    _, st_r, rs_r, vb_r, va_r, _, _ = stitch_pair(imgs[1], coffee_bgr)
    assert st_r == "rejected", f"Expected rejection, got {st_r}"

    p_r1 = labeled_panel(vb_r, "(a) Cặp điểm trước lọc (2 ảnh khác cảnh)", f"Ấm siêu tốc (720×1280) vs Tách cà phê (600×400) — {good_r} cặp khớp", 640, 340)
    p_r2 = labeled_panel(va_r if va_r is not None else imgs[1], "(b) Kết quả sau kiểm tra / Dự phòng", "REJECTED → Fallback dùng ảnh tham chiếu", 520, 340)
    compose_grid([[p_r1, p_r2]]).save(OUT_DIR / "error_rejected.png", optimize=True)

    return {
        "stitch_ms": ms1 + ms2,
        "pair1": {"kp1": kp1_a, "kp2": kp2_a, "good": good_a, "inliers": inl_a, "ratio": inl_a / good_a, "w": s12.shape[1], "h": s12.shape[0], "ms": ms1},
        "pair2": {"kp1": kp1_b, "kp2": kp2_b, "good": good_b, "inliers": inl_b, "ratio": inl_b / good_b, "w": s123.shape[1], "h": s123.shape[0], "ms": ms2},
        "rejected": {"kp1": kpr1, "kp2": kpr2, "good": good_r, "inliers": inl_r, "reason": rs_r},
        "stitched": s123,
    }


# ---------------------------------------------------------------------------
# Bước 2: Phục hồi ảnh (Khử nhiễu Gaussian)
# ---------------------------------------------------------------------------

def run_step2(clean_bgr):
    configs = [
        (25, 5),
        (25, 10),  # cấu hình mặc định của ứng dụng
        (25, 15),
        (15, 10),
    ]
    rows = []
    default_out = None
    default_metrics = {}
    for sigma, strength in configs:
        np.random.seed(42)
        noisy_bgr = add_synthetic_noise(clean_bgr, sigma=sigma)
        t0 = time.perf_counter()
        base_bgr, adv_bgr, patch_cmp, diff_map, _ = restore_denoising(noisy_bgr, clean_bgr, strength=strength)
        ms = (time.perf_counter() - t0) * 1000.0

        p_noisy = calc_psnr(clean_bgr, noisy_bgr)
        s_noisy = calc_ssim(clean_bgr, noisy_bgr, channel_axis=-1)
        p_base = calc_psnr(clean_bgr, base_bgr)
        s_base = calc_ssim(clean_bgr, base_bgr, channel_axis=-1)
        p_adv = calc_psnr(clean_bgr, adv_bgr)
        s_adv = calc_ssim(clean_bgr, adv_bgr, channel_axis=-1)

        mark = " (mặc định)" if (sigma == 25 and strength == 10) else ""
        rows.append(
            f"$\\sigma={sigma}$, $h={strength}${mark} & {vn_num(p_noisy, 2)} / {vn_num(s_noisy, 4)} & "
            f"{vn_num(p_base, 2)} / {vn_num(s_base, 4)} & {vn_num(p_adv, 2)} / {vn_num(s_adv, 4)} & {ms:.0f} \\\\\n"
        )
        if sigma == 25 and strength == 10:
            default_out = (noisy_bgr, base_bgr, adv_bgr, patch_cmp, diff_map)
            default_metrics = {
                "sigma": sigma,
                "strength": strength,
                "psnr_noisy": p_noisy,
                "ssim_noisy": s_noisy,
                "psnr_base": p_base,
                "ssim_base": s_base,
                "psnr_adv": p_adv,
                "ssim_adv": s_adv,
                "ms": ms,
            }

    write_rows("denoise_rows.tex", rows)

    noisy_bgr, base_bgr, adv_bgr, patch_cmp, diff_map = default_out
    w, h = 500, 400
    p1 = labeled_panel(noisy_bgr, "(a) Ảnh ghép nhiễu Gaussian (σ = 25)", f"PSNR = {vn_num(default_metrics['psnr_noisy'],2)} dB | SSIM = {vn_num(default_metrics['ssim_noisy'],4)}", w, h)
    p2 = labeled_panel(base_bgr, "(b) Baseline: Non-Local Means (h = 10)", f"PSNR = {vn_num(default_metrics['psnr_base'],2)} dB | SSIM = {vn_num(default_metrics['ssim_base'],4)}", w, h)
    p3 = labeled_panel(adv_bgr, "(c) Wavelet BayesShrink YCbCr (h = 10)", f"PSNR = {vn_num(default_metrics['psnr_adv'],2)} dB | SSIM = {vn_num(default_metrics['ssim_adv'],4)}", w, h)

    p_zoom = labeled_panel(patch_cmp, "(d) Vùng chi tiết trung tâm phóng to (256×256)", "Trái: Ảnh nhiễu  |  Giữa: Baseline NLM  |  Phải: Wavelet BayesShrink", w * 2 + 14, 300)
    p_diff = labeled_panel(diff_map, "(e) Bản đồ nhiệt sai khác (×4)", "|Ảnh sạch − Wavelet BayesShrink| (JET)", w, 300)
    compose_grid([[p1, p2, p3], [p_zoom, p_diff]]).save(OUT_DIR / "step2_denoising.png", optimize=True)

    return default_metrics, adv_bgr, noisy_bgr


# ---------------------------------------------------------------------------
# Bước 3: Xử lý theo chiều sâu (Depth Anything V2 Small + Bokeh)
# ---------------------------------------------------------------------------

def run_step3(restored_bgr):
    t_load0 = time.perf_counter()
    get_depth_pipeline()
    load_s = time.perf_counter() - t_load0

    # Warm-up 1 lần rồi đo thời gian suy luận thực tế ở cấu hình mặc định
    _ = apply_depth_effect(restored_bgr, focus_thresh=0.50, blur_intensity=25, softness=31)
    t0 = time.perf_counter()
    depth_vis, mask_vis, edge_vis, bokeh_25 = apply_depth_effect(
        restored_bgr, focus_thresh=0.50, blur_intensity=25, softness=31
    )
    warm_ms = (time.perf_counter() - t0) * 1000.0

    _, _, _, bokeh_9 = apply_depth_effect(restored_bgr, focus_thresh=0.50, blur_intensity=9, softness=31)
    _, _, _, bokeh_51 = apply_depth_effect(restored_bgr, focus_thresh=0.50, blur_intensity=51, softness=31)

    w, h = 490, 390
    p1 = labeled_panel(depth_vis, "(a) Bản đồ độ sâu tương đối", "Depth Anything V2 Small (Inferno)", w, h)
    p2 = labeled_panel(mask_vis, "(b) Vùng chọn mềm (Soft Mask)", "Ngưỡng 0,50 | Độ mượt biên k = 31", w, h)
    p3 = labeled_panel(edge_vis, "(c) Biên đối tượng (Canny 50/150)", "Đường xanh lá đánh dấu ranh giới", w, h)
    p4 = labeled_panel(bokeh_9, "(d) Hiệu ứng Bokeh nhẹ", "blur_intensity = 9", w, h)
    p5 = labeled_panel(bokeh_25, "(e) Hiệu ứng Bokeh mặc định", "blur_intensity = 25 (đầu ra Bước 3)", w, h)
    p6 = labeled_panel(bokeh_51, "(f) Hiệu ứng Bokeh mạnh", "blur_intensity = 51", w, h)
    compose_grid([[p1, p2, p3], [p4, p5, p6]]).save(OUT_DIR / "step3_depth.png", optimize=True)

    return {"load_s": load_s, "warm_ms": warm_ms}, bokeh_25


# ---------------------------------------------------------------------------
# Bước 4: Tìm ảnh bằng câu mô tả (Multilingual CLIP + Archive ZIP)
# ---------------------------------------------------------------------------

def run_step4(kettle_restored, kettle_bokeh, coffee_bgr, chelsea_bgr):
    # Tiền xử lý 2 cảnh phụ qua Bước 2 & 3 để kho có đủ ảnh restored + bokeh thực
    _, coffee_rest, _, _, _ = restore_denoising(coffee_bgr, None, strength=10)
    _, _, _, coffee_bokeh = apply_depth_effect(coffee_rest, focus_thresh=0.50, blur_intensity=25, softness=31)

    _, chelsea_rest, _, _, _ = restore_denoising(chelsea_bgr, None, strength=10)
    _, _, _, chelsea_bokeh = apply_depth_effect(chelsea_rest, focus_thresh=0.50, blur_intensity=25, softness=31)

    t_load0 = time.perf_counter()
    load_search_models()
    load_s = time.perf_counter() - t_load0

    # Warm-up encoder
    _ = encode_image(kettle_restored)
    _ = encode_text("test query")

    with tempfile.TemporaryDirectory() as tmpdir:
        arch = SemanticArchive(base_dir=os.path.join(tmpdir, "archive"))
        empty_arch_res, empty_arch_msg = arch.search("ấm đun nước")
        empty_q_res, empty_q_msg = arch.search("   ")

        t_idx0 = time.perf_counter()
        id_kettle = arch.add_scene(kettle_restored, kettle_bokeh, "Ấm siêu tốc 2.0L")
        idx_ms = (time.perf_counter() - t_idx0) * 1000.0
        id_coffee = arch.add_scene(coffee_rest, coffee_bokeh, "Tách cà phê")
        id_cat = arch.add_scene(chelsea_rest, chelsea_bokeh, "Chú mèo")

        queries = [
            ("VN", "ấm đun nước thủy tinh trên nền gạch", "Ấm siêu tốc 2.0L"),
            ("EN", "glass electric kettle on tiled floor", "Ấm siêu tốc 2.0L"),
            ("VN", "tách cà phê đặt trên đĩa", "Tách cà phê"),
            ("EN", "a cup of coffee on a saucer", "Tách cà phê"),
            ("VN", "con mèo mắt xanh nhìn gần", "Chú mèo"),
            ("EN", "close up photo of a cat", "Chú mèo"),
        ]

        rows = []
        search_times = []
        top1_correct = 0
        query_details = []
        for lang, q, expected in queries:
            t0 = time.perf_counter()
            res_rest, _ = arch.search(q, search_on="restored", top_k=3)
            search_times.append((time.perf_counter() - t0) * 1000.0)
            res_bokeh, _ = arch.search(q, search_on="bokeh", top_k=3)

            def parse_item(item):
                path, label = item
                name, s_part = label.split(" | Độ tương đồng: ")
                return name, float(s_part)

            r1_name, r1_score = parse_item(res_rest[0])
            r2_name, r2_score = parse_item(res_rest[1])
            b_scores = {parse_item(it)[0]: parse_item(it)[1] for it in res_bokeh}
            b_same_score = b_scores[r1_name]
            if r1_name == expected:
                top1_correct += 1

            query_details.append({
                "lang": lang,
                "query": q,
                "expected": expected,
                "restored_all": [parse_item(it) for it in res_rest],
                "bokeh_top1_same": b_same_score,
            })
            rows.append(
                f"{lang} & ``{tex_escape(q)}'' & {tex_escape(r1_name)} & "
                f"{vn_num(r1_score, 4)} & {vn_num(b_same_score, 4)} & "
                f"{tex_escape(r2_name)} ({vn_num(r2_score, 4)}) \\\\\n"
            )

        write_rows("search_rows.tex", rows)

        # Kiểm chứng lỗi truy vấn trống khi kho đã có ảnh
        empty_q_res2, empty_q_msg2 = arch.search("")

        # Kiểm chứng Export / Import ZIP
        zip_path = os.path.join(tmpdir, "backup.zip")
        arch.export_zip(zip_path)
        zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
        arch2 = SemanticArchive(base_dir=os.path.join(tmpdir, "archive_restored"))
        import_msg = arch2.import_zip(zip_path)
        assert len(arch2.records) == 3, "ZIP restore count mismatch!"

    # Vẽ hình step4_search.png: hàng trên = 3 cảnh trong kho, hàng dưới = biểu đồ thanh Cosine Similarity cho 3 cặp truy vấn VN/EN
    p_s1 = labeled_panel(kettle_restored, "Cảnh 1: Ấm siêu tốc 2.0L", "Tự chụp (sample_data/) — ảnh phục hồi", 440, 310)
    p_s2 = labeled_panel(coffee_rest, "Cảnh 2: Tách cà phê", "Nguồn: skimage.data.coffee() (CC0)", 440, 310)
    p_s3 = labeled_panel(chelsea_rest, "Cảnh 3: Chú mèo", "Nguồn: skimage.data.chelsea() (CC0)", 440, 310)

    # Bảng biểu đồ thanh ngang bằng Pillow
    chart_w, chart_h = 440 * 3 + 14 * 2, 330
    chart = Image.new("RGB", (chart_w, chart_h), (255, 255, 255))
    cdraw = ImageDraw.Draw(chart)
    cdraw.rectangle([(0, 0), (chart_w - 1, 36)], fill=(238, 244, 250))
    cdraw.text((12, 8), "Điểm tương đồng Cosine Similarity trên chỉ mục mặc định (ảnh đã phục hồi)", fill=(21, 94, 158), font=load_font(19, bold=True))
    cdraw.rectangle([(0, 0), (chart_w - 1, chart_h - 1)], outline=(195, 208, 222), width=2)

    f_q = load_font(15, bold=True)
    f_l = load_font(14, bold=False)
    bar_colors = {
        "Ấm siêu tốc 2.0L": (21, 94, 158),
        "Tách cà phê": (217, 119, 6),
        "Chú mèo": (16, 145, 97),
    }
    short_names = {
        "Ấm siêu tốc 2.0L": "Ấm",
        "Tách cà phê": "Cà phê",
        "Chú mèo": "Mèo",
    }

    col_w = (chart_w - 60) // 3
    for col_idx in range(3):
        qd_vn = query_details[col_idx * 2]
        qd_en = query_details[col_idx * 2 + 1]
        ox = 20 + col_idx * (col_w + 10)
        y = 50
        for qd in (qd_vn, qd_en):
            cdraw.text((ox, y), f"[{qd['lang']}] \"{qd['query']}\"", fill=(30, 41, 59), font=f_q)
            y += 24
            for sname, sc in qd["restored_all"]:
                bar_max_w = col_w - 140
                bw = int(max(4, min(1.0, max(0.0, sc) / 0.40) * bar_max_w))
                cdraw.text((ox + 2, y + 2), short_names[sname], fill=(55, 65, 81), font=f_l)
                cdraw.rectangle([(ox + 62, y + 4), (ox + 62 + bw, y + 20)], fill=bar_colors[sname])
                cdraw.text((ox + 68 + bw, y + 2), f"{sc:.4f}", fill=(17, 24, 39), font=f_l)
                y += 26
            y += 18

    compose_grid([[p_s1, p_s2, p_s3], [chart]]).save(OUT_DIR / "step4_search.png", optimize=True)

    return {
        "load_s": load_s,
        "index_ms": idx_ms,
        "search_mean_ms": float(np.mean(search_times)),
        "top1_correct": top1_correct,
        "total_queries": len(queries),
        "zip_size_mb": zip_size_mb,
        "import_msg": import_msg,
        "empty_archive_msg": empty_arch_msg,
        "empty_query_msg": empty_q_msg2,
        "queries": query_details,
    }


# ---------------------------------------------------------------------------
# Bảng thời gian, bảng tham số mặc định và macros.tex
# ---------------------------------------------------------------------------

def write_tables_and_macros(s1, s2, s3, s4):
    time_rows = [
        f"Bước 1: Căn chỉnh \\& ghép 3 ảnh & SIFT + RANSAC + Feather & -- & {s1['stitch_ms']:.0f} ms \\\\\n",
        f"Bước 2: Phục hồi ảnh ($\\sigma=25, h=10$) & NLM + Wavelet BayesShrink & -- & {s2['ms']:.0f} ms \\\\\n",
        f"Bước 3: Ước lượng độ sâu \\& Bokeh & Depth Anything V2 Small & {vn_num(s3['load_s'], 2)} s & {s3['warm_ms']:.0f} ms \\\\\n",
        f"Bước 4: Mã hóa \\& lưu 1 cảnh (2 ảnh) & CLIP Image Encoder & {vn_num(s4['load_s'], 2)} s & {s4['index_ms']:.0f} ms \\\\\n",
        f"Bước 4: Truy vấn văn bản (3 cảnh) & Multilingual Text Encoder & (đã nạp) & {s4['search_mean_ms']:.0f} ms \\\\\n",
    ]
    write_rows("time_rows.tex", time_rows)

    config_rows = [
        r"Bước 1 & \texttt{min\_inliers} / \texttt{min\_ratio} & 15 / 0,20 & Ngưỡng chấp nhận ghép ảnh \\" + "\n",
        r" & Lowe's Ratio / RANSAC & 0,75 / 5,0 px & Lọc cặp điểm và sai số chiếu lại \\" + "\n",
        r" & Blending & Distance Transform & Trộn mượt Feather vùng chồng lấp \\" + "\n",
        r"Bước 2 & \texttt{noise\_sigma} (Demo) & 25 (5 đến 50) & Độ lệch chuẩn nhiễu Gaussian giả lập \\" + "\n",
        r" & \texttt{strength} ($h$) & 10 (3 đến 25) & Cường độ khử nhiễu (NLM và Wavelet) \\" + "\n",
        r" & Cửa sổ NLM & $7 \times 7$ / $21 \times 21$ & Cửa sổ mẫu và cửa sổ tìm kiếm \\" + "\n",
        r" & Wavelet BayesShrink & YCbCr, \texttt{soft} & Lọc ngưỡng mềm thích nghi \\" + "\n",
        r"Bước 3 & \texttt{focus\_thresh} & 0,50 (0,10 đến 0,90) & Ngưỡng tách chủ thể gần và xa \\" + "\n",
        r" & \texttt{blur\_intensity} & 25 (1 đến 61) & Kích thước nhân Gaussian làm mờ nền \\" + "\n",
        r" & \texttt{softness} & 31 (3 đến 81) & Kích thước nhân làm mịn mặt nạ mềm \\" + "\n",
        r"Bước 4 & \texttt{search\_on} & \texttt{restored} & Mặc định lập chỉ mục ảnh phục hồi \\" + "\n",
        r" & \texttt{top\_k} / Độ đo & 5 / Cosine & Sắp xếp giảm dần theo điểm tương đồng \\" + "\n",
    ]
    write_rows("config_rows.tex", config_rows)

    cpu_name = get_cpu_name()
    cores = os.cpu_count() or 0
    macros = {
        "CPU": tex_escape(cpu_name),
        "Cores": str(cores),
        "PyVer": platform.python_version(),
        "NpVer": np.__version__,
        "CvVer": cv2.__version__,
        "TorchVer": torch.__version__,
        "TransformersVer": transformers.__version__,
        "GradioVer": gradio.__version__,
        "SkimageVer": skimage.__version__,
        "StitchMs": f"{s1['stitch_ms']:.0f}",
        "PairOneInliers": str(s1["pair1"]["inliers"]),
        "PairOneGood": str(s1["pair1"]["good"]),
        "PairOneRatio": vn_pct(s1["pair1"]["ratio"]),
        "PairTwoInliers": str(s1["pair2"]["inliers"]),
        "PairTwoGood": str(s1["pair2"]["good"]),
        "PairTwoRatio": vn_pct(s1["pair2"]["ratio"]),
        "StitchCanvasW": str(s1["pair2"]["w"]),
        "StitchCanvasH": str(s1["pair2"]["h"]),
        "RejGood": str(s1["rejected"]["good"]),
        "RejInliers": str(s1["rejected"]["inliers"]),
        "PsnrNoisy": vn_num(s2["psnr_noisy"], 2),
        "SsimNoisy": vn_num(s2["ssim_noisy"], 4),
        "PsnrNlm": vn_num(s2["psnr_base"], 2),
        "SsimNlm": vn_num(s2["ssim_base"], 4),
        "PsnrWavelet": vn_num(s2["psnr_adv"], 2),
        "SsimWavelet": vn_num(s2["ssim_adv"], 4),
        "DenoiseMs": f"{s2['ms']:.0f}",
        "DepthLoadS": vn_num(s3["load_s"], 2),
        "DepthWarmMs": f"{s3['warm_ms']:.0f}",
        "ClipLoadS": vn_num(s4["load_s"], 2),
        "IndexWarmMs": f"{s4['index_ms']:.0f}",
        "SearchMeanMs": f"{s4['search_mean_ms']:.0f}",
        "SearchTopOne": f"{s4['top1_correct']}/{s4['total_queries']}",
        "ZipSizeMb": vn_num(s4["zip_size_mb"], 2),
    }
    macro_text = "% Tự sinh bởi report/build_assets.py\n"
    for k, v in macros.items():
        macro_text += rf"\newcommand{{\{k}}}{{{v}}}" + "\n"
    (OUT_DIR / "macros.tex").write_text(macro_text, encoding="utf-8")

    # Lưu bản tóm tắt JSON để đối chiếu
    summary = {
        "hardware": {"cpu": cpu_name, "cores": cores},
        "step1": {k: v for k, v in s1.items() if k != "stitched"},
        "step2": s2,
        "step3": s3,
        "step4": s4,
    }
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_snippets()

    coffee_bgr = cv2.cvtColor(skdata.coffee(), cv2.COLOR_RGB2BGR)
    chelsea_bgr = cv2.cvtColor(skdata.chelsea(), cv2.COLOR_RGB2BGR)

    print("[1/4] Chạy Bước 1: Căn chỉnh & Hợp nhất...")
    s1 = run_step1(coffee_bgr)
    print(f"      Cặp 1: {s1['pair1']['inliers']}/{s1['pair1']['good']} ({s1['pair1']['ratio']:.1%}), "
          f"Cặp 2: {s1['pair2']['inliers']}/{s1['pair2']['good']} ({s1['pair2']['ratio']:.1%}), "
          f"Rejected reason: {s1['rejected']['reason']}")

    print("[2/4] Chạy Bước 2: Phục hồi ảnh (Khử nhiễu Gaussian)...")
    s2, restored_bgr, _ = run_step2(s1["stitched"])
    print(f"      sigma=25, h=10 -> Noisy {s2['psnr_noisy']:.2f} dB | NLM {s2['psnr_base']:.2f} dB ({s2['ssim_base']:.4f}) | "
          f"Wavelet {s2['psnr_adv']:.2f} dB ({s2['ssim_adv']:.4f}) | {s2['ms']:.0f} ms")

    print("[3/4] Chạy Bước 3: Xử lý theo chiều sâu (Depth Anything V2 Small)...")
    s3, bokeh_bgr = run_step3(restored_bgr)
    print(f"      Load: {s3['load_s']:.2f} s | Warm inference: {s3['warm_ms']:.0f} ms")

    print("[4/4] Chạy Bước 4: Tìm ảnh bằng câu mô tả (Multilingual CLIP)...")
    s4 = run_step4(restored_bgr, bokeh_bgr, coffee_bgr, chelsea_bgr)
    print(f"      Load: {s4['load_s']:.2f} s | Index: {s4['index_ms']:.0f} ms | Search mean: {s4['search_mean_ms']:.0f} ms | "
          f"Top-1: {s4['top1_correct']}/{s4['total_queries']} | ZIP: {s4['zip_size_mb']:.2f} MB")

    write_tables_and_macros(s1, s2, s3, s4)
    print("Hoàn tất sinh tài nguyên tại:", OUT_DIR)


if __name__ == "__main__":
    main()
