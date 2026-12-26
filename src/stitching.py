"""Bước 1: căn chỉnh và ghép các ảnh chụp cùng một cảnh."""
from dataclasses import dataclass

import cv2
import numpy as np

LOWE_RATIO = 0.75        # Giữ cặp điểm khi khoảng cách tốt nhất nhỏ hơn 0,75 lần khoảng cách thứ hai
RANSAC_THRESHOLD = 5.0   # Sai số chiếu lại tối đa của một inlier, tính bằng điểm ảnh
MIN_INLIERS = 15
MIN_INLIER_RATIO = 0.20
MAX_DRAWN_MATCHES = 100


@dataclass
class StitchResult:
    status: str                       # "accepted" hoặc "rejected"
    message: str
    image: np.ndarray = None          # Ảnh ghép, run_stitching trả về bản đã cắt viền trống
    valid_mask: np.ndarray = None     # Trên khung chưa cắt: 255 ở nơi có ảnh, 0 ở viền trống
    overlay: np.ndarray = None        # Hai ảnh chồng lên nhau sau khi biến đổi
    matches_before: np.ndarray = None
    matches_after: np.ndarray = None


def match_features(reference, reference_mask, moving):
    """Tìm điểm SIFT trên hai ảnh rồi lọc các cặp khớp bằng tỷ lệ Lowe."""
    sift = cv2.SIFT_create()
    gray_ref = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    gray_mov = cv2.cvtColor(moving, cv2.COLOR_RGB2GRAY)
    points_ref, features_ref = sift.detectAndCompute(gray_ref, reference_mask)
    points_mov, features_mov = sift.detectAndCompute(gray_mov, None)

    matches = []
    if len(points_ref) >= 2 and len(points_mov) >= 2:
        for best, second in cv2.BFMatcher().knnMatch(features_ref, features_mov, k=2):
            if best.distance < LOWE_RATIO * second.distance:
                matches.append(best)
    return points_ref, points_mov, matches


def estimate_homography(points_ref, points_mov, matches):
    """Ước lượng phép biến đổi đưa ảnh mới về hệ tọa độ của ảnh tham chiếu."""
    target = np.float32([points_ref[m.queryIdx].pt for m in matches])
    source = np.float32([points_mov[m.trainIdx].pt for m in matches])
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_THRESHOLD)
    if homography is None:
        return None, []
    inliers = [m for m, keep in zip(matches, inlier_mask.ravel()) if keep]
    return homography, inliers


def draw_matches(reference, points_ref, moving, points_mov, matches, color):
    """Đặt hai ảnh cạnh nhau và nối các cặp điểm khớp. Ảnh càng lớn thì nét càng dày."""
    thickness = max(1, (reference.shape[1] + moving.shape[1]) // 2000)
    return cv2.drawMatches(
        reference, points_ref, moving, points_mov, matches, None,
        matchesThickness=thickness, matchColor=color, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )


def warp_to_common_canvas(reference, reference_mask, moving, homography):
    """Đưa hai ảnh và hai mặt nạ của chúng về cùng một khung đủ chứa cả hai."""
    h_ref, w_ref = reference.shape[:2]
    h_mov, w_mov = moving.shape[:2]
    corners_ref = np.float32([[[0, 0]], [[w_ref, 0]], [[w_ref, h_ref]], [[0, h_ref]]])
    corners_mov = np.float32([[[0, 0]], [[w_mov, 0]], [[w_mov, h_mov]], [[0, h_mov]]])
    corners = np.concatenate([corners_ref, cv2.perspectiveTransform(corners_mov, homography)])
    x_min, y_min = np.floor(corners.min(axis=(0, 1))).astype(int)
    x_max, y_max = np.ceil(corners.max(axis=(0, 1))).astype(int)

    # Tịnh tiến để mọi tọa độ trong khung đều không âm
    shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    size = (int(x_max - x_min), int(y_max - y_min))
    moving_mask = np.full((h_mov, w_mov), 255, dtype=np.uint8)

    ref = cv2.warpPerspective(reference, shift, size)
    ref_mask = cv2.warpPerspective(reference_mask, shift, size, flags=cv2.INTER_NEAREST)
    mov = cv2.warpPerspective(moving, shift @ homography, size)
    mov_mask = cv2.warpPerspective(moving_mask, shift @ homography, size, flags=cv2.INTER_NEAREST)
    return ref, ref_mask, mov, mov_mask


def make_overlay(ref, ref_mask, mov, mov_mask):
    """Trộn đều hai ảnh ở vùng giao nhau để nhìn được độ khớp hình học."""
    overlap = (ref_mask > 0) & (mov_mask > 0)
    half_and_half = cv2.addWeighted(ref, 0.5, mov, 0.5, 0)
    return np.where(overlap[:, :, None], half_and_half, cv2.max(ref, mov))


def feather_blend(ref, ref_mask, mov, mov_mask):
    """Trộn mượt: điểm càng xa biên của ảnh nào thì ảnh đó càng có trọng số lớn."""
    weight_ref = cv2.distanceTransform(ref_mask, cv2.DIST_L2, 5)[:, :, None]
    weight_mov = cv2.distanceTransform(mov_mask, cv2.DIST_L2, 5)[:, :, None]
    blended = (ref * weight_ref + mov * weight_mov) / (weight_ref + weight_mov + 1e-6)
    return blended.round().astype(np.uint8)


def stitch_pair(reference, reference_mask, moving):
    """Ghép một ảnh mới vào ảnh tham chiếu."""
    points_ref, points_mov, matches = match_features(reference, reference_mask, moving)
    matches_before = draw_matches(
        reference, points_ref, moving, points_mov, matches[:MAX_DRAWN_MATCHES], (0, 180, 255)
    )
    if len(matches) < MIN_INLIERS:
        message = f"Chỉ có {len(matches)} cặp điểm khớp, cần ít nhất {MIN_INLIERS}."
        return StitchResult("rejected", message, matches_before=matches_before)

    homography, inliers = estimate_homography(points_ref, points_mov, matches)
    matches_after = draw_matches(reference, points_ref, moving, points_mov, inliers, (0, 255, 0))
    ratio = len(inliers) / len(matches)
    summary = f"{len(inliers)}/{len(matches)} inlier, tương ứng {ratio:.1%}"
    if len(inliers) < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        message = (
            f"Chỉ đạt {summary}. Cần ít nhất {MIN_INLIERS} inlier và tỷ lệ từ {MIN_INLIER_RATIO:.0%}. "
            "Hai ảnh có thể khác cảnh."
        )
        return StitchResult(
            "rejected", message, matches_before=matches_before, matches_after=matches_after
        )

    ref, ref_mask, mov, mov_mask = warp_to_common_canvas(
        reference, reference_mask, moving, homography
    )
    return StitchResult(
        status="accepted",
        message=f"Đạt {summary}.",
        image=feather_blend(ref, ref_mask, mov, mov_mask),
        valid_mask=cv2.bitwise_or(ref_mask, mov_mask),
        overlay=make_overlay(ref, ref_mask, mov, mov_mask),
        matches_before=matches_before,
        matches_after=matches_after,
    )


def crop_empty_border(image, valid_mask):
    """Cắt viền trống quanh ảnh ghép để còn lại một hình chữ nhật kín.

    Mỗi vòng bỏ đi một hàng hoặc cột ở cạnh có tỷ lệ điểm trống lớn nhất.
    """
    empty = valid_mask == 0
    top, bottom = 0, empty.shape[0]
    left, right = 0, empty.shape[1]
    while True:
        window = empty[top:bottom, left:right]
        ratios = [window[0].mean(), window[-1].mean(), window[:, 0].mean(), window[:, -1].mean()]
        if max(ratios) == 0:
            return image[top:bottom, left:right]
        worst_side = ratios.index(max(ratios))
        if worst_side == 0:
            top += 1
        elif worst_side == 1:
            bottom -= 1
        elif worst_side == 2:
            left += 1
        else:
            right -= 1


def run_stitching(images):
    """Ghép lần lượt từng ảnh vào ảnh đầu tiên. Dừng lại ở ảnh đầu tiên bị từ chối."""
    first = images[0]
    result = StitchResult(
        status="accepted",
        message="Chỉ có 1 ảnh nên dùng trực tiếp, không cần ghép.",
        image=first,
        valid_mask=np.full(first.shape[:2], 255, dtype=np.uint8),
        overlay=first,
    )
    for number, moving in enumerate(images[1:], start=2):
        result = stitch_pair(result.image, result.valid_mask, moving)
        result.message = f"Ảnh thứ {number}: {result.message}"
        if result.status == "rejected":
            return result

    result.image = crop_empty_border(result.image, result.valid_mask)
    return result
