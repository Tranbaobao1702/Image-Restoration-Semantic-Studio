import cv2
import numpy as np

def draw_matches_custom(img1, kp1, img2, kp2, matches, mask=None):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    vis = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    vis[:h1, :w1] = img1
    vis[:h2, w1:w1+w2] = img2

    for i, m in enumerate(matches):
        if mask is not None and mask[i] == 0:
            continue
        pt1 = (int(kp1[m.queryIdx].pt[0]), int(kp1[m.queryIdx].pt[1]))
        pt2 = (int(kp2[m.trainIdx].pt[0]) + w1, int(kp2[m.trainIdx].pt[1]))
        color = (0, 255, 0) if mask is not None else (255, 180, 0)
        cv2.line(vis, pt1, pt2, color, 1, cv2.LINE_AA)
        cv2.circle(vis, pt1, 3, (0, 0, 255), -1)
        cv2.circle(vis, pt2, 3, (0, 0, 255), -1)
    return vis

def stitch_pair(img_ref, img_mov, min_inliers=15, min_ratio=0.20):
    gray1 = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, "rejected", "Không tìm thấy đủ điểm đặc trưng trên ảnh.", None, None, None, None

    bf = cv2.BFMatcher()
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good_matches = [m for m, n in raw_matches if len([m, n]) == 2 and m.distance < 0.75 * n.distance]

    vis_before = draw_matches_custom(img_ref, kp1, img_mov, kp2, good_matches[:100])

    if len(good_matches) < min_inliers:
        return None, "rejected", f"Số cặp điểm khớp ban đầu quá ít ({len(good_matches)} < {min_inliers}).", vis_before, None, None, None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return None, "rejected", "Không thể ước lượng ma trận biến đổi Homography.", vis_before, None, None, None

    inliers_mask = mask.ravel().tolist()
    inlier_count = sum(inliers_mask)
    inlier_ratio = inlier_count / len(good_matches)
    vis_after = draw_matches_custom(img_ref, kp1, img_mov, kp2, good_matches, inliers_mask)

    if inlier_count < min_inliers or inlier_ratio < min_ratio:
        reason = f"Tỷ lệ inlier không đạt ngưỡng ({inlier_count}/{len(good_matches)} = {inlier_ratio:.1%}). Hai ảnh có thể khác cảnh."
        return None, "rejected", reason, vis_before, vis_after, None, None

    # Tính kích thước khung chứa (canvas) sau khi warp
    h1, w1 = img_ref.shape[:2]
    h2, w2 = img_mov.shape[:2]
    corners_mov = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners_mov, H)
    all_corners = np.concatenate((np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2), warped_corners), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    t = [-xmin, -ymin]
    Ht = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], dtype=np.float32)

    canvas_w, canvas_h = xmax - xmin, ymax - ymin
    warped_mov = cv2.warpPerspective(img_mov, Ht @ H, (canvas_w, canvas_h))
    
    # Tạo mask vùng pixel hợp lệ
    mask_ref = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    mask_ref[t[1]:h1+t[1], t[0]:w1+t[0]] = 255
    mask_mov = (cv2.cvtColor(warped_mov, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8) * 255
    valid_mask = cv2.bitwise_or(mask_ref, mask_mov)

    # Feather Blending đơn giản để làm mượt vùng chồng lấp
    dist_ref = cv2.distanceTransform(mask_ref, cv2.DIST_L2, 5)
    dist_mov = cv2.distanceTransform(mask_mov, cv2.DIST_L2, 5)
    weight_sum = dist_ref + dist_mov + 1e-6
    alpha_ref = (dist_ref / weight_sum)[:, :, None]
    alpha_mov = (dist_mov / weight_sum)[:, :, None]

    canvas_ref = np.zeros_like(warped_mov)
    canvas_ref[t[1]:h1+t[1], t[0]:w1+t[0]] = img_ref

    stitched = (canvas_ref * alpha_ref + warped_mov * alpha_mov).astype(np.uint8)
    reason = f"Hợp lệ: {inlier_count}/{len(good_matches)} inliers ({inlier_ratio:.1%})."
    return stitched, "accepted", reason, vis_before, vis_after, warped_mov, valid_mask

def run_stitching(image_list):
    if not image_list or len(image_list) == 0:
        return None, "rejected", "Chưa tải ảnh nào lên.", None, None, None, None
    if len(image_list) == 1:
        img = image_list[0]
        valid_mask = np.ones(img.shape[:2], dtype=np.uint8) * 255
        return img, "accepted", "Chỉ có 1 ảnh đầu vào (dùng trực tiếp ảnh tham chiếu).", None, None, img, valid_mask

    current_stitched = image_list[0]
    vis_b, vis_a, warped, v_mask = None, None, None, None

    for idx in range(1, min(len(image_list), 3)):
        res, status, reason, vb, va, wp, vm = stitch_pair(current_stitched, image_list[idx])
        if idx == 1:
            vis_b, vis_a, warped, v_mask = vb, va, wp, vm
        if status == "rejected":
            return None, "rejected", f"Lỗi ở ảnh thứ {idx+1}: {reason}", vis_b, vis_a, warped, v_mask
        current_stitched = res
        vis_b, vis_a, warped, v_mask = vb, va, wp, vm

    return current_stitched, "accepted", f"Ghép thành công {min(len(image_list), 3)} ảnh.", vis_b, vis_a, warped, v_mask