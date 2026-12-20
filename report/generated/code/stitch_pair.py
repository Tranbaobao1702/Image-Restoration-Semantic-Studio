# Tr(*@{\ttfamily \color{CodeComment}í}@*)ch t(*@{\ttfamily \color{CodeComment}ừ}@*) src/stitching.py

def stitch_pair(img_ref, img_mov, min_inliers=15, min_ratio=0.20):
    gray1 = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img_mov, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return None, "rejected", "Kh(*@{\ttfamily \color{CodeString}ô}@*)ng t(*@{\ttfamily \color{CodeString}ì}@*)m th(*@{\ttfamily \color{CodeString}ấ}@*)y (*@{\ttfamily \color{CodeString}đủ}@*) (*@{\ttfamily \color{CodeString}đ}@*)i(*@{\ttfamily \color{CodeString}ể}@*)m (*@{\ttfamily \color{CodeString}đặ}@*)c tr(*@{\ttfamily \color{CodeString}ư}@*)ng tr(*@{\ttfamily \color{CodeString}ê}@*)n (*@{\ttfamily \color{CodeString}ả}@*)nh.", None, None, None, None

    bf = cv2.BFMatcher()
    raw_matches = bf.knnMatch(des1, des2, k=2)
    good_matches = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]

    vis_before = draw_matches_custom(img_ref, kp1, img_mov, kp2, good_matches[:100])

    if len(good_matches) < min_inliers:
        reason = f"S(*@{\ttfamily \color{CodeString}ố}@*) c(*@{\ttfamily \color{CodeString}ặ}@*)p (*@{\ttfamily \color{CodeString}đ}@*)i(*@{\ttfamily \color{CodeString}ể}@*)m kh(*@{\ttfamily \color{CodeString}ớ}@*)p qua l(*@{\ttfamily \color{CodeString}ọ}@*)c Lowe qu(*@{\ttfamily \color{CodeString}á}@*) (*@{\ttfamily \color{CodeString}í}@*)t, ch(*@{\ttfamily \color{CodeString}ỉ}@*) c(*@{\ttfamily \color{CodeString}ó}@*) {len(good_matches)} tr(*@{\ttfamily \color{CodeString}ê}@*)n ng(*@{\ttfamily \color{CodeString}ưỡ}@*)ng {min_inliers}."
        return None, "rejected", reason, vis_before, None, None, None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return None, "rejected", "Kh(*@{\ttfamily \color{CodeString}ô}@*)ng th(*@{\ttfamily \color{CodeString}ể}@*) (*@{\ttfamily \color{CodeString}ướ}@*)c l(*@{\ttfamily \color{CodeString}ượ}@*)ng ma tr(*@{\ttfamily \color{CodeString}ậ}@*)n bi(*@{\ttfamily \color{CodeString}ế}@*)n (*@{\ttfamily \color{CodeString}đổ}@*)i Homography.", vis_before, None, None, None

    inliers_mask = mask.ravel().tolist()
    inlier_count = sum(inliers_mask)
    inlier_ratio = inlier_count / len(good_matches)
    vis_after = draw_matches_custom(img_ref, kp1, img2=img_mov, kp2=kp2, matches=good_matches, mask=inliers_mask)

    if inlier_count < min_inliers or inlier_ratio < min_ratio:
        reason = (
            f"T(*@{\ttfamily \color{CodeString}ỷ}@*) l(*@{\ttfamily \color{CodeString}ệ}@*) inlier kh(*@{\ttfamily \color{CodeString}ô}@*)ng (*@{\ttfamily \color{CodeString}đạ}@*)t ng(*@{\ttfamily \color{CodeString}ưỡ}@*)ng, ch(*@{\ttfamily \color{CodeString}ỉ}@*) (*@{\ttfamily \color{CodeString}đạ}@*)t {inlier_count}/{len(good_matches)} "
            f"t(*@{\ttfamily \color{CodeString}ươ}@*)ng (*@{\ttfamily \color{CodeString}ứ}@*)ng {inlier_ratio:.1%}. Hai (*@{\ttfamily \color{CodeString}ả}@*)nh c(*@{\ttfamily \color{CodeString}ó}@*) th(*@{\ttfamily \color{CodeString}ể}@*) kh(*@{\ttfamily \color{CodeString}á}@*)c c(*@{\ttfamily \color{CodeString}ả}@*)nh."
        )
        return None, "rejected", reason, vis_before, vis_after, None, None

    # T(*@{\ttfamily \color{CodeComment}í}@*)nh k(*@{\ttfamily \color{CodeComment}í}@*)ch th(*@{\ttfamily \color{CodeComment}ướ}@*)c khung ch(*@{\ttfamily \color{CodeComment}ứ}@*)a sau khi bi(*@{\ttfamily \color{CodeComment}ế}@*)n (*@{\ttfamily \color{CodeComment}đổ}@*)i ph(*@{\ttfamily \color{CodeComment}ố}@*)i c(*@{\ttfamily \color{CodeComment}ả}@*)nh
    h1, w1 = img_ref.shape[:2]
    h2, w2 = img_mov.shape[:2]
    corners_mov = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners_mov, H)
    corners_ref = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    all_corners = np.concatenate((corners_ref, warped_corners), axis=0)

    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    t = [-xmin, -ymin]
    Ht = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], dtype=np.float32)

    canvas_w, canvas_h = xmax - xmin, ymax - ymin
    M = Ht @ H
    warped_mov = cv2.warpPerspective(img_mov, M, (canvas_w, canvas_h))

    # T(*@{\ttfamily \color{CodeComment}ạ}@*)o m(*@{\ttfamily \color{CodeComment}ặ}@*)t n(*@{\ttfamily \color{CodeComment}ạ}@*) v(*@{\ttfamily \color{CodeComment}ù}@*)ng (*@{\ttfamily \color{CodeComment}đ}@*)i(*@{\ttfamily \color{CodeComment}ể}@*)m (*@{\ttfamily \color{CodeComment}ả}@*)nh h(*@{\ttfamily \color{CodeComment}ợ}@*)p l(*@{\ttfamily \color{CodeComment}ệ}@*) b(*@{\ttfamily \color{CodeComment}ằ}@*)ng c(*@{\ttfamily \color{CodeComment}á}@*)ch warp m(*@{\ttfamily \color{CodeComment}ặ}@*)t n(*@{\ttfamily \color{CodeComment}ạ}@*) tr(*@{\ttfamily \color{CodeComment}ắ}@*)ng (*@{\ttfamily \color{CodeComment}để}@*) kh(*@{\ttfamily \color{CodeComment}ô}@*)ng m(*@{\ttfamily \color{CodeComment}ấ}@*)t (*@{\ttfamily \color{CodeComment}đ}@*)i(*@{\ttfamily \color{CodeComment}ể}@*)m (*@{\ttfamily \color{CodeComment}ả}@*)nh m(*@{\ttfamily \color{CodeComment}à}@*)u (*@{\ttfamily \color{CodeComment}đ}@*)en th(*@{\ttfamily \color{CodeComment}ậ}@*)t
    mask_ref = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    mask_ref[t[1]:h1 + t[1], t[0]:w1 + t[0]] = 255
    src_mask_mov = np.full((h2, w2), 255, dtype=np.uint8)
    mask_mov = cv2.warpPerspective(src_mask_mov, M, (canvas_w, canvas_h), flags=cv2.INTER_NEAREST)
    valid_mask = cv2.bitwise_or(mask_ref, mask_mov)

    canvas_ref = np.zeros_like(warped_mov)
    canvas_ref[t[1]:h1 + t[1], t[0]:w1 + t[0]] = img_ref

    # T(*@{\ttfamily \color{CodeComment}ạ}@*)o (*@{\ttfamily \color{CodeComment}ả}@*)nh ch(*@{\ttfamily \color{CodeComment}ồ}@*)ng sau khi bi(*@{\ttfamily \color{CodeComment}ế}@*)n (*@{\ttfamily \color{CodeComment}đổ}@*)i (*@{\ttfamily \color{CodeComment}để}@*) quan s(*@{\ttfamily \color{CodeComment}á}@*)t (*@{\ttfamily \color{CodeComment}độ}@*) kh(*@{\ttfamily \color{CodeComment}ớ}@*)p h(*@{\ttfamily \color{CodeComment}ì}@*)nh h(*@{\ttfamily \color{CodeComment}ọ}@*)c tr(*@{\ttfamily \color{CodeComment}ướ}@*)c khi tr(*@{\ttfamily \color{CodeComment}ộ}@*)n m(*@{\ttfamily \color{CodeComment}ượ}@*)t
    warped_overlay = canvas_ref.copy()
    only_mov = (mask_ref == 0) & (mask_mov > 0)
    overlap = (mask_ref > 0) & (mask_mov > 0)
    warped_overlay[only_mov] = warped_mov[only_mov]
    warped_overlay[overlap] = (
        0.5 * canvas_ref[overlap].astype(np.float32) + 0.5 * warped_mov[overlap].astype(np.float32)
    ).astype(np.uint8)

    # Tr(*@{\ttfamily \color{CodeComment}ộ}@*)n m(*@{\ttfamily \color{CodeComment}ượ}@*)t Feather Blending d(*@{\ttfamily \color{CodeComment}ự}@*)a tr(*@{\ttfamily \color{CodeComment}ê}@*)n kho(*@{\ttfamily \color{CodeComment}ả}@*)ng c(*@{\ttfamily \color{CodeComment}á}@*)ch t(*@{\ttfamily \color{CodeComment}ớ}@*)i bi(*@{\ttfamily \color{CodeComment}ê}@*)n m(*@{\ttfamily \color{CodeComment}ặ}@*)t n(*@{\ttfamily \color{CodeComment}ạ}@*) h(*@{\ttfamily \color{CodeComment}ợ}@*)p l(*@{\ttfamily \color{CodeComment}ệ}@*)
    dist_ref = cv2.distanceTransform(mask_ref, cv2.DIST_L2, 5)
    dist_mov = cv2.distanceTransform(mask_mov, cv2.DIST_L2, 5)
    weight_sum = dist_ref + dist_mov + 1e-6
    alpha_ref = (dist_ref / weight_sum)[:, :, None]
    alpha_mov = (dist_mov / weight_sum)[:, :, None]

    stitched = (canvas_ref * alpha_ref + warped_mov * alpha_mov).astype(np.uint8)
    reason = f"H(*@{\ttfamily \color{CodeString}ợ}@*)p l(*@{\ttfamily \color{CodeString}ệ}@*) v(*@{\ttfamily \color{CodeString}ớ}@*)i {inlier_count}/{len(good_matches)} inliers t(*@{\ttfamily \color{CodeString}ươ}@*)ng (*@{\ttfamily \color{CodeString}ứ}@*)ng {inlier_ratio:.1%}."
    return stitched, "accepted", reason, vis_before, vis_after, warped_overlay, valid_mask
