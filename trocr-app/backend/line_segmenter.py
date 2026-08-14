import cv2
import numpy as np
from PIL import Image

def deskew_page(cv_img: np.ndarray) -> np.ndarray:
    """
    Detects the skew angle of a photographed/scanned page. Even a small
    (2-5°) tilt makes the horizontal-projection line finder smear adjacent
    lines together and confuses the model's left-to-right reading order.
    Returns the angle in degrees (0.0 if none/unreliable detected).
    """
    try:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 200:
            return 0.0
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        # Ignore tiny or wildly-off detections (likely noise, not real skew)
        if abs(angle) < 0.3 or abs(angle) > 15:
            return 0.0
        return angle
    except Exception:
        return 0.0


def rotate_image(cv_img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.01:
        return cv_img
    (h, w) = cv_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(cv_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def segment_lines(pil_image: Image.Image, min_line_height: int = 15, padding: int = 6):
    """
    Advanced Hybrid Line Segmenter for Handwritten Documents.
    Combines auto-deskew, Adaptive Binarization, Horizontal Projection
    Profiling, and Morphological Contour Grouping to reliably segment
    handwriting.
    """
    orig_w, orig_h = pil_image.size

    # 0. Auto-deskew the FULL-resolution page first (angle detected on a
    # cheap downsized preview, then applied once to the full-res image) so
    # every crop taken later stays in a single consistent coordinate space
    # -- no separate rotation math needed when mapping boxes back later.
    full_cv = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    preview_w = 800
    preview_scale = preview_w / float(orig_w) if orig_w > preview_w else 1.0
    preview = cv2.resize(full_cv, (int(orig_w * preview_scale), int(orig_h * preview_scale)), interpolation=cv2.INTER_AREA) if preview_scale != 1.0 else full_cv
    skew_angle = deskew_page(preview)
    if skew_angle != 0.0:
        full_cv = rotate_image(full_cv, skew_angle)
        pil_image = Image.fromarray(cv2.cvtColor(full_cv, cv2.COLOR_BGR2RGB))

    # 1. Resize internally to standard processing width for consistent morph math
    target_w = 1200
    scale = target_w / float(orig_w) if orig_w > target_w else 1.0
    proc_w = int(orig_w * scale)
    proc_h = int(orig_h * scale)
    
    resized_pil = pil_image.resize((proc_w, proc_h), Image.Resampling.LANCZOS)
    cv_img = cv2.cvtColor(np.array(resized_pil), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    
    # 2. Denoise and Apply Adaptive Thresholding (handles shadows & uneven page lighting)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 21, 10
    )
    
    # 3. Horizontal Projection Profile Analysis
    # Sum pixel intensities along horizontal rows (axis=1)
    horizontal_proj = np.sum(thresh == 255, axis=1)
    
    # Smooth projection profile with 1D Gaussian kernel
    kernel_size = max(5, int(proc_h * 0.015))
    if kernel_size % 2 == 0:
        kernel_size += 1
    proj_smoothed = cv2.GaussianBlur(horizontal_proj.astype(np.float32), (kernel_size, 1), 0).flatten()
    
    # Determine noise threshold (rows with text vs empty lines)
    max_proj = np.max(proj_smoothed) if np.max(proj_smoothed) > 0 else 1
    proj_thresh = max_proj * 0.08
    
    # Find Y boundaries of lines from projection profile
    is_text = proj_smoothed > proj_thresh
    line_y_ranges = []
    in_line = False
    start_y = 0
    
    for y in range(proc_h):
        if is_text[y] and not in_line:
            in_line = True
            start_y = y
        elif not is_text[y] and in_line:
            in_line = False
            line_h = y - start_y
            if line_h >= min_line_height:
                line_y_ranges.append((start_y, y))
                
    if in_line and (proc_h - start_y) >= min_line_height:
        line_y_ranges.append((start_y, proc_h))
        
    # 4. If Horizontal Projection Profile succeeded:
    raw_boxes = []
    if line_y_ranges:
        for y_start, y_end in line_y_ranges:
            # Crop line band from thresholded image to find horizontal X bounds
            line_strip_thresh = thresh[y_start:y_end, :]
            vert_proj = np.sum(line_strip_thresh == 255, axis=0)
            x_indices = np.where(vert_proj > 0)[0]
            
            if len(x_indices) > 0:
                x_start = max(0, int(x_indices[0]) - 5)
                x_end = min(proc_w, int(x_indices[-1]) + 5)
                raw_boxes.append((x_start, y_start, x_end - x_start, y_end - y_start))
            else:
                raw_boxes.append((0, y_start, proc_w, y_end - y_start))
                
    # 5. Fallback Strategy: Morphological Dilation Contour Analysis
    if not raw_boxes:
        kernel_w = max(20, int(proc_w * 0.04))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h >= min_line_height and w >= 30:
                raw_boxes.append((x, y, w, h))
        raw_boxes.sort(key=lambda b: b[1])

    # 6. Final Fallback: Split page into equal horizontal line strips if still 0 lines
    if not raw_boxes:
        num_strips = 6
        strip_h = proc_h // num_strips
        for i in range(num_strips):
            raw_boxes.append((0, i * strip_h, proc_w, strip_h))

    # 7. Merge overlapping line boxes
    merged_boxes = []
    for b in raw_boxes:
        if not merged_boxes:
            merged_boxes.append(b)
        else:
            prev_x, prev_y, prev_w, prev_h = merged_boxes[-1]
            curr_x, curr_y, curr_w, curr_h = b
            
            # If line boxes overlap vertically significantly, merge them
            overlap = min(prev_y + prev_h, curr_y + curr_h) - max(prev_y, curr_y)
            if overlap > 0.5 * min(prev_h, curr_h):
                new_x = min(prev_x, curr_x)
                new_y = min(prev_y, curr_y)
                new_w = max(prev_x + prev_w, curr_x + curr_w) - new_x
                new_h = max(prev_y + prev_h, curr_y + curr_h) - new_y
                merged_boxes[-1] = (new_x, new_y, new_w, new_h)
            else:
                merged_boxes.append(b)

    # 7.5 Outlier Height Correction (split too tall, merge too short)
    if len(merged_boxes) >= 3:
        heights = [b[3] for b in merged_boxes]
        median_h = np.median(heights)
        
        corrected_boxes = []
        for x, y, w, h in merged_boxes:
            if h > 1.8 * median_h:
                # Re-split box into N sublines
                num_sublines = int(round(h / median_h))
                if num_sublines <= 1:
                    num_sublines = 2
                sub_h = h // num_sublines
                for i in range(num_sublines):
                    corrected_boxes.append((x, y + i * sub_h, w, sub_h))
            elif h < 0.55 * median_h:
                # Merge into the previous box if available
                if corrected_boxes:
                    prev_x, prev_y, prev_w, prev_h = corrected_boxes[-1]
                    new_y = min(prev_y, y)
                    new_h = max(prev_y + prev_h, y + h) - new_y
                    new_x = min(prev_x, x)
                    new_w = max(prev_x + prev_w, x + w) - new_x
                    corrected_boxes[-1] = (new_x, new_y, new_w, new_h)
                else:
                    corrected_boxes.append((x, y, w, h))
            else:
                corrected_boxes.append((x, y, w, h))
        merged_boxes = corrected_boxes

    # 8. Scale boxes back to original image dimensions and crop line images
    lines = []
    boxes = []
    
    for i, (px, py, pw, ph) in enumerate(merged_boxes):
        # Convert coordinates back to original size
        x1 = max(0, int(px / scale) - padding)
        y1 = max(0, int(py / scale) - padding)
        x2 = min(orig_w, int((px + pw) / scale) + padding)
        y2 = min(orig_h, int((py + ph) / scale) + padding)
        
        box_w = x2 - x1
        box_h = y2 - y1
        
        if box_w < 10 or box_h < 10:
            continue
            
        cropped_line = pil_image.crop((x1, y1, x2, y2))
        lines.append(cropped_line)
        boxes.append({
            "id": len(boxes),
            "x": int(x1),
            "y": int(y1),
            "w": int(box_w),
            "h": int(box_h)
        })
        
    if not lines:
        lines = [pil_image]
        boxes = [{"id": 0, "x": 0, "y": 0, "w": orig_w, "h": orig_h}]
        
    return lines, boxes
