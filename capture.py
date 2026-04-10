import mss
import numpy as np
import cv2


def list_monitors():
    with mss.mss() as sct:
        # index 0 is the virtual combined desktop, skip it
        return sct.monitors[1:]


def capture_region(region):
    """
    region: (abs_left, abs_top, width, height)
    Returns a BGR uint8 numpy array.
    """
    x, y, w, h = region
    with mss.mss() as sct:
        grab = sct.grab({"left": x, "top": y, "width": w, "height": h})
        img = np.array(grab)[:, :, :3]   # drop alpha, keep BGR
    return img


def classify_hsv(h, s, v):
    """
    h: 0-179 (OpenCV scale), s: 0-255, v: 0-255
    Returns 'B' (Banker/red), 'P' (Player/blue), 'T' (Tie/green), or '' (empty).
    """
    if s < 60 or v < 60:
        return ''
    # Red wraps around 0/180 in OpenCV HSV
    if (h <= 10 or h >= 165) and s > 80 and v > 80:
        return 'B'
    # Blue / cerulean
    if 95 <= h <= 135 and s > 70:
        return 'P'
    # Green
    if 40 <= h <= 90 and s > 60:
        return 'T'
    return ''


def read_bead_plate(bgr_img, grid_cols=18):
    """
    Reads the bead plate grid from a captured BGR image.
    The bead plate has 6 rows and grid_cols columns.
    Cells are read column-by-column, top to bottom (baccarat convention).
    Returns a flat list of results oldest->newest e.g. ['B','P','B','T',...].
    Empty trailing columns are excluded.
    """
    h_img, w_img = bgr_img.shape[:2]
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    cell_w = w_img / grid_cols
    cell_h = h_img / 6

    results = []
    for col in range(grid_cols):
        col_results = []
        col_empty = True
        for row in range(6):
            cx = int(col * cell_w + cell_w / 2)
            cy = int(row * cell_h + cell_h / 2)

            # 5x5 patch, clamped to image bounds
            x1 = max(cx - 2, 0)
            x2 = min(cx + 3, w_img)
            y1 = max(cy - 2, 0)
            y2 = min(cy + 3, h_img)

            patch = hsv[y1:y2, x1:x2]
            if patch.size == 0:
                col_results.append('')
                continue

            med = np.median(patch.reshape(-1, 3), axis=0)
            label = classify_hsv(int(med[0]), int(med[1]), int(med[2]))
            col_results.append(label)
            if label:
                col_empty = False

        if col_empty:
            break   # reached the end of recorded hands

        results.extend([r for r in col_results if r])

    return results
