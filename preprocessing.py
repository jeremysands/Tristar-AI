import cv2
from pathlib import Path
import numpy as np
from sklearn.linear_model import RANSACRegressor

def threshold_hsv(img, h_range=(0, 179), s_range=(0, 255), v_range=(0, 255)):
    # Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Create lower and upper bounds for thresholding
    lower_bound = (h_range[0], s_range[0], v_range[0])
    upper_bound = (h_range[1], s_range[1], v_range[1])

    # Threshold the HSV image to get only desired colors
    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    return mask

def get_min_area_rect(contour):
    # Fit min area rect to contour
    rect = cv2.minAreaRect(contour)
    (cx,cy),(w,h),angle = rect
    if h > w:   # Normalize orientation so width is always the longer side
        w,h = h,w
        angle += 90

    return (cx, cy), (w, h), angle

def get_edge_points(contour, rect, use_percentage=0.5):
    # Project contour points onto rectangle axes
    (cx, cy), (w, h), angle = rect
    theta = np.deg2rad(angle)
    R = np.array([
        [ np.cos(theta), np.sin(theta)],
        [-np.sin(theta), np.cos(theta)]
    ])
    center = np.array([cx, cy])
    original_pts = contour[:,0,:].astype(np.float32)
    projected_pts = (original_pts-center) @ R.T

    # Grab a subset of points on each side of the part
    pts_t = original_pts[
        (projected_pts[:,1] < 0) & (projected_pts[:,0] < use_percentage*w/2) & (projected_pts[:,0] > -use_percentage*w/2)
    ]
    pts_b = original_pts[
        (projected_pts[:,1] > 0) & (projected_pts[:,0] < use_percentage*w/2) & (projected_pts[:,0] > -use_percentage*w/2)
    ]
    pts_l = original_pts[
        (projected_pts[:,0] < 0) & (projected_pts[:,1] < use_percentage*h/2) & (projected_pts[:,1] > -use_percentage*h/2)
    ]
    pts_r = original_pts[
        (projected_pts[:,0] > 0) & (projected_pts[:,1] < use_percentage*h/2) & (projected_pts[:,1] > -use_percentage*h/2)
    ]

    return pts_t, pts_b, pts_l, pts_r

def fit_line_ransac(pts, residual_threshold=2.0):
    # Reshape points for sklearn
    X = pts[:, 0].reshape(-1, 1)
    y = pts[:, 1]

    # Create a RANSACRegressor
    ransac = RANSACRegressor(residual_threshold=residual_threshold, random_state=42)

    # Fit the model
    ransac.fit(X, y)

    # Get the line parameters
    line = ransac.estimator_
    m = line.coef_[0]
    c = line.intercept_

    return m, c

def get_line_intersection(line1, line2):
    m1, c1 = line1
    m2, c2 = line2
    if m1 == m2:
        raise ValueError("Lines are parallel and do not intersect.")

    x = (c2 - c1) / (m1 - m2)
    y = m1 * x + c1

    return x, y

def correct_image(img):
    # Get binary mask of the part
    mask = threshold_hsv(img, s_range=(20, 255))

    # Find largest contour and fit min area rect
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )
    contour = max(contours, key=cv2.contourArea)
    (cx, cy), (w, h), angle = get_min_area_rect(contour)

    # Get a portion of contour points on each edge of the part
    pts_t, pts_b, pts_l, pts_r = get_edge_points(contour, ((cx, cy), (w, h), angle), use_percentage=0.5)

    # Fit lines
    line_t = fit_line_ransac(pts_t)
    line_b = fit_line_ransac(pts_b)
    line_l = fit_line_ransac(pts_l)
    line_r = fit_line_ransac(pts_r)

    # Find corners from line intersections
    corner_tl = get_line_intersection(line_t, line_l)
    corner_tr = get_line_intersection(line_t, line_r)
    corner_bl = get_line_intersection(line_b, line_l)
    corner_br = get_line_intersection(line_b, line_r)

    # Project image to correct for rotation and perspective
    output_w, output_h = 700, 500
    src_pts = np.array([corner_tl, corner_tr, corner_br, corner_bl], dtype=np.float32)
    dst_pts = np.array([[0, 0], [output_w, 0], [output_w, output_h], [0, output_h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    img = cv2.warpPerspective(img.astype(np.float32), M, (output_w, output_h), flags=cv2.INTER_CUBIC)

    return img

def plot_line(img, line, color=(0, 255, 0), thickness=2):
    m, c = line

    # Get image dimensions
    height, width = img.shape[:2]

    # Calculate two points on the line
    x1 = 0
    y1 = int(c)
    x2 = width - 1
    y2 = int(m * x2 + c)

    # Draw the line on the image
    cv2.line(img, (x1, y1), (x2, y2), color, thickness)

    return img

def plot_pts(img, pts, color=(0, 0, 255), radius=3):
    for p in pts:
        cv2.circle(img, tuple(p.astype(int)), radius, color, -1)
    return img
