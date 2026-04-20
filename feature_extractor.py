try:
    import cv2
except Exception as _cv2_err:
    cv2 = None
    _cv2_import_error = _cv2_err
import numpy as np
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import label, regionprops


FIXED_SIZE = (256, 256)


def safe_stat(func, arr, default=0.0):
    arr = np.asarray(arr).astype(np.float32).ravel()
    if arr.size == 0:
        return float(default)
    try:
        val = func(arr)
        if np.isnan(val) or np.isinf(val):
            return float(default)
        return float(val)
    except Exception:
        return float(default)


def decode_image(image_bytes, size=FIXED_SIZE):
    if cv2 is None:
        raise ImportError(f"OpenCV (cv2) failed to import: {_cv2_import_error}")

    raw = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None
    img_bgr = cv2.resize(img_bgr, size)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    return img_rgb, img_gray, img_hsv, img_lab


def create_banana_mask(img_rgb):
    if cv2 is None:
        raise ImportError(f"OpenCV (cv2) failed to import: {_cv2_import_error}")

    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    lower1 = np.array([20, 40, 40], dtype=np.uint8)
    upper1 = np.array([85, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(img_hsv, lower1, upper1)

    lower2 = np.array([10, 80, 80], dtype=np.uint8)
    upper2 = np.array([35, 255, 255], dtype=np.uint8)
    mask2 = cv2.inRange(img_hsv, lower2, upper2)

    lower3 = np.array([0, 30, 20], dtype=np.uint8)
    upper3 = np.array([20, 200, 180], dtype=np.uint8)
    mask3 = cv2.inRange(img_hsv, lower3, upper3)

    mask = cv2.bitwise_or(mask1, cv2.bitwise_or(mask2, mask3))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.where(labels == largest_idx, 255, 0).astype(np.uint8)
    return mask


def create_lesion_mask(img_rgb):
    if cv2 is None:
        raise ImportError(f"OpenCV (cv2) failed to import: {_cv2_import_error}")

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    h, s, v = cv2.split(hsv)
    _, a, _ = cv2.split(lab)

    cond1 = (h <= 25) & (s >= 30) & (v <= 120)
    cond2 = a >= 130
    cond3 = v <= 60

    lesion = np.where((cond1 & cond2) | (cond1 & cond3), 255, 0).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    lesion = cv2.morphologyEx(lesion, cv2.MORPH_OPEN, kernel)
    lesion = cv2.morphologyEx(lesion, cv2.MORPH_CLOSE, kernel)
    return lesion


def extract_color_features(img_rgb, img_gray, img_hsv, img_lab):
    feats = {}
    for i, ch_name in enumerate(["r", "g", "b"]):
        ch = img_rgb[:, :, i]
        feats[f"rgb_mean_{ch_name}"] = float(np.mean(ch))
        feats[f"rgb_std_{ch_name}"] = float(np.std(ch))
        feats[f"rgb_skew_{ch_name}"] = safe_stat(skew, ch)

    for i, ch_name in enumerate(["h", "s", "v"]):
        ch = img_hsv[:, :, i]
        feats[f"hsv_mean_{ch_name}"] = float(np.mean(ch))
        feats[f"hsv_std_{ch_name}"] = float(np.std(ch))

    for i, ch_name in enumerate(["l", "a", "b"]):
        ch = img_lab[:, :, i]
        feats[f"lab_mean_{ch_name}"] = float(np.mean(ch))
        feats[f"lab_std_{ch_name}"] = float(np.std(ch))

    feats["gray_mean"] = float(np.mean(img_gray))
    feats["gray_std"] = float(np.std(img_gray))
    feats["gray_skew"] = safe_stat(skew, img_gray)
    feats["gray_kurtosis"] = safe_stat(kurtosis, img_gray)

    hist_density, _ = np.histogram(img_gray, bins=256, range=(0, 256), density=True)
    feats["gray_entropy"] = float(-np.sum(hist_density * np.log2(hist_density + 1e-12)))

    bins = 8
    for i, ch_name in enumerate(["r", "g", "b"]):
        hist, _ = np.histogram(img_rgb[:, :, i], bins=bins, range=(0, 256), density=True)
        for j, val in enumerate(hist):
            feats[f"rgb_hist_{ch_name}_{j}"] = float(val)
    return feats


def extract_glcm_features(img_gray):
    feats = {}
    glcm = graycomatrix(
        img_gray,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    for prop in ["contrast", "correlation", "energy", "homogeneity"]:
        values = graycoprops(glcm, prop).flatten()
        feats[f"glcm_{prop}_mean"] = float(np.mean(values))
        feats[f"glcm_{prop}_std"] = float(np.std(values))
    return feats


def extract_lbp_features(img_gray, radius=1, n_points=8):
    feats = {}
    lbp = local_binary_pattern(img_gray, n_points, radius, method="uniform")
    n_bins = int(lbp.max()) + 1
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    for i, val in enumerate(hist):
        feats[f"lbp_hist_{i}"] = float(val)
    feats["lbp_mean"] = float(np.mean(lbp))
    feats["lbp_std"] = float(np.std(lbp))
    return feats


def extract_shape_features(img_rgb):
    feats = {}
    mask = create_banana_mask(img_rgb)
    labeled = label(mask > 0)
    props = regionprops(labeled)

    keys = [
        "leaf_area",
        "leaf_perimeter",
        "leaf_bbox_w",
        "leaf_bbox_h",
        "leaf_aspect_ratio",
        "leaf_extent",
        "leaf_solidity",
        "leaf_equiv_diameter",
        "leaf_eccentricity",
    ]
    if not props:
        return {k: 0.0 for k in keys}

    region = max(props, key=lambda x: x.area)
    minr, minc, maxr, maxc = region.bbox
    bbox_h = maxr - minr
    bbox_w = maxc - minc

    feats["leaf_area"] = float(region.area)
    feats["leaf_perimeter"] = float(region.perimeter)
    feats["leaf_bbox_w"] = float(bbox_w)
    feats["leaf_bbox_h"] = float(bbox_h)
    feats["leaf_aspect_ratio"] = float(bbox_w / (bbox_h + 1e-12))
    feats["leaf_extent"] = float(region.extent)
    feats["leaf_solidity"] = float(region.solidity)
    feats["leaf_equiv_diameter"] = float(region.equivalent_diameter_area)
    feats["leaf_eccentricity"] = float(region.eccentricity)
    return feats


def extract_hog_features(img_gray):
    feats = {}
    hog_vec = hog(
        img_gray,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    for i, val in enumerate(hog_vec):
        feats[f"hog_{i}"] = float(val)

    if cv2 is None:
        raise ImportError(f"OpenCV (cv2) failed to import: {_cv2_import_error}")

    grad_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    feats["grad_mean"] = float(np.mean(grad_mag))
    feats["grad_std"] = float(np.std(grad_mag))
    return feats


def extract_lesion_features(img_rgb):
    feats = {}
    lesion_mask = create_lesion_mask(img_rgb)
    banana_mask = create_banana_mask(img_rgb)
    lesion_mask = cv2.bitwise_and(lesion_mask, lesion_mask, mask=banana_mask)

    labeled = label(lesion_mask > 0)
    props = regionprops(labeled)

    banana_area = np.sum(banana_mask > 0)
    lesion_area = np.sum(lesion_mask > 0)

    feats["lesion_area"] = float(lesion_area)
    feats["lesion_ratio"] = float(lesion_area / (banana_area + 1e-12))
    feats["lesion_count"] = float(len(props))

    if not props:
        feats["lesion_mean_area"] = 0.0
        feats["lesion_largest_area"] = 0.0
        feats["lesion_perimeter_sum"] = 0.0
    else:
        areas = [p.area for p in props]
        perimeters = [p.perimeter for p in props]
        feats["lesion_mean_area"] = float(np.mean(areas))
        feats["lesion_largest_area"] = float(np.max(areas))
        feats["lesion_perimeter_sum"] = float(np.sum(perimeters))
    return feats


def extract_features_from_bytes(image_bytes):
    decoded = decode_image(image_bytes)
    if decoded is None:
        raise ValueError("Could not decode image.")

    img_rgb, img_gray, img_hsv, img_lab = decoded
    features = {}
    features.update(extract_color_features(img_rgb, img_gray, img_hsv, img_lab))
    features.update(extract_glcm_features(img_gray))
    features.update(extract_lbp_features(img_gray))
    features.update(extract_shape_features(img_rgb))
    features.update(extract_hog_features(img_gray))
    features.update(extract_lesion_features(img_rgb))
    return features


def validate_banana_image(image_bytes, min_mask_ratio=0.03, max_mask_ratio=0.95):
    """
    Lightweight banana presence validation.
    Returns (is_banana, message).
    """
    decoded = decode_image(image_bytes)
    if decoded is None:
        return False, "Could not decode image."

    img_rgb, _, _, _ = decoded
    banana_mask = create_banana_mask(img_rgb)
    mask_ratio = float(np.mean(banana_mask > 0))

    if mask_ratio < min_mask_ratio:
        return (
            False,
            "This photo does not appear to contain a clear banana. Please upload a banana image.",
        )

    if mask_ratio > max_mask_ratio:
        return (
            False,
            "This photo is likely not a banana-focused image. Please upload a clearer banana photo.",
        )

    labeled = label(banana_mask > 0)
    props = regionprops(labeled)
    if not props:
        return False, "No banana-like region detected. Please upload a banana image."
    # At this point we have a non-empty mask and at least one region. To avoid
    # false negatives on real-world photos (tilted bunches, partial crops,
    # clustered bananas), avoid strict shape-based rejections. The presence of
    # a reasonable mask and a connected region is sufficient for our purposes.
    return True, "Banana detected."
