import argparse
import os

import cv2
import pandas as pd
from tqdm import tqdm

from feature_extractor import (
    extract_color_features,
    extract_glcm_features,
    extract_hog_features,
    extract_lbp_features,
    extract_lesion_features,
    extract_shape_features,
)


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
DEFAULT_CLASSES = ["overripe", "ripe", "rotten", "unripe"]
FIXED_SIZE = (256, 256)


def read_image(filepath, size=FIXED_SIZE):
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return None
    img_bgr = cv2.resize(img_bgr, size)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    return img_rgb, img_gray, img_hsv, img_lab


def resolve_dataset_root(project_root):
    direct = all(os.path.isdir(os.path.join(project_root, s)) for s in ["train", "validation", "test"])
    if direct:
        return project_root
    nested = os.path.join(project_root, "dataset")
    return nested


def list_images(subset_dir, class_names):
    rows = []
    for label in class_names:
        class_dir = os.path.join(subset_dir, label)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith(IMAGE_EXTENSIONS):
                rows.append(
                    {
                        "image_id": fname,
                        "label": label,
                        "filepath": os.path.join(class_dir, fname),
                    }
                )
    return rows


def extract_all_features_from_record(filepath):
    result = read_image(filepath)
    if result is None:
        return None
    img_rgb, img_gray, img_hsv, img_lab = result
    feats = {}
    feats.update(extract_color_features(img_rgb, img_gray, img_hsv, img_lab))
    feats.update(extract_glcm_features(img_gray))
    feats.update(extract_lbp_features(img_gray))
    feats.update(extract_shape_features(img_rgb))
    feats.update(extract_hog_features(img_gray))
    feats.update(extract_lesion_features(img_rgb))
    return feats


def build_subset_csv(dataset_root, output_root, subset_name, class_names):
    subset_dir = os.path.join(dataset_root, subset_name)
    rows = list_images(subset_dir, class_names)
    if not rows:
        raise RuntimeError(f"No images found for subset '{subset_name}' in: {subset_dir}")

    records = []
    for row in tqdm(rows, desc=f"{subset_name} feature extraction"):
        feats = extract_all_features_from_record(row["filepath"])
        if feats is None:
            continue
        record = {"image_id": row["image_id"], "label": row["label"]}
        record.update(feats)
        records.append(record)

    if not records:
        raise RuntimeError(f"All images failed decoding for subset '{subset_name}'.")

    df = pd.DataFrame(records)
    out_csv = os.path.join(output_root, f"{subset_name}_all_features.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} shape={df.shape}")
    return out_csv


def main():
    parser = argparse.ArgumentParser(description="Build handcrafted feature CSVs directly from local dataset folders.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--dataset-root", default=None)
    # IMPORTANT: default to 'OUTPUT' (uppercase) because this repo already ships
    # precomputed CSVs in that folder, and Linux filesystems are case-sensitive.
    parser.add_argument("--output-root", default="OUTPUT")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    dataset_root = os.path.abspath(args.dataset_root) if args.dataset_root else resolve_dataset_root(project_root)
    output_root = os.path.abspath(os.path.join(project_root, args.output_root))
    os.makedirs(output_root, exist_ok=True)

    print(f"Project root: {project_root}")
    print(f"Dataset root: {dataset_root}")
    print(f"Output root : {output_root}")

    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    for subset in ["train", "validation", "test"]:
        build_subset_csv(dataset_root, output_root, subset, args.classes)

    print("Feature extraction complete.")


if __name__ == "__main__":
    main()
