import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile


def run_step(command, description):
    print(f"\n[STEP] {description}")
    print(" ".join(command))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"Step failed: {description} (exit code {completed.returncode})")


def ensure_python_modules():
    required = {
        "tqdm": "tqdm",
    }
    missing = [pkg for mod, pkg in required.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"\n[STEP] Install missing dependencies: {', '.join(missing)}")
    completed = subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Failed to install required modules ({', '.join(missing)}). "
            "Run pip install -r requirements.txt and try again."
        )


def build_sanitized_notebook_copy(notebook_path):
    """
    Create a temporary notebook copy with cleared outputs to avoid
    schema-validation failures from malformed historical outputs.
    """
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cleaned_source = []
            for line in cell.get("source", []):
                if "google.colab" in line or "drive.mount(" in line:
                    continue
                cleaned_source.append(line)
            cell["source"] = cleaned_source
            cell["outputs"] = []
            cell["execution_count"] = None

    temp_dir = tempfile.mkdtemp(prefix="banana_nbexec_")
    temp_notebook = os.path.join(temp_dir, os.path.basename(notebook_path))
    with open(temp_notebook, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False)
    return temp_notebook


def find_training_csvs():
    def has_usable_features(csv_path):
        if not (os.path.exists(csv_path) and os.path.getsize(csv_path) > 0):
            return False
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
            lower = [h.strip().lower() for h in header]
            if "label" not in lower:
                return False
            metadata = {"label", "image_id", "image_path", "filepath"}
            feature_cols = [h for h in lower if h and h not in metadata]
            return len(feature_cols) > 0
        except Exception:
            return False

    def triplet_ok(train_csv, val_csv, test_csv):
        return all(has_usable_features(p) for p in [train_csv, val_csv, test_csv])

    candidates = [
        (
            os.path.join("OUTPUT", "train_all_features.csv"),
            os.path.join("OUTPUT", "validation_all_features.csv"),
            os.path.join("OUTPUT", "test_all_features.csv"),
            "all_features (OUTPUT/)",
        ),
        (
            "train_all_features.csv",
            "validation_all_features.csv",
            "test_all_features.csv",
            "all_features (project root)",
        ),
        (
            os.path.join("OUTPUT", "train_color.csv"),
            os.path.join("OUTPUT", "validation_color.csv"),
            os.path.join("OUTPUT", "test_color.csv"),
            "color_features (OUTPUT/)",
        ),
        (
            "train_color.csv",
            "validation_color.csv",
            "test_color.csv",
            "color_features (project root)",
        ),
    ]
    for train_csv, val_csv, test_csv, label in candidates:
        if triplet_ok(train_csv, val_csv, test_csv):
            return train_csv, val_csv, test_csv, label
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Run notebook export, train model bundle, and optionally launch Streamlit app."
    )
    parser.add_argument(
        "--skip-notebook",
        action="store_true",
        help="Legacy flag. Notebook execution is optional and off by default.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip model training and use existing model_artifacts/best_model_bundle.joblib.",
    )
    parser.add_argument(
        "--run-app",
        action="store_true",
        help="Launch Streamlit app after training.",
    )
    parser.add_argument(
        "--notebook",
        default="BananaImageClassification.ipynb",
        help="Notebook path to execute for feature export.",
    )
    parser.add_argument(
        "--kernel",
        default="python3",
        help="Jupyter kernel name used by nbconvert.",
    )
    parser.add_argument(
        "--force-notebook",
        action="store_true",
        help="Force notebook execution after direct extractor step.",
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional dataset root containing train/validation/test folders.",
    )
    parser.add_argument(
        "--use-notebook",
        action="store_true",
        help="Use notebook extraction path (fallback), not recommended.",
    )
    args = parser.parse_args()
    ensure_python_modules()

    existing_csvs = find_training_csvs()

    # Primary path: direct Python extractor (more reliable than notebook execution).
    if not existing_csvs or args.force_notebook:
        extract_cmd = [sys.executable, "build_features.py"]
        if args.dataset_root:
            extract_cmd += ["--dataset-root", args.dataset_root]
        run_step(extract_cmd, "Extract handcrafted features from dataset folders")

    # Optional fallback path for notebook-specific workflows.
    if args.use_notebook and not args.skip_notebook:
        if not os.path.exists(args.notebook):
            raise FileNotFoundError(f"Notebook not found: {args.notebook}")
        temp_notebook = build_sanitized_notebook_copy(args.notebook)
        run_step(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                f"--ExecutePreprocessor.kernel_name={args.kernel}",
                "--output",
                "executed_notebook.ipynb",
                temp_notebook,
            ],
            "Execute notebook to generate output CSV files",
        )

    csvs = find_training_csvs()
    if csvs:
        print(f"\n[INFO] Training data source: {csvs[3]}")
    elif not args.skip_train:
        raise RuntimeError(
            "No usable training CSV triplet found.\n"
            "Expected one of:\n"
            "- OUTPUT/train_all_features.csv, OUTPUT/validation_all_features.csv, OUTPUT/test_all_features.csv\n"
            "- train_all_features.csv, validation_all_features.csv, test_all_features.csv\n"
            "- OUTPUT/train_color.csv, OUTPUT/validation_color.csv, OUTPUT/test_color.csv\n"
            "- train_color.csv, validation_color.csv, test_color.csv"
        )

    if not args.skip_train:
        run_step(
            [
                sys.executable,
                "train_best_model.py",
                "--train-csv",
                csvs[0],
                "--validation-csv",
                csvs[1],
                "--test-csv",
                csvs[2],
            ],
            "Train best model and export bundle",
        )
    else:
        print("\n[SKIP] Model training")

    if args.run_app:
        print("\n[STEP] Launch Streamlit app")
        print("streamlit run app.py")
        # Keep app as foreground process so user can interact.
        subprocess.run(["streamlit", "run", "app.py"], check=False)
    else:
        print("\n[DONE] Pipeline completed. To launch app, run: streamlit run app.py")


if __name__ == "__main__":
    main()
