import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def main(args):
    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.validation_csv)
    test_df = pd.read_csv(args.test_csv)

    excluded_cols = {"image_id", "label", "filepath"}
    candidate_cols = [c for c in train_df.columns if c not in excluded_cols]

    # Force feature columns to numeric; non-numeric values become NaN and are handled by imputer.
    for c in candidate_cols:
        train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
        val_df[c] = pd.to_numeric(val_df[c], errors="coerce")
        test_df[c] = pd.to_numeric(test_df[c], errors="coerce")

    feature_cols = [c for c in candidate_cols if np.issubdtype(train_df[c].dtype, np.number)]
    if not feature_cols:
        raise RuntimeError(
            "No numeric feature columns found for training.\n"
            f"Columns detected: {list(train_df.columns)}\n\n"
            "Your CSV appears to contain only metadata (e.g., image_path,label).\n"
            "Please provide extracted feature CSVs such as:\n"
            "- train_all_features.csv / validation_all_features.csv / test_all_features.csv, or\n"
            "- train_color.csv / validation_color.csv / test_color.csv with numeric feature columns.\n"
            "If you only have image paths, run feature extraction first."
        )

    X_train = train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_df["label"])
    y_val = encoder.transform(val_df["label"])
    y_test = encoder.transform(test_df["label"])

    imputer = SimpleImputer(strategy="mean")
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    selector = SelectKBest(score_func=f_classif, k=args.k_features)
    X_train = selector.fit_transform(X_train, y_train)
    X_val = selector.transform(X_val)
    X_test = selector.transform(X_test)

    model = SVC(
        C=10,
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_metrics = evaluate(y_val, val_pred)
    test_metrics = evaluate(y_test, test_pred)

    print("Validation metrics:", val_metrics)
    print("Test metrics:", test_metrics)

    os.makedirs(args.output_dir, exist_ok=True)
    bundle_path = os.path.join(args.output_dir, "best_model_bundle.joblib")
    bundle = {
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
        "selector": selector,
        "feature_columns": feature_cols,
        "selected_feature_count": args.k_features,
        "class_names": encoder.classes_.tolist(),
        "label_encoder": encoder,
    }
    joblib.dump(bundle, bundle_path)
    print(f"Saved model bundle -> {bundle_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and export the best banana ripeness model.")
    # Default to 'OUTPUT' (uppercase) to match this repo and to avoid
    # case-sensitivity issues on Linux deployment targets.
    parser.add_argument("--train-csv", default=os.path.join("OUTPUT", "train_all_features.csv"))
    parser.add_argument("--validation-csv", default=os.path.join("OUTPUT", "validation_all_features.csv"))
    parser.add_argument("--test-csv", default=os.path.join("OUTPUT", "test_all_features.csv"))
    parser.add_argument("--k-features", type=int, default=50)
    parser.add_argument("--output-dir", default="model_artifacts")
    main(parser.parse_args())
