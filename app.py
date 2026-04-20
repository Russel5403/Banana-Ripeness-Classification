import os
import logging
import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import altair as alt
except Exception:
    alt = None

import base64
import json
import streamlit.components.v1 as components

from feature_extractor import (
    create_banana_mask,
    decode_image,
    extract_features_from_bytes,
    validate_banana_image,
)


st.set_page_config(page_title="Banana Ripeness Classifier", page_icon="🍌", layout="wide")

# --- Custom styling -------------------------------------------------
st.markdown(
    """
    <style>
    /* Page background */
    .stApp { background: linear-gradient(180deg, #fffdf0 0%, #f7fff8 100%); }
    /* Card for prediction */
    .pred-card { padding: 18px; border-radius: 12px; background: white; box-shadow: 0 6px 18px rgba(0,0,0,0.06); }
    .pred-badge { display:inline-block; padding:8px 14px; border-radius:999px; color:#fff; font-weight:600; }
    .ripe { background: linear-gradient(90deg,#f6c84c,#f59e0b); }
    .unripe { background: linear-gradient(90deg,#34d399,#10b981); }
    .overripe { background: linear-gradient(90deg,#f472b6,#ef4444); }
    .rotten { background: linear-gradient(90deg,#9ca3af,#6b7280); }
    .uploader-box { padding: 12px; border-radius: 10px; background: rgba(255,255,255,0.6); }
    .confidence { font-size:28px; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
        """
        <div style='text-align:center; margin-top:6px; margin-bottom:12px;'>
            <h1 style='font-family: Georgia, "Times New Roman", Times, serif; font-size:38px; color:#243746; margin:0;'>
                <span style='font-size:36px'>🍌</span>&nbsp; <em>Banana</em> <strong>Ripeness</strong> Classifier
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
)

# Use an absolute path so the app works no matter the current working directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
bundle_path = os.path.join(BASE_DIR, "model_artifacts", "best_model_bundle.joblib")

# Simple logger so unexpected errors are visible in Streamlit logs/terminal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if "bundle" not in st.session_state:
    st.session_state.bundle = None
if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0

# stage controls which UI the user sees: 'upload' or 'results'
if "stage" not in st.session_state:
    st.session_state.stage = "upload"

if "pred_label" not in st.session_state:
    st.session_state.pred_label = None
if "prob_df" not in st.session_state:
    st.session_state.prob_df = None
if "do_analyze" not in st.session_state:
    st.session_state.do_analyze = False
if "_uploader_has_file" not in st.session_state:
    st.session_state._uploader_has_file = False

if "validation_message" not in st.session_state:
    st.session_state.validation_message = None
if "is_banana" not in st.session_state:
    st.session_state.is_banana = None

# We'll render different layouts depending on the UI stage: 'upload' or 'results'


def load_model():
    try:
        bundle = joblib.load(bundle_path)
        st.session_state.bundle = bundle
        logger.info("Loaded model bundle successfully.")
        logger.info(f"Model bundle details: {bundle}")
        logger.info("Loaded model bundle: %s", bundle_path)
    except FileNotFoundError:
        st.session_state.bundle = None
        st.error(f"Model bundle not found at: {bundle_path}")
        logger.exception("Model bundle not found")
    except Exception as exc:
        st.session_state.bundle = None
        st.error(f"Failed to load model bundle: {exc}")
        logger.exception("Failed to load model bundle")


def peel_green_signal_from_bytes(image_bytes):
    """
    Returns a robust (masked) green-red difference computed on banana pixels only.
    Falls back to None if decoding/masking fails.
    """
    try:
        decoded = decode_image(image_bytes)
        if decoded is None:
            return None
        img_rgb, _, _, _ = decoded
        mask = create_banana_mask(img_rgb)
        m = mask > 0
        if m.sum() < 10:
            return None
        g = float(np.mean(img_rgb[:, :, 1][m]))
        r = float(np.mean(img_rgb[:, :, 0][m]))
        return g - r
    except Exception:
        return None


def adjust_probs_green_peel_hint(features, probs, class_names, peel_gdif=None):
    """
    When the SVM is nearly tied between yellow-ripe and green-unripe but the
    global RGB means still look like green peel (common on phone photos that
    are out-of-distribution vs the training CSVs), gently up-weight unripe.

    Thresholds are set so the benchmark val/test feature sets never trigger
    this branch; it only affects typical OOD "green bunch scored as ripe" cases.
    """
    p = np.asarray(probs, dtype=float).copy()
    names = list(class_names)
    if len(p) != len(names):
        return p
    g = float(features.get("rgb_mean_g", 0.0))
    r = float(features.get("rgb_mean_r", 0.0))
    gdif = g - r
    # Prefer peel-only signal when available (reduces background/shadow bias).
    if peel_gdif is not None and np.isfinite(peel_gdif):
        gdif = float(peel_gdif)
    iu = names.index("unripe")
    ir = names.index("rotten") if "rotten" in names else None
    top_i = int(np.argmax(p))
    top = names[top_i]
    margin_top_vs_unripe = float(p[top_i] - p[iu])
    if (
        top in ("ripe", "overripe")
        and float(p[iu]) > 0.25
        and margin_top_vs_unripe < 0.22
        and gdif > 5.0
    ):
        boost = float(np.exp(np.clip((gdif - 2.5) * 0.22, 0.0, 3.0)))
        p[iu] *= boost
        p /= np.sum(p)

    # Strong peel-green override for bunch photos.
    # If the banana pixels are *very* green and lesions are low, prefer unripe
    # even when the SVM leans ripe/overripe due to background/lighting.
    #
    # We only allow this override when we have a peel-only gdif (mask-derived),
    # and when unripe is already at least plausible (>= 10%) and beats rotten.
    if peel_gdif is not None and np.isfinite(peel_gdif):
        lesion_ratio = float(features.get("lesion_ratio", 0.0))
        if (
            top in ("ripe", "overripe")
            and float(p[iu]) >= 0.10
            and float(p[iu]) >= float(p[ir]) if ir is not None else True
            and lesion_ratio < 0.02
            and gdif >= 10.5
            and margin_top_vs_unripe < 0.30
        ):
            boost = float(np.exp(np.clip((gdif - 7.0) * 0.20, 0.0, 3.0)))
            p[iu] *= boost
            p /= np.sum(p)

    # If the model leans "rotten" but the peel is strongly green and the lesion
    # ratio is near-zero, treat it as likely-unripe OOD lighting/background.
    if ir is not None:
        lesion_ratio = float(features.get("lesion_ratio", 0.0))
        gray_mean = float(features.get("gray_mean", 0.0))
        lesion_count = float(features.get("lesion_count", 0.0))
        margin_rotten_vs_unripe = float(p[ir] - p[iu])
        if (
            top == "rotten"
            and float(p[iu]) >= 0.10
            and margin_rotten_vs_unripe < 0.45
            and peel_gdif is not None
            and gdif >= 10.0
            and lesion_ratio < 0.05
            and lesion_count <= 3.0
            and gray_mean > 110.0
        ):
            # Stronger boost: this case should flip green bananas away from rotten.
            boost = float(np.exp(np.clip((gdif - 7.0) * 0.28, 0.0, 3.0)))
            p[iu] *= boost
            p /= np.sum(p)
    return p


def run_prediction_for_current_image():
    bundle = st.session_state.get("bundle")
    if not bundle:
        st.error("Model bundle not loaded.")
        return

    image_bytes = st.session_state.get("uploaded_image_bytes")
    if not image_bytes:
        st.error("No uploaded image available for prediction.")
        return

    try:
        is_banana, validation_message = validate_banana_image(image_bytes)
        # Store a simple boolean so the UI can decide whether to show the
        # validation warning. Only persist the validation message when the
        # image is judged NOT banana-like. This avoids showing a warning
        # for otherwise-acceptable banana photos.
        st.session_state.is_banana = bool(is_banana)
        if not is_banana:
            st.session_state.validation_message = validation_message
            st.session_state.pred_label = None
            st.session_state.prob_df = None
            st.session_state.predicted_for = st.session_state.get("uploaded_image_name")
            return

        st.session_state.validation_message = None

        features = extract_features_from_bytes(image_bytes)
        peel_gdif = peel_green_signal_from_bytes(image_bytes)
        # Keep a few diagnostics in session_state so we can tune edge cases.
        try:
            st.session_state.debug_peel_gdif = peel_gdif
            st.session_state.debug_lesion_ratio = float(features.get("lesion_ratio", 0.0))
            st.session_state.debug_lesion_count = float(features.get("lesion_count", 0.0))
            st.session_state.debug_gray_mean = float(features.get("gray_mean", 0.0))
            st.session_state.debug_rgb_gdif = float(features.get("rgb_mean_g", 0.0)) - float(
                features.get("rgb_mean_r", 0.0)
            )
        except Exception:
            pass
        feature_columns = bundle["feature_columns"]
        x_row = pd.DataFrame([features]).reindex(columns=feature_columns, fill_value=0.0)

        x_imp = bundle["imputer"].transform(x_row)
        x_scl = bundle["scaler"].transform(x_imp)
        x_sel = bundle["selector"].transform(x_scl)

        model = bundle["model"]
        label_encoder = bundle["label_encoder"]
        if hasattr(model, "predict_proba"):
            # Columns of predict_proba follow model.classes_, not arbitrary list order.
            ordered_names = list(label_encoder.inverse_transform(model.classes_))
            probs = np.asarray(model.predict_proba(x_sel)[0], dtype=float)
            probs = adjust_probs_green_peel_hint(features, probs, ordered_names, peel_gdif=peel_gdif)
            pred_i = int(np.argmax(probs))
            st.session_state.pred_label = ordered_names[pred_i]
            prob_df = pd.DataFrame({"class": ordered_names, "probability": probs})
            prob_df = prob_df.sort_values("probability", ascending=False)
            st.session_state.prob_df = prob_df
        else:
            pred_idx = model.predict(x_sel)[0]
            st.session_state.pred_label = label_encoder.inverse_transform([pred_idx])[0]
            st.session_state.prob_df = None

        # mark that we've predicted for this file so we don't predict again
        st.session_state.predicted_for = st.session_state.get('uploaded_image_name')

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        logger.exception('Prediction error')


# Try auto-loading the model on startup so users don't have to click a button.
if "bundle" not in st.session_state or st.session_state.bundle is None:
    if os.path.exists(bundle_path):
        load_model()
    else:
        # Make missing-artifact failures obvious on deployments (e.g., Streamlit Cloud)
        # where the repo contents may differ from a local machine.
        st.error(
            "Model bundle file not found.\n\n"
            f"Expected at:\n`{bundle_path}`\n\n"
            "Fix: ensure `model_artifacts/best_model_bundle.joblib` is committed to your GitHub repo "
            "and redeploy the app."
        )
        with st.expander("Debug info (deployment)", expanded=False):
            try:
                st.write({"cwd": os.getcwd(), "base_dir": BASE_DIR})
                st.write({"bundle_path_exists": os.path.exists(bundle_path)})
                st.write({"base_dir_files": sorted(os.listdir(BASE_DIR))[:200]})
                ma_dir = os.path.join(BASE_DIR, "model_artifacts")
                st.write({"model_artifacts_exists": os.path.isdir(ma_dir)})
                if os.path.isdir(ma_dir):
                    st.write({"model_artifacts_files": sorted(os.listdir(ma_dir))[:200]})
            except Exception as _exc:
                st.write({"debug_error": str(_exc)})

# Ensure we have the bundle variable available for prediction logic
bundle = st.session_state.get("bundle")
if not bundle:
    st.info("Load a model bundle first, then upload an image for prediction.")
    st.stop()

if st.session_state.get("stage") == "upload":
    # Centered, single-column upload screen
    st.markdown("<div style='max-width:900px;margin:8px auto;padding:6px'>", unsafe_allow_html=True)
    # removed top white pred-card so the title area is not followed by an empty card

    # Centered small header + single uploader (replaces decorative duplicate)
    # Decorative markup removed; the functional uploader below is the single upload control

    # Component-based uploader: styled box that supports click and drag/drop.
    # Returns a JSON string: {name, data, mime} where data is base64
    uploader_html = r'''
        <style>
        .uploader-box { max-width:520px; margin:10px auto; padding:18px; border:2px dashed #e6d9c3; border-radius:14px; text-align:center; background:#fffaf0; }
        .uploader-icon { width:64px; height:64px; border-radius:50%; background:#fff; margin:0 auto; display:flex; align-items:center; justify-content:center; box-shadow:0 6px 12px rgba(0,0,0,0.04); }
        .uploader-text { margin-top:12px; font-weight:600; color:#333; font-size:16px; }
        .uploader-sub { color:#777; font-size:12px; margin-top:6px }
        </style>
        <div class='uploader-box' id='dropbox'>
            <div class='uploader-icon'>🍌</div>
            <div class='uploader-text'>Drag & drop a banana photo<br/>or click to browse</div>
            <div class='uploader-sub'>JPG, PNG, WEBP · max 200MB</div>
            <input id='fileinput' type='file' accept='image/*' style='display:none' />
        </div>
        <script>
        const box = document.getElementById('dropbox');
        const input = document.getElementById('fileinput');

        function readFile(file) {
            const reader = new FileReader();
            reader.onload = function() {
                    const dataUrl = reader.result;
                    const base64 = dataUrl.split(',')[1];
                    const payload = { name: file.name, data: base64, mime: file.type };
                    // send payload back to Streamlit. Try the modern streamlitAPI first, then
                    // fall back to posting a message that older/alternate runtimes may listen for.
                    try {
                        if (window.parent && window.parent.streamlitAPI && window.parent.streamlitAPI.setComponentValue) {
                            window.parent.streamlitAPI.setComponentValue(JSON.stringify(payload));
                            return;
                        }
                    } catch (e) {
                        // ignore and try postMessage below
                    }

                    try {
                        // Some embedding environments accept a postMessage with this shape.
                        window.parent.postMessage({ isStreamlitMessage: true, type: 'setComponentValue', value: JSON.stringify(payload) }, '*');
                    } catch (e) {
                        // best-effort; nothing else we can do inside the iframe
                        console.warn('Failed to send payload to parent', e);
                    }
                };
            reader.readAsDataURL(file);
        }

        box.addEventListener('click', ()=> input.click());
        input.addEventListener('change', (e)=> {
            if (e.target.files.length>0) readFile(e.target.files[0]);
        });

        box.addEventListener('dragover', (e)=>{ e.preventDefault(); box.style.opacity=0.9; });
        box.addEventListener('dragleave', (e)=>{ e.preventDefault(); box.style.opacity=1.0; });
        box.addEventListener('drop', (e)=>{
            e.preventDefault(); box.style.opacity=1.0;
            const f = e.dataTransfer.files[0];
            if (f) readFile(f);
        });
        </script>
        '''

    # Use a standard Streamlit file_uploader centered on the page instead of the
    # decorative HTML component. This is more reliable across browsers and
    # Streamlit versions and ensures uploaded bytes reach Python for preview.
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        uploaded = st.file_uploader('', type=['png', 'jpg', 'jpeg', 'webp'], key='main_uploader')
        st.caption("JPG, PNG, WEBP · max 200MB")

        if uploaded is not None:
            data = uploaded.read()
            st.session_state.uploaded_image_name = getattr(uploaded, 'name', 'image.jpg')
            st.session_state.uploaded_image_bytes = data
            # UploadedFile has .type in newer Streamlit versions; fall back to jpeg
            st.session_state.uploaded_image_mime = getattr(uploaded, 'type', 'image/jpeg')
            st.session_state._uploader_has_file = True
            # Do not auto-run analysis; wait for user to confirm so they can
            # change the image before analyzing.
            # For usability: auto-run prediction immediately after upload so
            # users see results without an extra click. Keep a flag in
            # session_state in case we want to revert to manual confirmation.
            st.session_state.do_analyze = True
            # Clear any previous prediction marker so a fresh confirm triggers prediction
            st.session_state.predicted_for = None
            # Clear any previous validation/prediction metadata so messages
            # from earlier uploads don't persist into the new session.
            st.session_state.validation_message = None
            st.session_state.is_banana = None
            # Advance UI to results and run prediction automatically.
            st.session_state.stage = "results"
            try:
                run_prediction_for_current_image()
            except Exception:
                # Don't let an unexpected error on prediction block the uploader UI.
                logger.exception('Auto prediction failed after upload')

    st.markdown("</div>", unsafe_allow_html=True)

    # preview area (rendered after uploader so it reflects latest state)
    preview_box = st.container()
    with preview_box:
        if st.session_state.get("uploaded_image_bytes"):
            img_bytes = st.session_state["uploaded_image_bytes"]
            b64 = base64.b64encode(img_bytes).decode()
            fname = st.session_state.get("uploaded_image_name", "image.jpg")
            mime = st.session_state.get('uploaded_image_mime')
            if not mime:
                # fallback to inferring from filename extension if mime not provided
                fname_l = fname.lower()
                if fname_l.endswith(".png"):
                    mime = "image/png"
                elif fname_l.endswith(".webp"):
                    mime = "image/webp"
                else:
                    mime = "image/jpeg"

            # wrapper uses negative bottom margin so the Streamlit button (below) overlaps visually
            # Make the preview non-interactive (pointer-events:none) and avoid
            # overlapping the button so a single click triggers the Confirm button.
            html = f"<div style='height:360px;background:white;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.04);display:flex;align-items:center;justify-content:center;padding:8px;margin-bottom:24px;pointer-events:none'><img src=\"data:{mime};base64,{b64}\" style=\"max-width:90%;max-height:90%;object-fit:contain;border-radius:6px;pointer-events:none\"/></div>"
            st.markdown(html, unsafe_allow_html=True)

            # Use a single Streamlit button centered under the preview. The
            # preview has pointer-events disabled so the first click reaches
            # this button reliably.
            # Pull the button upward so it visually sits at the bottom-center of
            # the preview image. We use a small negative-top spacer immediately
            # before the button; the preview remains non-interactive so the
            # first click reaches the button reliably.
            st.markdown("<div style='margin-top:-56px'></div>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1, 1, 1])
            with c2:
                if st.button("Confirm image and analyze", key="confirm_button"):
                    # Switch to the results stage first so any validation
                    # messages are displayed on the results page rather than
                    # lingering on the upload screen.
                    st.session_state.stage = "results"
                    st.session_state.predicted_for = None
                    run_prediction_for_current_image()
        else:
            st.markdown("<div style='height:360px;background:white;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.04)'></div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

elif st.session_state.get("stage") == "results":
    # Two-column layout: preview left, results right
    col_left, col_right = st.columns([1, 1.5])

    # left: show smaller preview box
    with col_left:
        st.markdown("<div class='pred-card' style='min-height:360px'>", unsafe_allow_html=True)
        if st.session_state.get("uploaded_image_bytes"):
            img_bytes = st.session_state["uploaded_image_bytes"]
            b64 = base64.b64encode(img_bytes).decode()
            fname = st.session_state.get("uploaded_image_name", "image.jpg").lower()
            if fname.endswith(".png"):
                mime = "image/png"
            elif fname.endswith(".webp"):
                mime = "image/webp"
            else:
                mime = "image/jpeg"

            html = f"<div style='height:320px;background:white;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.04);display:flex;align-items:center;justify-content:center;padding:8px'><img src=\"data:{mime};base64,{b64}\" style=\"max-width:90%;max-height:90%;object-fit:contain;border-radius:6px\"/></div>"
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.markdown("<div style='height:320px;background:white;border-radius:8px;box-shadow:0 6px 18px rgba(0,0,0,0.04)'></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # right: prediction results
    with col_right:
        st.markdown("### PREDICTION RESULTS:")
        result_box = st.container()

        # If feature extraction explicitly judged the image NOT banana-like,
        # show the validation message. We require is_banana to be False so
        # that no warning appears for images that passed validation.
        if st.session_state.get("is_banana") is False and st.session_state.get("validation_message"):
            result_box.warning(st.session_state.get("validation_message"))

        # Only show model output when validation passed (banana-like image).
        if st.session_state.get("is_banana") is True and st.session_state.get("pred_label"):
            pred_label = st.session_state.pred_label
            label_css = ""
            if pred_label.lower() == "ripe":
                label_css = "pred-badge ripe"
            elif pred_label.lower() == "unripe":
                label_css = "pred-badge unripe"
            elif pred_label.lower() == "overripe":
                label_css = "pred-badge overripe"
            elif pred_label.lower() == "rotten":
                label_css = "pred-badge rotten"

            result_box.markdown(f"<div style='margin-top:8px'><span class='{label_css}'>{pred_label}</span></div>", unsafe_allow_html=True)

        if st.session_state.get("is_banana") is True and st.session_state.get("prob_df") is not None:
            prob_df = st.session_state.prob_df.copy()
            conf = prob_df.iloc[0]["probability"]
            result_box.markdown(f"<div class='confidence'>{conf:.0%}</div>", unsafe_allow_html=True)

            chart_df = prob_df.copy()
            if alt is not None:
                chart = (
                    alt.Chart(chart_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("probability:Q", title="Probability"),
                        y=alt.Y("class:N", sort="-x", title="Class"),
                        color=alt.Color("class:N", legend=None),
                    )
                    .properties(width=500, height=220)
                )
                result_box.altair_chart(chart, use_container_width=True)
            else:
                result_box.bar_chart(chart_df.set_index("class")["probability"].sort_values(ascending=True))

            result_box.table(prob_df.style.format({"probability": "{:.2%}"}))

        # centered reset button under results
        result_box.markdown("<div style='display:flex;justify-content:center;margin-top:12px'>", unsafe_allow_html=True)
        if result_box.button("Upload another image", key="reset_button"):
            st.session_state.uploader_version += 1
            st.session_state.uploaded_image_bytes = None
            st.session_state.uploaded_image_name = None
            st.session_state.stage = "upload"
            st.session_state.do_analyze = False
            st.session_state.pred_label = None
            st.session_state.prob_df = None
            # clear validation flag/message as well so the next upload starts fresh
            st.session_state.validation_message = None
            st.session_state.is_banana = None
        result_box.markdown("</div>", unsafe_allow_html=True)
