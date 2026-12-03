"""Streamlit Community Cloud frontend for the three verified EuroSAT checkpoints.

Deploy from the repository root with:
    streamlit run Web_App/app.py

All training and preprocessing metadata come from the actual saved checkpoints.
"""
from __future__ import annotations

import tempfile
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from batch_inference import MAX_IMAGES, classify_rgb_batch, classify_rgb_batch_comparison
from batch_analytics import results_to_csv, summary_to_csv, summarize_results
from image_upload import inspect_satellite_upload
from location_tab import render_location_tab
from smart_review import (
    comparison_results_to_csv,
    review_queue_to_csv,
    summarize_comparison_results,
)

from inference import (
    BAND_ORDER,
    MODEL_MS,
    MODEL_RGB_EFFICIENT,
    MODEL_RGB_RESNET,
    get_manifest,
    predict_ms,
    predict_rgb,
)

CLASS_DESCRIPTIONS = {
    "DesertBareLand": "Desert or bare land",
    "AnnualCrop": "Annual cropland",
    "Forest": "Forest",
    "HerbaceousVegetation": "Herbaceous vegetation",
    "Highway": "Highway",
    "Industrial": "Industrial area",
    "Pasture": "Pasture",
    "PermanentCrop": "Permanent cropland",
    "Residential": "Residential area",
    "River": "River",
    "SeaLake": "Sea or lake",
}


@st.cache_data(show_spinner=False)
def metrics_by_model() -> dict[str, dict]:
    """Use final-run manifest for displayed scores; no retraining or guessed metrics."""
    return {row["Model"]: row for row in get_manifest().get("metrics", [])}


def classify_ms_upload(content: bytes, *, confirmed_band_order: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="eurosat_ms_") as directory:
        path = Path(directory) / "upload.tif"
        path.write_bytes(content)
        return predict_ms(path, confirm_unlabeled_band_order=confirmed_band_order)


def display_prediction(result: dict) -> None:
    predicted = str(result["prediction"])
    score = float(result["model_score"])
    st.success(f"Predicted land type: {predicted}", icon="✅")
    st.metric("Top model score (not calibrated)", f"{score:.1%}")
    st.caption(CLASS_DESCRIPTIONS.get(predicted, predicted))
    st.subheader("Top 3 predictions")
    for rank, row in enumerate(result["top3"], 1):
        name = str(row["class_name"])
        value = float(row["score"])
        st.write(f"**{rank}. {name}** — {value:.1%}")
        st.progress(min(1.0, max(0.0, value)))
    st.caption("Softmax scores are not calibrated probabilities. Predictions are most reliable on EuroSAT-style satellite patches.")


def model_details(name: str) -> None:
    info = get_manifest()["models"][name]
    metrics = metrics_by_model().get(name, {})
    with st.expander("Model information and benchmark", expanded=False):
        st.write(f"**Architecture:** {info['architecture']}")
        st.write(f"**Classes:** {len(info['class_names'])}")
        st.write(f"**Input:** {info['input_channels']} channels, {info['image_size']} × {info['image_size']} after preprocessing")
        if metrics:
            benchmark = "EuroSAT + DesertBareLand" if info.get("release") == "rgb_v2" else "EuroSAT"
            st.write(f"**Held-out accuracy ({benchmark}):** {100 * float(metrics['Test accuracy']):.2f}% on {int(metrics['Test images']):,} images")
            st.write(f"**Macro F1:** {100 * float(metrics['Macro F1']):.2f}%")
        st.caption("Benchmarks from the final trained run, not a measurement of this uploaded image.")


def render_image_classifier() -> None:
    st.subheader("Classify a satellite image")
    st.caption("Upload a satellite patch. The app detects the image type and selects a trained model.")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Upload")
        upload = st.file_uploader("Satellite image", key="single_satellite_image")
        st.caption("JPG, PNG, WebP, or BMP up to 10 MiB. RGB or 13-band TIFF up to 25 MiB.")

    with right:
        st.markdown("#### Classification result")
    if upload is None:
        st.session_state.pop("last_image_prediction", None)
        right.info("Upload an image to see its detected type and model.")
        return

    content = upload.getvalue()
    upload_id = sha256(content).hexdigest()
    try:
        image = inspect_satellite_upload(content)
    except (ValueError, OSError, RuntimeError) as exc:
        st.session_state.pop("last_image_prediction", None)
        left.error(str(exc))
        return

    is_multispectral = image.rgb_image is None
    if is_multispectral:
        model_name = MODEL_MS
        image_type = "13-band multispectral TIFF"
    else:
        rgb_metrics = metrics_by_model()
        model_name = max(
            (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT),
            key=lambda label: float(rgb_metrics.get(label, {}).get("Macro F1", -1)),
        )
        image_type = f"{image.format_name} (RGB workflow)"

    with left:
        st.write(f"**Detected type:** {image_type}")
        st.write(f"**Selected model:** {model_name}")
        st.caption(f"{image.width:,} × {image.height:,} pixels")
        confirmed_band_order = False
        if is_multispectral:
            st.caption("The 13-band model expects Sentinel-2 pixel values on the original EuroSAT scale.")
            if image.needs_band_order_confirmation:
                st.warning("The TIFF has no readable Sentinel-2 band labels.")
                confirmed_band_order = st.checkbox(
                    "The TIFF uses EuroSAT band order and pixel-value scale.",
                    key=f"band_order_{upload_id}",
                )
                st.caption("Required order: " + ", ".join(BAND_ORDER))
        else:
            st.image(image.rgb_image, caption="Uploaded satellite patch", width="stretch")
        submitted = st.button(
            "Classify Image", type="primary", key="classify_single_image",
            disabled=image.needs_band_order_confirmation and not confirmed_band_order,
        )
        model_details(model_name)

    with right:
        if submitted:
            st.session_state.pop("last_image_prediction", None)
            try:
                with st.spinner(f"Running {model_name} on CPU..."):
                    if image.rgb_image is None:
                        result = classify_ms_upload(content, confirmed_band_order=confirmed_band_order)
                    else:
                        result = predict_rgb(image.rgb_image, model_name)
                st.session_state["last_image_prediction"] = (upload_id, result)
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Could not classify image: {exc}")
                return

        saved = st.session_state.get("last_image_prediction")
        if saved and saved[0] == upload_id:
            display_prediction(saved[1])
        else:
            st.info("Press **Classify Image** to run the selected model.")


def main() -> None:
    st.set_page_config(
        page_title="Land Type Classification | Satellite AI",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown("""
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1150px;}
      .hero-title {font-size:2.2rem; font-weight:800; letter-spacing:-.035em;}
      .hero-sub {color:#9eb4bd; margin:0 0 1.1rem 0;}
      .pill {display:inline-block; border:1px solid #28514e; background:#13382f;
             border-radius:999px; padding:4px 12px; color:#93e7ce; font-size:.8rem;}
      .muted {color:#9ab0b7; font-size:.91rem;}
    </style>
    """, unsafe_allow_html=True)

    manifest = get_manifest()
    rgb_v2 = manifest.get("rgb_release") == "V2"
    with st.sidebar:
        st.markdown("### 🛰️ Satellite AI")
        st.caption("Satellite land-cover classification")
        st.divider()
        st.markdown("**Three trained models**")
        for model_name in (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT, MODEL_MS):
            row = metrics_by_model().get(model_name)
            if row:
                st.write(f"{model_name}: **{100 * float(row['Test accuracy']):.2f}%**")
        st.divider()
        st.markdown("**Training dataset**")
        if rgb_v2:
            st.write("RGB V2 · EuroSAT + DesertBareLand · 11 classes")
            st.write("13-band model · EuroSAT · 10 classes")
        else:
            st.write("EuroSAT · 27,000 images · 10 classes")
            st.write("Train: 18,900 · Validation: 4,050 · Test: 4,050")
            st.caption(f"Run: {manifest.get('run_id', 'unknown')}")
        st.divider()
        st.caption("Models run on CPU. Location analysis fetches Sentinel-2 imagery.")

    st.markdown('<div class="pill">DEEP LEARNING · SATELLITE IMAGERY</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Land Type Classification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Classify land cover from a satellite image or a location.</div>',
        unsafe_allow_html=True,
    )

    tab_location, tab_image, tab_batch, tab_guide = st.tabs([
        "Classify a Location",
        "Classify an Image",
        "Batch Classification & Analytics",
        "About / Input Guide",
    ])
    with tab_image:
        render_image_classifier()

    with tab_location:
        render_location_tab(display_prediction)

    with tab_batch:
        st.subheader("Batch RGB classification & analytics")
        st.caption(
            "Process multiple EuroSAT-style satellite patches using the same checkpoints "
            "and preprocessing as the single-image interface. Scores are uncalibrated."
        )
        workflow_mode = st.radio(
            "Batch workflow",
            ["Single-model batch", "Multi-model comparison"],
            horizontal=True,
            key="batch_workflow_mode",
        )
        source_type = st.radio("Input source", ["Multiple images", "ZIP archive"], horizontal=True)
        with st.form("batch_rgb_classification", clear_on_submit=False):
            if source_type == "Multiple images":
                batch_uploads = st.file_uploader(
                    "Upload JPG/PNG images", type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True, key="batch_rgb_uploads",
                )
                zip_upload = None
            else:
                zip_upload = st.file_uploader(
                    "Upload a ZIP containing JPG/PNG images", type=["zip"], key="batch_zip_upload",
                )
                batch_uploads = []

            selected_model = None
            low_score_threshold = None
            margin_threshold = None
            if workflow_mode == "Single-model batch":
                selected_model = st.selectbox(
                    "RGB model for batch", [MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT], key="batch_model",
                )
            else:
                st.info(
                    "Both RGB models will process the same images. Models run sequentially to "
                    "reduce peak memory use; no retraining is performed."
                )
                enable_low_score_review = st.checkbox(
                    "Flag low Top-1 scores for human review (optional)", value=False,
                    key="smart_review_low_score_enabled",
                )
                if enable_low_score_review:
                    selected_low_score = st.slider(
                        "Low Top-1 score threshold", min_value=0.0, max_value=1.0,
                        value=0.60, step=0.05, key="smart_review_low_score_threshold",
                    )
                    low_score_threshold = (
                        float(selected_low_score) if isinstance(selected_low_score, (int, float)) else 0.60
                    )
                enable_margin_review = st.checkbox(
                    "Flag small Top-1 / Top-2 margins for human review (optional)",
                    value=False, key="smart_review_margin_enabled",
                )
                if enable_margin_review:
                    selected_margin = st.slider(
                        "Small margin threshold", min_value=0.0, max_value=1.0,
                        value=0.10, step=0.05, key="smart_review_margin_threshold",
                    )
                    margin_threshold = (
                        float(selected_margin) if isinstance(selected_margin, (int, float)) else 0.10
                    )
                st.caption(
                    "Model disagreement always enters the review queue. Optional score and margin "
                    "rules use each model's own uncalibrated scores; scores are not compared across models."
                )

            batch_size = st.select_slider("Inference batch size", options=[1, 2, 4, 8, 16], value=8)
            st.caption(
                f"Limit: {MAX_IMAGES} files per job, 10 MiB per image, 100 MiB total. "
                "ZIP: 50 MiB compressed. Images must be JPG/PNG satellite patches."
            )
            batch_submitted = st.form_submit_button(
                "🚀 Run Batch Classification" if workflow_mode == "Single-model batch"
                else "🚀 Compare Both RGB Models",
                type="primary", use_container_width=True,
            )

        if batch_submitted:
            progress_bar = st.progress(0.0)
            progress_text = st.empty()

            def update_progress(done: int, total: int) -> None:
                fraction = min(1.0, done / total) if total else 0.0
                progress_bar.progress(fraction)
                progress_text.caption(
                    f"Completed {done:,} / {total:,} model-image operations"
                    if workflow_mode == "Multi-model comparison"
                    else f"Processed {done:,} / {total:,} files"
                )

            try:
                with st.spinner("Running trained RGB model inference on CPU..."):
                    if workflow_mode == "Single-model batch":
                        batch_rows = classify_rgb_batch(
                            batch_uploads, selected_model, batch_size=batch_size,
                            zip_upload=zip_upload, on_progress=update_progress,
                        )
                        st.session_state["last_rgb_batch_report"] = {
                            "mode": "single",
                            "rows": batch_rows,
                            "model": selected_model,
                        }
                    else:
                        comparison_rows = classify_rgb_batch_comparison(
                            batch_uploads, batch_size=batch_size,
                            zip_upload=zip_upload,
                            low_score_threshold=low_score_threshold,
                            margin_threshold=margin_threshold,
                            on_progress=update_progress,
                        )
                        st.session_state["last_rgb_batch_report"] = {
                            "mode": "comparison",
                            "rows": comparison_rows,
                            "low_score_threshold": low_score_threshold,
                            "margin_threshold": margin_threshold,
                        }
                st.success("Batch classification finished.")
            except (ValueError, OSError, RuntimeError, FileNotFoundError) as exc:
                st.session_state.pop("last_rgb_batch_report", None)
                st.error(f"Batch classification could not start: {exc}")
            finally:
                progress_bar.empty()
                progress_text.empty()

        saved_report = st.session_state.get("last_rgb_batch_report")
        if saved_report and saved_report.get("mode") == "comparison":
            rows = saved_report["rows"]
            summary = summarize_comparison_results(rows)
            st.markdown("#### Multi-model comparison results")
            metric_cols = st.columns(5)
            metric_cols[0].metric("Uploaded", summary["total"])
            metric_cols[1].metric("Fully compared", summary["fully_compared"])
            metric_cols[2].metric(
                "Agreement rate",
                f"{summary['agreement_rate']:.1f}%" if summary["agreement_rate"] is not None else "—",
            )
            metric_cols[3].metric("Disagreements", summary["disagreement"])
            metric_cols[4].metric("Needs review", summary["review_required"])

            left_analytics, right_analytics = st.columns([3, 2], gap="large")
            with left_analytics:
                st.markdown("#### Comparison outcome distribution")
                distribution = pd.DataFrame(summary["status_distribution"])
                st.bar_chart(distribution.set_index("status")["count"])
            with right_analytics:
                st.markdown("#### Comparison summary")
                st.dataframe(
                    pd.DataFrame(summary["status_distribution"]),
                    use_container_width=True, hide_index=True,
                )

            st.markdown("#### Smart review queue")
            st.caption(
                "Disagreement and model failures are always flagged. Optional low-score and margin "
                "rules are heuristics, not calibrated confidence estimates."
            )
            status_choice = st.selectbox(
                "Filter by comparison status",
                ["All", "agreement", "disagreement", "partial_failure", "failed"],
                key="comparison_status_filter",
            )
            review_only = st.checkbox(
                "Show only images requiring human review", value=False,
                key="comparison_review_only",
            )
            class_filter = st.multiselect(
                "Filter by predicted class (either model)",
                options=list(manifest["classes"]), key="comparison_class_filter",
            )
            filtered = [
                row for row in rows
                if (status_choice == "All" or row["comparison_status"] == status_choice)
                and (not review_only or row["review_required"])
                and (
                    not class_filter
                    or row["resnet50_prediction"] in class_filter
                    or row["efficientnet_prediction"] in class_filter
                )
            ]
            st.dataframe(pd.DataFrame(filtered), use_container_width=True, hide_index=True)
            download_all, download_review = st.columns(2)
            with download_all:
                st.download_button(
                    "⬇️ Download all comparison results",
                    data=comparison_results_to_csv(rows),
                    file_name="model_comparison_results.csv", mime="text/csv",
                    use_container_width=True, key="download_model_comparison",
                )
            with download_review:
                st.download_button(
                    "⬇️ Download human review queue",
                    data=review_queue_to_csv(rows),
                    file_name="smart_review_queue.csv", mime="text/csv",
                    use_container_width=True, key="download_smart_review_queue",
                )
            thresholds = []
            if saved_report.get("low_score_threshold") is not None:
                thresholds.append(f"low Top-1 < {saved_report['low_score_threshold']:.2f}")
            if saved_report.get("margin_threshold") is not None:
                thresholds.append(f"Top-1/Top-2 margin < {saved_report['margin_threshold']:.2f}")
            st.caption(
                "Optional review rules: " + (", ".join(thresholds) if thresholds else "disabled") +
                ". Agreement does not prove correctness; inspect flagged images before operational decisions."
            )
        elif saved_report:
            rows = saved_report["rows"]
            summary = summarize_results(rows, list(manifest["classes"]))
            st.markdown(f"#### Results — {saved_report['model']}")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Uploaded", summary["total"])
            col2.metric("Successful", summary["successful"])
            col3.metric("Failed", summary["failed"])
            col4.metric(
                "Mean Top-1 score (uncalibrated)",
                f"{summary['mean_top1_score']:.1%}" if summary["mean_top1_score"] is not None else "—",
            )
            left_analytics, right_analytics = st.columns([3, 2], gap="large")
            with left_analytics:
                st.markdown("#### Predicted class distribution")
                distribution = pd.DataFrame(summary["distribution"])
                st.bar_chart(distribution.set_index("class")["count"])
                st.caption(
                    "Counts and percentages refer to successfully classified images, "
                    "not real-world geographic area coverage."
                )
            with right_analytics:
                st.markdown("#### Class summary")
                st.dataframe(
                    pd.DataFrame(summary["distribution"]),
                    use_container_width=True, hide_index=True,
                )
            st.markdown("#### Detailed image results")
            choice = st.selectbox("Filter by status", ["All", "success", "error"], key="batch_status_filter")
            classes_filter = st.multiselect(
                "Filter by predicted class (leave empty for all)",
                options=list(manifest["classes"]), key="batch_class_filter",
            )
            filtered = [
                row for row in rows
                if (choice == "All" or row["status"] == choice)
                and (not classes_filter or row["predicted_class"] in classes_filter)
            ]
            st.dataframe(pd.DataFrame(filtered), use_container_width=True, hide_index=True)
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "⬇️ Download detailed CSV", data=results_to_csv(rows),
                    file_name="batch_classification_results.csv", mime="text/csv",
                    use_container_width=True, key="download_batch_details",
                )
            with dl2:
                st.download_button(
                    "⬇️ Download class summary CSV", data=summary_to_csv(summary),
                    file_name="batch_class_distribution.csv", mime="text/csv",
                    use_container_width=True, key="download_batch_summary",
                )
            st.caption(
                "Reports include unsuccessful files. Predictions may be unreliable "
                "for non-EuroSAT images; review them before operational use."
            )
        else:
            st.info("Choose a workflow, upload multiple images or a ZIP, and run batch classification.")

    with tab_guide:
        st.subheader("Supported image inputs")
        st.write("Upload a satellite patch under **Classify an Image**. The app reads the file format "
                 "and TIFF band information before selecting a model.")
        st.write(
            "- JPG, PNG, WebP, BMP, and 8-bit RGB TIFF use the RGB model with the highest benchmark Macro F1."
        )
        st.write(
            "- Compatible 13-band Sentinel-2 TIFFs use ResNet50 Multispectral. "
            "Unlabeled TIFFs require confirmation of the band order and scale."
        )
        st.write("- Use satellite imagery. The models were trained to classify land cover.")
        st.divider()
        st.subheader("Land-cover classes")
        grid = st.columns(2)
        for i, name in enumerate(manifest["classes"]):
            caption = CLASS_DESCRIPTIONS[name]
            grid[i % 2].write(f"**{name}** — {caption}")
        st.divider()
        st.markdown("**Important limitations**")
        if rgb_v2:
            st.write("- DesertBareLand is available with the RGB models. The 13-band model predicts the 10 EuroSAT classes.")
            st.write("- DesertBareLand test images come from held-out source scenes. EuroSAT uses the original image-level split.")
        else:
            st.write("- The models predict the 10 EuroSAT classes. Unknown land types can be forced into a known category.")
            st.write("- EuroSAT results use an image-level stratified test split.")
        st.write("- RGB inputs use ImageNet normalization and 224×224 resizing; the 13-band model uses training-only band statistics saved in its checkpoint.")
        st.write("- An external 13-band TIFF might have a different band order, missing B10, or a different radiometric scale; do not assume compatibility.")
        st.write("- The percentages shown with predictions are uncalibrated softmax scores, not guarantees of correctness.")
        if rgb_v2:
            st.caption("RGB results come from the Colab V2 test summary. The 13-band results come from the EuroSAT deployment manifest.")
        else:
            st.caption("Source: final_run_audit.json and deployment_manifest.json from the executed graduation-project notebook.")

    st.divider()
    st.caption("Graduation Project · Land Type Classification Using Deep Learning and Satellite Imagery · Powered by PyTorch and Streamlit")


if __name__ == "__main__":
    main()
