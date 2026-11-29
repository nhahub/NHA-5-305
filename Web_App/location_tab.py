"""Streamlit flow for classifying a location."""
from collections import Counter

from PIL import Image
import streamlit as st

from inference import MODEL_RGB_EFFICIENT, MODEL_RGB_RESNET, load_model, predict_tensors, preprocess_rgb
from location_imagery import (
    AREA_WIDTHS_M, TILE_METERS, TILE_PIXELS,
    fetch_satellite_patch, parse_location, valid_tiles,
)


BOTH_MODELS = "Compare both RGB models"


def classify_patch(patch, selection):
    import torch

    tiles = list(valid_tiles(patch.clear))
    images = [Image.fromarray(patch.rgb[row:row + TILE_PIXELS, col:col + TILE_PIXELS]) for row, col in tiles]
    if not images:
        raise ValueError("This image has no tiles with enough clear coverage.")
    models = (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT) if selection == BOTH_MODELS else (selection,)
    results = {}
    for label in models:
        model, checkpoint = load_model(label)
        prepared = [preprocess_rgb(image, checkpoint) for image in images]
        predictions = []
        for start in range(0, len(prepared), 4):
            batch = torch.cat(prepared[start:start + 4], dim=0)
            predictions.extend(predict_tensors(model, checkpoint, batch))
        results[label] = predictions
        del model, checkpoint
    return results


def display_tile_summary(predictions):
    counts = Counter(row["prediction"] for row in predictions)
    ordered = sorted(counts.items(), key=lambda entry: (-entry[1], entry[0]))
    highest = ordered[0][1]
    leaders = [label for label, count in ordered if count == highest]
    if len(leaders) == 1:
        st.write(f"**Most common prediction:** {leaders[0]}")
    else:
        st.write(f"**Tied predictions:** {', '.join(leaders)}")
    st.table([{"Predicted class": label, "Tiles": count, "Share of classified tiles": f"{count / len(predictions):.0%}"}
              for label, count in ordered])


def render_location_tab(display_prediction):
    st.subheader("Classify a location")
    st.caption("Enter a pin or coordinates to view recent Sentinel-2 imagery and land-cover predictions.")
    with st.form("location_classification"):
        text = st.text_input("Google Maps link or coordinates", placeholder="29.9792, 31.1342")
        width = st.selectbox("Area width (meters)", AREA_WIDTHS_M, format_func=lambda m: f"{m:,} x {m:,} m")
        model = st.selectbox("RGB model", (MODEL_RGB_RESNET, MODEL_RGB_EFFICIENT, BOTH_MODELS), index=2)
        submitted = st.form_submit_button("Analyze location", type="primary")
    if submitted:
        st.session_state.pop("location_result", None)
        try:
            with st.spinner("Finding clear satellite imagery and classifying the area."):
                location = parse_location(text)
                patch = fetch_satellite_patch(location, width)
                results = classify_patch(patch, model)
                st.session_state["location_result"] = (location, width, patch, results)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))

    stored = st.session_state.get("location_result")
    if stored is None:
        return
    location, width, patch, results = stored
    total = (width // TILE_METERS) ** 2
    classified = len(next(iter(results.values())))
    st.caption(f"{location.lat:.6f}, {location.lon:.6f} · {location.source} · {width:,} x {width:,} m")
    left, right = st.columns((3, 2))
    with left:
        preview = Image.fromarray(patch.rgb).resize((512, 512), Image.Resampling.NEAREST)
        st.image(preview, caption="Sentinel-2 RGB", width="stretch")
        st.caption(f"Acquired {patch.captured[:10]} · {classified} of {total} tiles classified")
        st.caption(f"Copernicus Sentinel-2 L2A · {patch.scene_id}")
    with right:
        for label, predictions in results.items():
            st.markdown(f"**{label}**")
            if total == 1:
                display_prediction(predictions[0])
            else:
                display_tile_summary(predictions)
        if total > 1:
            st.caption("Shares count the classified tiles. A tile can contain more than one land-cover type.")
    st.caption("Tiles with more than 5% cloud, shadow, or invalid pixels are skipped by the satellite quality mask.")
