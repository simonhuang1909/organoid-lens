"""Organoid-Lens: Hybrid brightfield organoid segmentation, morphometrics, and QC triage."""

from __future__ import annotations

import hashlib
import html
import io
from pathlib import Path
import copy

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.embeddings import DINOv2Extractor
from src.morphometrics import extract_morphometrics, morphometrics_to_vector
from src.segmentation import OrganoidSegmenter
from src.triage import OrganoidTriageClassifier, fuse_features

HF_REPO_ID = "simonhuang1909/organoid-lens-weights"
EXAMPLES_DIR = Path("assets/examples")
FIGURES_DIR = Path("assets/figures")

STATE_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "Healthy": (16, 185, 129),    # Emerald green
    "At-Risk": (239, 68, 68),     # Red
    "Uncertain": (245, 158, 11),  # Amber
}

STATE_COLORS_HEX: dict[str, str] = {
    "Healthy": "#10b981",
    "At-Risk": "#ef4444",
    "Uncertain": "#f59e0b",
}


@st.cache_resource(show_spinner="Loading YOLOv8n-seg from Hugging Face...")
def load_segmenter() -> OrganoidSegmenter:
    """Load the fine-tuned YOLOv8n-seg organoid segmenter once per session."""
    return OrganoidSegmenter(repo_id=HF_REPO_ID, conf_threshold=0.10)


@st.cache_resource(show_spinner="Loading frozen DINOv2-small backbone...")
def load_extractor() -> DINOv2Extractor:
    """Load frozen DINOv2-small feature extractor on CPU."""
    return DINOv2Extractor(device="cpu")


@st.cache_resource(show_spinner="Loading default QC triage head...")
def load_default_classifier() -> OrganoidTriageClassifier:
    """Load the pre-trained Brain Organoid Cross-Lab triage head from HF."""
    return OrganoidTriageClassifier.load(
        repo_id=HF_REPO_ID,
        filename="qc_head_brain_crosslab.joblib",
    )

def serialize_classifier(clf: OrganoidTriageClassifier) -> bytes:
    """Serialize a custom OrganoidTriageClassifier to in-memory .joblib bytes."""
    buf = io.BytesIO()
    joblib.dump(
        {
            "pipeline": clf.pipeline,
            "feature_mode": clf.feature_mode,
            "confidence_threshold": clf.confidence_threshold,
            "class_names": clf.class_names,
            "metadata": clf.metadata,
        },
        buf,
    )
    return buf.getvalue()


def load_classifier_from_bytes(raw_bytes: bytes) -> OrganoidTriageClassifier:
    """Restore an OrganoidTriageClassifier from uploaded .joblib bytes."""
    payload = joblib.load(io.BytesIO(raw_bytes))
    if not isinstance(payload, dict) or "pipeline" not in payload or "feature_mode" not in payload:
        raise ValueError("Invalid Organoid-Lens .joblib file.")
    clf = OrganoidTriageClassifier(
        feature_mode=payload["feature_mode"],
        confidence_threshold=float(payload.get("confidence_threshold", 0.70)),
        class_names=payload.get("class_names", {0: "At-Risk", 1: "Healthy"}),
    )
    clf.pipeline = payload["pipeline"]
    clf.metadata = payload.get("metadata", {})
    return clf

def load_image_and_hash(file_or_path: Path | io.BytesIO) -> tuple[np.ndarray, str]:
    """Read image bytes once, compute a fast MD5 cache key, and decode to RGB uint8."""
    if isinstance(file_or_path, Path):
        raw_bytes = file_or_path.read_bytes()
    else:
        raw_bytes = file_or_path.getvalue()
    img_hash = hashlib.md5(raw_bytes).hexdigest()
    image_rgb = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
    return image_rgb, img_hash


def extract_organoid_features(
    image_rgb: np.ndarray,
    segmenter: OrganoidSegmenter,
    extractor: DINOv2Extractor,
    yolo_conf: float,
) -> list[dict]:
    """Run the heavy frozen pipeline (YOLO + OpenCV + DINOv2) once per image/threshold."""
    raw_instances = segmenter.segment(image_rgb)
    instances = [inst for inst in raw_instances if inst.confidence >= yolo_conf]

    extracted: list[dict] = []
    for idx, inst in enumerate(instances, start=1):
        morph_dict = extract_morphometrics(image_rgb, inst.mask)
        morph_vec = morphometrics_to_vector(morph_dict)
        embedding, heatmap = extractor.extract(inst.crop, return_heatmap=True)
        extracted.append(
            {
                "id": idx,
                "yolo_conf": inst.confidence,
                "mask": inst.mask,
                "crop": inst.crop,
                "heatmap": heatmap,
                "morph": morph_dict,
                "morph_vec": morph_vec,
                "embedding": embedding,
            }
        )
    return extracted


def apply_triage_head(
    extracted: list[dict],
    classifier: OrganoidTriageClassifier,
    triage_conf: float,
) -> list[dict]:
    """Apply the lightweight linear triage head (< 2 ms) to cached extracted features."""
    clf = copy.copy(classifier)
    clf.confidence_threshold = triage_conf
    class_1_name = clf.class_names.get(1, "Healthy")
    results: list[dict] = []

    for item in extracted:
        feat_vec = fuse_features(
            embedding=item["embedding"],
            morph_vector=item["morph_vec"],
            mode=clf.feature_mode,
        )
        triage = clf.predict_one(feat_vec)

        if triage.is_uncertain:
            color = STATE_COLORS_RGB["Uncertain"]
        elif triage.label == class_1_name:
            color = STATE_COLORS_RGB["Healthy"]
        else:
            color = STATE_COLORS_RGB["At-Risk"]

        results.append({**item, "triage": triage, "color": color})
    return results


def _draw_pill_label(
    canvas: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: tuple[int, int, int],
    font_scale: float,
    thickness: int,
    border_white: bool = False,
) -> None:
    """Draw a compact, high-contrast pill tag that stays inside image bounds."""
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x, pad_y = 4, 3

    x1 = max(2, min(anchor_x - tw // 2 - pad_x, w - tw - 2 * pad_x - 2))
    y1 = max(2, min(anchor_y - th - pad_y, h - th - baseline - 2 * pad_y - 2))
    x2 = x1 + tw + 2 * pad_x
    y2 = y1 + th + baseline + 2 * pad_y

    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    if border_white:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)

    cv2.putText(
        canvas,
        text,
        (x1 + pad_x, y1 + th + pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def render_overlay(
    image_rgb: np.ndarray,
    results: list[dict],
    label_mode: str = "Compact (#ID)",
    selected_id: int | None = None,
) -> np.ndarray:
    """Draw color-coded instance contours, subtle fills, and clean non-cluttered tags."""
    canvas = image_rgb.copy()
    fill_layer = image_rgb.copy()

    h, w = image_rgb.shape[:2]
    n_items = len(results)
    base_thick = max(2, int(round(min(h, w) / (420 if n_items > 15 else 300))))
    font_scale = max(0.38, min(h, w) / (1900.0 if n_items > 15 else 1200.0))
    text_thick = 1 if font_scale < 0.55 else 2

    # Pass 1: fills and contours
    contours_by_id: dict[int, list] = {}
    for item in results:
        mask = (item["mask"] > 0).astype(np.uint8)
        color = item["color"]
        fill_layer[mask > 0] = color

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_by_id[item["id"]] = contours
        cv2.drawContours(canvas, contours, -1, color, base_thick)

    blended = cv2.addWeighted(fill_layer, 0.18, canvas, 0.82, 0)

    # Pass 2: highlight currently inspected organoid with a crisp white halo
    if selected_id is not None and selected_id in contours_by_id:
        sel_contours = contours_by_id[selected_id]
        cv2.drawContours(blended, sel_contours, -1, (255, 255, 255), base_thick + 3)
        sel_item = next((r for r in results if r["id"] == selected_id), None)
        if sel_item is not None:
            cv2.drawContours(blended, sel_contours, -1, sel_item["color"], base_thick + 1)

    # Pass 3: pill labels (drawn last so selected tag stays on top)
    ordered = sorted(results, key=lambda r: r["id"] == selected_id)
    for item in ordered:
        is_sel = item["id"] == selected_id
        if label_mode == "Contours only" and not is_sel:
            continue

        contours = contours_by_id.get(item["id"], [])
        if not contours:
            continue

        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        cx = x + bw // 2
        cy = max(y - 2, 14)

        if label_mode == "Full (#ID + label)" or (label_mode == "Contours only" and is_sel):
            tag = f"#{item['id']} {item['triage'].label} ({item['triage'].confidence:.0%})"
        else:
            tag = f"#{item['id']}"

        _draw_pill_label(
            blended,
            tag,
            anchor_x=cx,
            anchor_y=cy,
            bg_color=item["color"],
            font_scale=font_scale * (1.15 if is_sel else 1.0),
            thickness=text_thick,
            border_white=is_sel,
        )

    return blended


def render_heatmap_overlay(crop_rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Blend a [0, 1] DINOv2 spatial relevance map onto an organoid crop."""
    hm_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_INFERNO)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(crop_rgb, 0.55, hm_rgb, 0.45, 0)


def render_triage_card(
    triage,
    class_1_name: str,
    triage_conf: float,
) -> None:
    """Render a clean status badge and horizontal class-probability bars."""
    if triage.is_uncertain:
        badge_hex = STATE_COLORS_HEX["Uncertain"]
    elif triage.label == class_1_name:
        badge_hex = STATE_COLORS_HEX["Healthy"]
    else:
        badge_hex = STATE_COLORS_HEX["At-Risk"]

    safe_label = html.escape(triage.label)
    sub_note = ""
    if triage.is_uncertain:
        safe_raw = html.escape(triage.raw_prediction)
        sub_note = (
            f"<div style='font-size:0.80rem; opacity:0.78; margin-top:4px;'>"
            f"Raw argmax: <b>{safe_raw}</b> (below {triage_conf:.0%} review threshold)</div>"
        )

    rows_html = []
    # Display highest probability class first
    sorted_probs = sorted(triage.probabilities.items(), key=lambda kv: kv[1], reverse=True)
    for cls_name, prob in sorted_probs:
        bar_hex = STATE_COLORS_HEX["Healthy"] if cls_name == class_1_name else STATE_COLORS_HEX["At-Risk"]
        pct = max(0.0, min(100.0, float(prob) * 100.0))
        safe_cls = html.escape(cls_name)
        rows_html.append(
            f"<div style='margin-top:10px;'>"
            f"  <div style='display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:4px;'>"
            f"    <span style='font-weight:600;'>{safe_cls}</span>"
            f"    <span style='font-variant-numeric:tabular-nums; font-weight:600;'>{pct:.1f}%</span>"
            f"  </div>"
            f"  <div style='width:100%; height:10px; background:rgba(128,128,128,0.22); border-radius:999px; overflow:hidden;'>"
            f"    <div style='width:{pct:.2f}%; height:100%; background:{bar_hex}; border-radius:999px;'></div>"
            f"  </div>"
            f"</div>"
        )

    card_html = (
        f"<div style='border:1px solid rgba(128,128,128,0.25); border-radius:10px; "
        f"padding:14px 16px; background:rgba(128,128,128,0.06); margin-bottom:14px;'>"
        f"  <div style='display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;'>"
        f"    <span style='font-size:0.85rem; opacity:0.8; font-weight:600; text-transform:uppercase; letter-spacing:0.04em;'>"
        f"      Triage Decision"
        f"    </span>"
        f"    <span style='background:{badge_hex}; color:#ffffff; font-weight:700; font-size:0.88rem; "
        f"      padding:3px 10px; border-radius:999px;'>"
        f"      {safe_label} · {triage.confidence:.1%}"
        f"    </span>"
        f"  </div>"
        f"  {sub_note}"
        f"  {''.join(rows_html)}"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Organoid-Lens | Brightfield QC & Morphometrics",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 Organoid-Lens")
    st.caption(
        "Hybrid brightfield organoid segmentation (YOLOv8n-seg), interpretable morphometrics (OpenCV), "
        "and cross-lab quality triage (frozen DINOv2-small + few-shot linear head)."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Pipeline Settings")
        yolo_conf = st.slider(
            "YOLO detection confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.25,
            step=0.05,
        )
        triage_conf = st.slider(
            "Uncertainty triage threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.70,
            step=0.05,
            help="Predictions below this confidence are flagged as 'Uncertain' for human review.",
        )

        st.divider()
        st.subheader("Active QC Classifier")
        if "custom_clf" in st.session_state:
            custom_clf: OrganoidTriageClassifier = st.session_state["custom_clf"]
            st.success(
                f"**Custom Few-Shot Head** (`{custom_clf.feature_mode}`)\n\n"
                f"Classes: `{custom_clf.class_names[1]}` vs `{custom_clf.class_names[0]}`"
            )
            st.caption("Download your head below so you can reload it instantly if the page refreshes.")
            if "custom_clf_bytes" in st.session_state:
                st.download_button(
                    label="⬇️ Download Active Head (.joblib)",
                    data=st.session_state["custom_clf_bytes"],
                    file_name="custom_organoid_qc_head.joblib",
                    mime="application/octet-stream",
                    use_container_width=True,
                    key="sidebar_download_head",
                )
            if st.button("Reset to Default Brain Head", use_container_width=True):
                for k in ("custom_clf", "custom_clf_bytes", "custom_clf_summary"):
                    st.session_state.pop(k, None)
                st.rerun()
        else:
            st.info(
                "**Default Demo Head:** Brain Organoid Cross-Lab\n\n"
                "Trained to separate *Control (`wt2D`)* vs *Altered (`A1A-1`, `B2A-2`, `TH2-7`)*."
            )
            st.warning(
                "**Scope note:** The default head is specific to cerebral organoids. "
                "For other organs or microscopes, train a custom head in the **Few-Shot Adaptation** tab."
            )

        with st.expander("📂 Load a saved head (.joblib)"):
            uploaded_head = st.file_uploader(
                "Restore a previously exported .joblib head",
                type=["joblib"],
                key="upload_saved_head",
            )
            if uploaded_head is not None and st.button("Apply Loaded Head", use_container_width=True):
                try:
                    raw_head = uploaded_head.getvalue()
                    loaded_clf = load_classifier_from_bytes(raw_head)
                    st.session_state["custom_clf"] = loaded_clf
                    st.session_state["custom_clf_bytes"] = raw_head
                    st.session_state["custom_clf_summary"] = (
                        f"**Loaded from `{uploaded_head.name}`** (`{loaded_clf.feature_mode}` — "
                        f"`{loaded_clf.class_names[1]}` vs `{loaded_clf.class_names[0]}`)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load head: {exc}")

    segmenter = load_segmenter()
    extractor = load_extractor()
    default_clf = load_default_classifier()
    active_clf = st.session_state.get("custom_clf") or default_clf

    tab_analyze, tab_adapt, tab_bench = st.tabs(
        ["🔍 Analyze & Explain", "🧪 Few-Shot Adaptation", "📊 Benchmark & Scope"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: ANALYZE & EXPLAIN
    # -------------------------------------------------------------------------
    with tab_analyze:
        example_files = (
            sorted(
                [p for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}]
            )
            if EXAMPLES_DIR.exists()
            else []
        )

        input_col1, input_col2 = st.columns([1, 1])
        with input_col1:
            uploaded_file = st.file_uploader(
                "Upload a brightfield microscopy image",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
            )
        with input_col2:
            example_names = ["-- Select a demo image --"] + [p.name for p in example_files]
            selected_example = st.selectbox(
                "Or try a bundled cross-lab demo image (LabA vs LabB)",
                options=example_names,
                index=1 if example_files and uploaded_file is None else 0,
            )

        image_rgb: np.ndarray | None = None
        image_name = ""
        image_hash = ""

        if uploaded_file is not None:
            image_rgb, image_hash = load_image_and_hash(uploaded_file)
            image_name = uploaded_file.name
        elif selected_example != "-- Select a demo image --":
            chosen_path = EXAMPLES_DIR / selected_example
            image_rgb, image_hash = load_image_and_hash(chosen_path)
            image_name = chosen_path.name

        if image_rgb is None:
            st.info("Upload an image or select a demo image above to run the pipeline.")
        else:
            # Cache heavy YOLO + OpenCV + DINOv2 extraction by (image_hash, yolo_conf)
            cache_key = (image_hash, round(yolo_conf, 3))
            if st.session_state.get("extract_cache_key") != cache_key:
                with st.spinner("Segmenting organoids and extracting DINOv2 + OpenCV features..."):
                    st.session_state["extract_cache_data"] = extract_organoid_features(
                        image_rgb=image_rgb,
                        segmenter=segmenter,
                        extractor=extractor,
                        yolo_conf=yolo_conf,
                    )
                    st.session_state["extract_cache_key"] = cache_key
                    st.session_state["selected_organoid_idx"] = 0

            extracted = st.session_state["extract_cache_data"]

            if not extracted:
                st.warning(
                    "No organoids detected at the current YOLO confidence threshold. "
                    "Try lowering it in the sidebar."
                )
            else:
                # Lightweight triage head runs in < 2 ms (reacts instantly to threshold or custom head)
                results = apply_triage_head(extracted, active_clf, triage_conf)

                class_1_name = active_clf.class_names.get(1, "Healthy")
                class_0_name = active_clf.class_names.get(0, "At-Risk")

                n_total = len(results)
                n_pos = sum(1 for r in results if r["triage"].label == class_1_name)
                n_neg = sum(1 for r in results if r["triage"].label == class_0_name)
                n_unc = sum(1 for r in results if r["triage"].is_uncertain)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Detected Organoids", n_total)
                m2.metric(class_1_name, n_pos)
                m3.metric(class_0_name, n_neg)
                m4.metric("Uncertain (Review)", n_unc)

                # Overlay display mode (auto-defaults to compact pills when many organoids)
                default_mode_idx = 0 if n_total > 8 else 1
                mode_col, legend_col = st.columns([1.2, 1.8])
                with mode_col:
                    label_mode = st.radio(
                        "Overlay labels",
                        options=["Compact (#ID)", "Full (#ID + label)", "Contours only"],
                        index=default_mode_idx,
                        horizontal=True,
                        key=f"label_mode_{image_hash}",
                    )
                with legend_col:
                    st.markdown(
                        f"<div style='padding-top:30px; font-size:0.88rem;'>"
                        f"<span style='color:{STATE_COLORS_HEX['Healthy']}; font-weight:700;'>●</span> {html.escape(class_1_name)} &nbsp;&nbsp;"
                        f"<span style='color:{STATE_COLORS_HEX['At-Risk']}; font-weight:700;'>●</span> {html.escape(class_0_name)} &nbsp;&nbsp;"
                        f"<span style='color:{STATE_COLORS_HEX['Uncertain']}; font-weight:700;'>●</span> Uncertain &nbsp;&nbsp;"
                        f"<span style='opacity:0.75;'>(white halo = inspected organoid)</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                # Read currently selected organoid index safely before drawing overlay
                raw_idx = st.session_state.get("selected_organoid_idx", 0)
                if not isinstance(raw_idx, int) or not (0 <= raw_idx < len(results)):
                    raw_idx = 0
                    st.session_state["selected_organoid_idx"] = 0
                current_idx = raw_idx
                selected_id = results[current_idx]["id"]

                # Side-by-side original vs overlay
                vis_col1, vis_col2 = st.columns(2)
                with vis_col1:
                    st.image(image_rgb, caption=f"Original: {image_name}", use_container_width=True)
                with vis_col2:
                    overlay = render_overlay(
                        image_rgb,
                        results,
                        label_mode=label_mode,
                        selected_id=selected_id,
                    )
                    st.image(overlay, caption="YOLOv8n-seg Contours & 3-State QC Triage", use_container_width=True)

                st.divider()
                st.subheader("Organoid Inspector & Explainability")

                options = [
                    f"Organoid #{r['id']} — {r['triage'].label} ({r['triage'].confidence:.1%})"
                    for r in results
                ]
                selected_idx = st.selectbox(
                    "Inspect individual organoid",
                    options=list(range(len(results))),
                    format_func=lambda i: options[i],
                    key="selected_organoid_idx",
                )
                chosen = results[selected_idx]

                insp_c1, insp_c2, insp_c3 = st.columns([1, 1, 1.35])
                with insp_c1:
                    st.image(chosen["crop"], caption=f"Cropped Organoid #{chosen['id']}", use_container_width=True)
                with insp_c2:
                    hm_vis = render_heatmap_overlay(chosen["crop"], chosen["heatmap"])
                    st.image(hm_vis, caption="DINOv2 Spatial Relevance Map", use_container_width=True)
                with insp_c3:
                    render_triage_card(
                        triage=chosen["triage"],
                        class_1_name=class_1_name,
                        triage_conf=triage_conf,
                    )

                    morph = chosen["morph"]
                    st.markdown("**Key Physical Biomarkers (OpenCV):**")
                    b1, b2 = st.columns(2)
                    b1.metric("Area (px²)", f"{morph['area_px']:.0f}")
                    b2.metric("Circularity", f"{morph['circularity']:.3f}")
                    b1.metric("Solidity", f"{morph['solidity']:.3f}")
                    b2.metric("Core/Border Ratio", f"{morph['core_border_ratio']:.3f}")

                # Full exportable table
                st.divider()
                st.subheader("Quantitative Morphometrics & Triage Table")
                table_rows = []
                for r in results:
                    row = {
                        "organoid_id": r["id"],
                        "triage_label": r["triage"].label,
                        "raw_prediction": r["triage"].raw_prediction,
                        "confidence": round(r["triage"].confidence, 4),
                        "yolo_conf": round(r["yolo_conf"], 4),
                    }
                    row.update({k: round(v, 4) for k, v in r["morph"].items()})
                    table_rows.append(row)

                res_df = pd.DataFrame(table_rows)
                st.dataframe(res_df, use_container_width=True, hide_index=True)

                csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Results as CSV",
                    data=csv_bytes,
                    file_name=f"{Path(image_name).stem}_organoid_lens.csv",
                    mime="text/csv",
                )

    # -------------------------------------------------------------------------
    # TAB 2: FEW-SHOT ADAPTATION
    # -------------------------------------------------------------------------
    with tab_adapt:
        st.subheader("Adapt to Your Own Microscope or Organ Type (CPU Few-Shot)")
        st.write(
            "Because `YOLOv8n-seg` and `DINOv2-small` remain frozen, you can either **adapt the pre-trained "
            "Brain QC head** to a new microscope with just a handful of images, or **train a fresh head from scratch** "
            "for a different organ type or classification task."
        )

        strategy = st.radio(
            "Adaptation strategy",
            options=[
                "Adapt from Default Brain Head (weight transfer — best for few images on a new microscope)",
                "Train from Scratch (best for new organ types or custom tasks)",
            ],
            index=0,
            horizontal=False,
        )
        is_transfer = strategy.startswith("Adapt from Default")

        cfg_c1, cfg_c2, cfg_c3 = st.columns(3)
        with cfg_c1:
            pos_label = st.text_input("Positive class name (Class 1)", value="Healthy")
            neg_label = st.text_input("Negative class name (Class 0)", value="At-Risk")
        with cfg_c2:
            if is_transfer:
                adapt_mode = default_clf.feature_mode
                st.selectbox(
                    "Feature representation",
                    options=[adapt_mode],
                    index=0,
                    disabled=True,
                    help="Locked to match the pre-trained Brain head's feature space.",
                )
            else:
                adapt_mode = st.selectbox(
                    "Feature representation",
                    options=["dinov2", "fused", "morphometrics"],
                    index=0,
                    help="Use 'dinov2' for robustness across magnification/lighting; 'fused' for single-microscope setups.",
                )
        with cfg_c3:
            c_reg = st.select_slider(
                "Adaptation strength (C)" if is_transfer else "Regularization strength (C)",
                options=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                value=0.5 if is_transfer else 1.0,
                help=(
                    "Higher C adapts more strongly to your uploaded images; lower C stays closer to the pre-trained Brain head."
                    if is_transfer
                    else "Use 0.5–1.0 for 5–20 images; lower if probabilities feel overconfident."
                ),
            )

        up_c1, up_c2 = st.columns(2)
        with up_c1:
            pos_files = st.file_uploader(
                f"Upload '{pos_label}' images (min. 2)",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                accept_multiple_files=True,
                key="fewshot_pos",
            )
        with up_c2:
            neg_files = st.file_uploader(
                f"Upload '{neg_label}' images (min. 2)",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                accept_multiple_files=True,
                key="fewshot_neg",
            )

        btn_label = "Adapt Brain Head (CPU)" if is_transfer else "Train Custom Classifier (CPU)"
        if st.button(btn_label, type="primary"):
            if len(pos_files) < 2 or len(neg_files) < 2:
                st.error("Please upload at least 2 images for each class.")
            else:
                features_list: list[np.ndarray] = []
                labels_list: list[int] = []
                skipped = 0

                all_uploads = [(f, 1) for f in pos_files] + [(f, 0) for f in neg_files]
                progress = st.progress(0.0, text="Extracting frozen features...")

                for i, (f_obj, lbl) in enumerate(all_uploads):
                    img_rgb, _ = load_image_and_hash(f_obj)
                    insts = [inst for inst in segmenter.segment(img_rgb) if inst.confidence >= yolo_conf]
                    if not insts:
                        skipped += 1
                    else:
                        main_inst = insts[0]
                        m_vec = morphometrics_to_vector(extract_morphometrics(img_rgb, main_inst.mask))
                        emb = extractor.extract(main_inst.crop, return_heatmap=False)
                        feat = fuse_features(embedding=emb, morph_vector=m_vec, mode=adapt_mode)
                        features_list.append(feat)
                        labels_list.append(lbl)
                    progress.progress((i + 1) / len(all_uploads))

                n_pos_ok = sum(1 for y in labels_list if y == 1)
                n_neg_ok = sum(1 for y in labels_list if y == 0)

                if n_pos_ok < 2 or n_neg_ok < 2:
                    st.error(
                        f"Not enough organoids detected ({n_pos_ok} {pos_label}, {n_neg_ok} {neg_label}). "
                        "Try lowering the YOLO confidence threshold in the sidebar."
                    )
                else:
                    X_user = np.vstack(features_list)
                    y_user = np.array(labels_list)

                    if is_transfer:
                        custom_clf = default_clf.adapt(
                            X_user,
                            y_user,
                            c_reg=c_reg,
                            confidence_threshold=triage_conf,
                            class_names={0: neg_label, 1: pos_label},
                            metadata={
                                "source": "streamlit_few_shot_transfer",
                                "n_adapted_samples": len(labels_list),
                            },
                        )
                        mode_msg = "Adapted from Default Brain Head"
                    else:
                        custom_clf = OrganoidTriageClassifier(
                            feature_mode=adapt_mode,
                            confidence_threshold=triage_conf,
                            class_names={0: neg_label, 1: pos_label},
                            c_reg=c_reg,
                        )
                        custom_clf.fit(
                            X_user,
                            y_user,
                            metadata={
                                "source": "streamlit_few_shot_scratch",
                                "n_samples": len(labels_list),
                            },
                        )
                        mode_msg = "Trained from scratch"

                    st.session_state["custom_clf"] = custom_clf
                    st.session_state["custom_clf_bytes"] = serialize_classifier(custom_clf)
                    st.session_state["custom_clf_summary"] = (
                        f"**{mode_msg}** (`{adapt_mode}`) on **{len(labels_list)} organoids** "
                        f"({n_pos_ok} {pos_label}, {n_neg_ok} {neg_label}; {skipped} skipped). "
                        "It is now active in the **Analyze & Explain** tab!"
                    )
                    st.rerun()

        # Persistent banner + download button (stays visible across tab switches and downloads)
        if "custom_clf_bytes" in st.session_state:
            st.divider()
            st.success(st.session_state.get("custom_clf_summary", "Custom QC head is active."))
            st.download_button(
                label="⬇️ Download Custom Head (.joblib)",
                data=st.session_state["custom_clf_bytes"],
                file_name="custom_organoid_qc_head.joblib",
                mime="application/octet-stream",
                key="tab_adapt_download_head",
            )

    # -------------------------------------------------------------------------
    # TAB 3: BENCHMARK & SCOPE
    # -------------------------------------------------------------------------
    with tab_bench:
        st.subheader("Cross-Lab Generalization Benchmark (LabA → LabB)")
        st.markdown(
            "Evaluated on **Brain Organoid Cross-Lab** (Schröter et al., *Scientific Data* 2024; 1,407 images, "
            "64 physical organoids) using a strict **5-fold `org_id` split** so no physical organoid ever overlaps "
            "between training (`LabA`) and testing (`LabB`)."
        )

        bench_table = pd.DataFrame(
            [
                {
                    "Feature Mode": "OpenCV Morphometrics (12-d)",
                    "Zero-Shot Bal. Acc": "0.497 ± 0.058",
                    "Zero-Shot ROC-AUC": "0.527 ± 0.087",
                    "Confident Bal. Acc (>=0.70)": "0.486 (7.4% cov.)",
                },
                {
                    "Feature Mode": "DINOv2-small (384-d) — Default",
                    "Zero-Shot Bal. Acc": "0.645 ± 0.042",
                    "Zero-Shot ROC-AUC": "0.740 ± 0.023",
                    "Confident Bal. Acc (>=0.70)": "0.708 (60.2% cov.)",
                },
                {
                    "Feature Mode": "Fused (DINOv2 + OpenCV, 396-d)",
                    "Zero-Shot Bal. Acc": "0.629 ± 0.027",
                    "Zero-Shot ROC-AUC": "0.734 ± 0.021",
                    "Confident Bal. Acc (>=0.70)": "0.671 (67.0% cov.)",
                },
            ]
        )
        st.dataframe(bench_table, use_container_width=True, hide_index=True)

        fig_c1, fig_c2 = st.columns(2)
        crosslab_fig = FIGURES_DIR / "crosslab_benchmark.png"
        yolo_fig = FIGURES_DIR / "yolo_training_curves.png"
        if crosslab_fig.exists():
            fig_c1.image(str(crosslab_fig), caption="Strict Cross-Lab Few-Shot Adaptation (LabA → LabB)", use_container_width=True)
        if yolo_fig.exists():
            fig_c2.image(str(yolo_fig), caption="YOLOv8n-seg Training on OrgLine Subset (4 Organs)", use_container_width=True)

        st.subheader("Limitations & Intended Scope")
        st.markdown(
            "- **Research & QC triage prototype only** — not intended for clinical or diagnostic use.\n"
            "- **Organ specificity of the default head:** The bundled classifier reflects cerebral organoid phenotypes "
            "(`wt2D` control vs neurodevelopmental disease clones) and should not be used zero-shot as a universal "
            "viability score on other organ types (e.g., intestinal or pancreatic organoids).\n"
            "- **Microscopy modality:** Trained on brightfield / phase-contrast images; fluorescence microscopy is out of domain."
        )

        st.divider()
        st.subheader("Datasets & Model Credits")
        st.markdown(
            "The multi-organ `YOLOv8n-seg` model was trained on the [**OrgLine**](https://zenodo.org/records/16355179) segmentation subset "
            "(Brain, Colon, Intestine, PDAC), and the cross-lab QC benchmark uses **Brain Organoid Cross-Lab**. "
            "Pre-trained backbones: **Ultralytics YOLOv8** and **Meta AI DINOv2-small** (via `timm`)."
        )

        with st.expander("View original dataset references (OrgLine & sources)"):
            st.markdown(
                "| Organoid Type | Original Dataset | Reference | Link / DOI |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| **Brain** | Brain Organoid Cross-Lab | Schröter et al. (2024) | [doi:10.5281/zenodo.10301912](https://doi.org/10.5281/zenodo.10301912) |\n"
                "| **Intestine** | OrgaQuant | Kassis et al. (2019) | [osf.io/etz8r](https://osf.io/etz8r) |\n"
                "| **Intestine** | OrgaSegment | Lefferts et al. (2024) | [doi:10.5281/zenodo.10278229](https://doi.org/10.5281/zenodo.10278229) |\n"
                "| **Intestine** | Tellu | Domènech-Moreno et al. (2023) | [doi:10.5281/zenodo.6768583](https://doi.org/10.5281/zenodo.6768583) |\n"
                "| **Lung** | DeepLUMEN | Abdul et al. (2021) | [osf.io/g2a7r](https://osf.io/g2a7r/) |\n"
                "| **Colon** | OrgaExtractor | Park et al. (2023) | [github.com/tpark16/orgaextractor](https://github.com/tpark16/orgaextractor) |\n"
                "| **PDAC** | OrganoID | Matthews et al. (2022) | [osf.io/xmes4](https://osf.io/xmes4/) |\n"
                "| **PDAC** | OrganoidNet | Ferreira et al. (2025) | [zenodo.org/records/10643410](https://zenodo.org/records/10643410) |"
            )


if __name__ == "__main__":
    main()