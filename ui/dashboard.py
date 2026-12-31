"""Streamlit UI. Every inspection goes through FastAPI, including demo samples."""

import html
import io
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from core.labels import LABEL_CLASSES
from ui.box_editor import box_editor

API = os.getenv("CHIPINSPECT_API_URL", "http://127.0.0.1:8017").rstrip("/")
PUBLIC_API = os.getenv("CHIPINSPECT_PUBLIC_API_URL", API).rstrip("/")
ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="ChipInspect · Quality Inspection", page_icon="◈", layout="wide")
st.markdown(
    """<style>
.stApp {background:#0b111b} .block-container {padding-top:2rem;max-width:1400px}
h1,h2,h3 {letter-spacing:-.04em} div[data-testid="stMetric"] {background:#141f2e;padding:16px;border:1px solid #28384d;border-radius:12px}
.eyebrow {font:600 12px monospace;letter-spacing:.18em;color:#5de1ca}.sub {color:#9eafc2;max-width:780px}
</style>""",
    unsafe_allow_html=True,
)


def api_get(path, **kwargs):
    response = requests.get(API + path, timeout=30, **kwargs)
    response.raise_for_status()
    return response


def show_result(result):
    c1, c2, c3 = st.columns(3)
    c1.metric("Inspection result", result["outcome"].replace("_", " ").title())
    c2.metric("Detected regions", len(result["detections"]))
    c3.metric("Processing time", f"{result['processing_ms']:.0f} ms")
    try:
        left, right = st.columns(2)
        left.image(io.BytesIO(api_get(result["original_url"]).content), caption="Original", width="stretch")
        right.image(
            io.BytesIO(api_get(result["annotated_url"]).content),
            caption="Inspection overlay",
            width="stretch",
        )
    except requests.RequestException as exc:
        st.error(f"Could not load inspection image: {exc}")
    for warning in result["warnings"]:
        st.warning(warning)
    if result["detections"]:
        st.dataframe(pd.DataFrame(result["detections"]), hide_index=True, width="stretch")
    st.caption(
        f"Model: {result['model_version']} · ID: {result['id']} · Confidence scores are not certified probabilities."
    )
    st.caption("Operating settings: " + json.dumps(result["thresholds"]))
    st.download_button(
        "Download inspection JSON", json.dumps(result, indent=2), f"{result['id']}.json", "application/json"
    )
    with st.expander("Review this inspection"):
        saved = result.get("review") or {}
        initial = saved.get("corrected_detections") if saved.get("labels_complete") else None
        if initial is None:
            initial = [
                {"class_name": p["class_name"], "box": p["box"]}
                for p in result["detections"]
                if p["class_name"] in LABEL_CLASSES
            ]
        st.caption(
            "Draw, move, relabel or remove boxes. Starting predictions are suggestions, not approved labels."
        )
        try:
            edited = box_editor(api_get(result["original_url"]).content, initial, "boxes_" + result["id"])
        except requests.RequestException:
            edited = initial
            st.warning("Canvas image unavailable; JSON editing is still available.")
        with st.form("review_" + result["id"]):
            verdict = st.selectbox(
                "Review verdict", ["confirmed", "false_positive", "missed_defect", "uncertain"]
            )
            notes = st.text_area("Reviewer notes", max_chars=2000)
            reviewer = st.text_input("Reviewer", value=saved.get("reviewer", "local-user"), max_chars=100)
            board_id = st.text_input(
                "Board/layout ID (if known)", value=saved.get("board_id", ""), max_chars=100
            )
            capture_session = st.text_input(
                "Capture session (if known)", value=saved.get("capture_session", ""), max_chars=100
            )
            clean_status = st.selectbox("Visual label status", ["unknown", "verified_clean", "defective"])
            complete = st.checkbox("I checked the entire image and these labels are complete", value=False)
            source = st.radio("Box source", ["Canvas boxes", "JSON fallback"], horizontal=True)
            corrected = st.text_area(
                "Corrected detections (JSON fallback)",
                value=json.dumps(edited),
                help='Example: [{"class_name":"open","box":[10,20,40,50]}]',
            )
            if st.form_submit_button("Save review"):
                try:
                    response = requests.post(
                        API + f"/inspections/{result['id']}/review",
                        json={
                            "verdict": verdict,
                            "notes": notes,
                            "corrected_detections": edited
                            if source == "Canvas boxes"
                            else json.loads(corrected),
                            "reviewer": reviewer,
                            "clean_status": clean_status,
                            "labels_complete": complete,
                            "board_id": board_id,
                            "capture_session": capture_session,
                        },
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.session_state.pop("reviewed_coco", None)
                    st.session_state.pop("reviewed_zip", None)
                    st.success("Review saved. Predictions remain separate from reviewer labels.")
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"Review could not be saved: {exc}")
        try:
            history = api_get(f"/inspections/{result['id']}/reviews").json()["items"]
            if history:
                st.caption("Review revisions (newest first; previous revisions are preserved)")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "event": h["event_id"],
                                "reviewer": h["reviewer"],
                                "time": h["reviewed_at"],
                                "verdict": h["review"].get("verdict"),
                                "complete": h["review"].get("labels_complete", False),
                            }
                            for h in history
                        ]
                    ),
                    hide_index=True,
                )
        except requests.RequestException:
            st.caption("Review history unavailable from this API version.")


st.markdown('<div class="eyebrow">CHIPINSPECT / VISUAL QUALITY LAB</div>', unsafe_allow_html=True)
st.title("Every detail deserves inspection.")
st.markdown(
    '<p class="sub">Locate visible PCB defects, inspect the evidence, and keep a traceable review history. Runs locally using free tools.</p>',
    unsafe_allow_html=True,
)
st.caption(
    "Research prototype · PCB scans, not wafer microscopy · No detected defect does not certify a defect-free product"
)

with st.sidebar:
    st.markdown("### Inspection station")
    page = st.radio("Workspace", ["Inspect", "History", "System"], label_visibility="collapsed")
    st.divider()
    st.caption("LOCAL FIRST / NO PAID API")
    st.caption("API: " + PUBLIC_API)

try:
    models = api_get("/models").json()["models"]
except requests.RequestException:
    st.error("The inspection API is offline. Start it with the command below, then refresh.")
    st.code(".venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8017")
    st.stop()

if page == "Inspect":
    labels = {
        "yolo": "AI defect detector",
        "reference": "Reference comparison",
        "anomaly": "Normal-image anomaly model",
        "aoi": "Real AOI defect detector (research)",
    }
    available = [key for key, value in models.items() if value["ready"]]
    mode = st.selectbox(
        "Inspection method",
        available,
        format_func=lambda key: labels[key],
        index=available.index("yolo") if "yolo" in available else 0,
    )
    if not models["yolo"]["ready"]:
        st.info("PCB AI model is not installed. Reference comparison is available. See System for setup.")
    if mode == "yolo":
        point = models["yolo"].get("validation_metrics", {})
        if all(key in point for key in ["precision", "recall", "normal_false_reject_rate"]):
            st.caption(
                f"Validation operating point · precision {point['precision']:.1%} · defect-box recall {point['recall']:.1%} · clean-template false alarms {point['normal_false_reject_rate']:.1%}. These are validation measurements, not production guarantees."
            )
    if mode == "reference":
        st.info(
            "Requires an aligned clean reference of the same board and dimensions. Finds differences without assigning the six defect classes."
        )
    if mode == "aoi":
        st.info(
            "Trained on real AOI photographs for five shared defect classes. Other defect types are unsupported. All results require review. Annotation-free crop alarm rates do not establish clean-board performance."
        )
        point = models["aoi"].get("validation_metrics", {})
        if all(
            key in point for key in ["precision", "recall", "false_boxes_per_image", "roi_proxy_flag_rate"]
        ):
            st.caption(
                f"Validation · recall {point['recall']:.1%} · precision {point['precision']:.1%} · false boxes/image {point['false_boxes_per_image']:.3f} · crop-proxy flags {point['roi_proxy_flag_rate']:.1%}. Full-board clean-image false alarms are unmeasured."
            )
    if mode == "anomaly":
        st.info(
            "Experimental normal-image feature bank. Its threshold is fitted to a specific imaging domain; see the anomaly benchmark before interpreting results."
        )
    files = st.file_uploader(
        "Upload up to 10 inspection images", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True
    )
    reference = (
        st.file_uploader("Aligned clean reference", type=["png", "jpg", "jpeg", "bmp"])
        if mode == "reference"
        else None
    )
    run = st.button(
        "Run inspection", type="primary", disabled=not files or (mode == "reference" and reference is None)
    )
    portable_demo = ROOT / "artifacts/demo/manifest.json"
    demo_file = portable_demo if portable_demo.exists() else ROOT / "data/pcb/manifest.json"
    if demo_file.exists() and mode in {"yolo", "reference"}:
        with st.expander("Try a local validation example"):
            st.caption(
                "Uses the validation split, not the held-out test set. These images are downloaded locally for research."
            )
            manifest = json.loads(demo_file.read_text())
            if demo_file == portable_demo:
                entries = [
                    {
                        **entry,
                        "image": str(portable_demo.parent / entry["image"]),
                        "template": str(portable_demo.parent / entry["template"]),
                    }
                    for entry in manifest["entries"]
                ]
            else:
                entries = manifest["splits"]["val"][:20]
            selected = st.selectbox(
                "Validation image", list(range(len(entries))), format_func=lambda n: entries[n]["id"]
            )
            if st.button("Inspect validation example"):
                entry = entries[selected]
                try:
                    uploads = {
                        "file": (Path(entry["image"]).name, Path(entry["image"]).read_bytes(), "image/jpeg")
                    }
                    if mode == "reference":
                        uploads["reference"] = (
                            "reference.jpg",
                            Path(entry["template"]).read_bytes(),
                            "image/jpeg",
                        )
                    with st.spinner("Inspecting validation example…"):
                        response = requests.post(
                            API + "/inspect", data={"mode": mode}, files=uploads, timeout=120
                        )
                        response.raise_for_status()
                    st.session_state["results"] = [response.json()]
                except (requests.RequestException, OSError) as exc:
                    st.error(f"Example inspection failed: {exc}")
    if run:
        uploads = [("files", (file.name, file.getvalue(), file.type)) for file in files]
        if reference:
            uploads.append(("reference", (reference.name, reference.getvalue(), reference.type)))
        try:
            with st.spinner("Running inspection…"):
                response = requests.post(
                    API + "/inspect/batch", files=uploads, data={"mode": mode}, timeout=180
                )
                if not response.ok:
                    st.error(response.json().get("detail", response.text))
                else:
                    batch = response.json()
                    st.session_state["results"] = [item["result"] for item in batch["items"] if item["ok"]]
                    for item in batch["items"]:
                        if not item["ok"]:
                            st.error(f"{item['filename']}: {item['error']}")
        except requests.RequestException as exc:
            st.error(f"Inspection request failed: {exc}")
    for result in st.session_state.get("results", []):
        st.divider()
        st.subheader(html.escape(result["filename"]))
        show_result(result)
elif page == "History":
    st.subheader("Inspection history")
    with st.expander("Export complete reviewed labels"):
        st.caption(
            "Only complete clean/defective human reviews are included. Uncertain and incomplete reviews are excluded. No automatic retraining."
        )
        try:
            if st.button("Prepare COCO labels"):
                st.session_state["reviewed_coco"] = api_get("/labels/export").content
            if st.session_state.get("reviewed_coco"):
                st.download_button(
                    "Download reviewed COCO JSON",
                    st.session_state["reviewed_coco"],
                    "reviewed-labels.coco.json",
                    "application/json",
                )
            if st.button("Prepare labels and image package"):
                st.session_state["reviewed_zip"] = api_get(
                    "/labels/export", params={"include_images": True}
                ).content
            if st.session_state.get("reviewed_zip"):
                st.download_button(
                    "Download reviewed image ZIP",
                    st.session_state["reviewed_zip"],
                    "reviewed-labels.zip",
                    "application/zip",
                )
        except requests.RequestException as exc:
            st.error(f"Label export unavailable: {exc}")
    left, middle, right = st.columns(3)
    outcome = left.selectbox("Outcome", ["all", "defect_detected", "no_defect_detected", "review_required"])
    filter_mode = middle.selectbox("Method", ["all", *models.keys()])
    page_number = right.number_input("Page", min_value=1, value=1, step=1)
    params = {"limit": 50, "offset": (page_number - 1) * 50}
    if outcome != "all":
        params["outcome"] = outcome
    if filter_mode != "all":
        params["mode"] = filter_mode
    try:
        history = api_get("/inspections", params=params).json()
        st.caption(f"{history['total']} inspections match your filters")
        if history["items"]:
            rows = [
                {
                    "id": x["id"],
                    "created_at": x["created_at"],
                    "filename": x["filename"],
                    "mode": x["mode"],
                    "outcome": x["outcome"],
                    "regions": len(x["detections"]),
                    "review": (x.get("review") or {}).get("verdict", "pending"),
                }
                for x in history["items"]
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            record_id = st.selectbox("Open inspection", [x["id"] for x in history["items"]])
            show_result(next(x for x in history["items"] if x["id"] == record_id))
        else:
            st.info("No inspections yet. Run an inspection to start your history.")
        for format in ["csv", "json"]:
            export = api_get(
                "/exports/" + format, params={k: v for k, v in params.items() if k in {"mode", "outcome"}}
            )
            st.download_button(
                f"Export {format.upper()}",
                export.content,
                "inspections." + format,
                "text/csv" if format == "csv" else "application/json",
            )
    except requests.RequestException as exc:
        st.error(f"History could not be loaded: {exc}")
else:
    st.subheader("System status")
    for key, value in models.items():
        st.write(
            f"**{labels[key] if 'labels' in globals() else key.title()}** · {'Ready' if value['ready'] else 'Unavailable'}"
        )
        if value.get("reason"):
            st.caption(value["reason"])
        if value.get("version"):
            st.code(value["version"])
    st.link_button("API documentation", PUBLIC_API + "/docs")
    st.link_button("Prometheus metrics", PUBLIC_API + "/metrics")
    st.markdown(
        "Run the optional monitoring Compose profile for Grafana dashboards. Monitoring counts predictions; it does not establish model accuracy."
    )
    st.code("docker compose --profile monitoring up --build -d")
