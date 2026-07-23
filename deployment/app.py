import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")

from model_def import EfficientNetB0Classifier


# ── Config ────────────────────────────────────────────────────────────────────
APP_DIR       = Path(__file__).resolve().parent
MODEL_PATH    = APP_DIR / "model" / "efficientnet_best.pt"
CLASSES_PATH  = APP_DIR / "model" / "classes.json"
CSS_PATH      = APP_DIR / "style.css"
IMAGE_SIZE    = 224
DEFAULT_THRESHOLD = 0.80
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

CLASS_DESCRIPTIONS = {
    "oil_gas_field": "Large extraction sites with processing infrastructure and pipeline networks.",
    "oil_well":      "Drilling sites characterised by wellhead equipment and access roads.",
    "solar_panel":   "Photovoltaic arrays arranged in repeating grids.",
    "storage_tank":  "Cylindrical tanks for storing fuel or industrial liquids.",
}

st.set_page_config(
    page_title="Aerial Scene Classifier — Group 27",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ──────────────────────────────────────────────────────────────────
with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def fmt(name: str) -> str:
    return name.replace("_", " ").title()


@st.cache_resource(show_spinner=False)
def load_model():
    if not CLASSES_PATH.exists():
        raise FileNotFoundError(f"classes.json not found: {CLASSES_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")
    with CLASSES_PATH.open("r", encoding="utf-8") as f:
        classes = json.load(f)
    model = EfficientNetB0Classifier(num_classes=len(classes))
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, classes


def preprocess(image: Image.Image) -> torch.Tensor:
    t = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return t(image.convert("RGB")).unsqueeze(0)


def run_inference(model, tensor):
    with torch.inference_mode():
        start = time.perf_counter()
        logits = model(tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000
    probs = torch.softmax(logits, dim=1)[0]
    return int(probs.argmax()), probs.cpu().tolist(), elapsed_ms


def generate_gradcam(model, image: Image.Image, target_idx: int):
    """GradCAM on EfficientNet-B0's last conv block."""
    tensor = preprocess(image)
    tensor.requires_grad_(True)

    acts, grads = {}, {}
    layer = model.model.features[-1]

    fh = layer.register_forward_hook(lambda m, i, o: acts.update({"v": o}))
    bh = layer.register_full_backward_hook(lambda m, gi, go: grads.update({"v": go[0]}))

    logits = model.model(tensor)
    model.zero_grad()
    logits[0, target_idx].backward()

    fh.remove(); bh.remove()

    pooled = grads["v"].detach().mean(dim=[0, 2, 3])
    act    = acts["v"].detach()[0].clone()
    for i, w in enumerate(pooled):
        act[i] *= w

    heatmap = act.mean(0).cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    hm = np.array(
        Image.fromarray((heatmap * 255).astype(np.uint8))
              .resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    ) / 255.0

    cmap    = matplotlib.colormaps["jet"]
    colored = (cmap(hm)[:, :, :3] * 255).astype(np.uint8)

    orig = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    orig = np.clip(orig * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN), 0, 1)
    orig = (orig * 255).astype(np.uint8)

    overlay = (0.55 * orig + 0.45 * colored).astype(np.uint8)
    return Image.fromarray(overlay), Image.fromarray(colored)


def render_prob_bars(classes, probs, pred_idx):
    pairs = sorted(zip(classes, probs), key=lambda x: -x[1])
    rows = []
    for cls, prob in pairs:
        is_top   = (cls == classes[pred_idx])
        name_cls = "prob-name-top" if is_top else "prob-name"
        pct_cls  = "prob-pct-top"  if is_top else "prob-pct"
        fill_cls = "prob-fill-top" if is_top else "prob-fill-rest"
        rows.append(f"""
        <div class="prob-row">
          <div class="prob-header">
            <span class="{name_cls}">{fmt(cls)}</span>
            <span class="{pct_cls}">{prob*100:.1f}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill {fill_cls}" style="width:{prob*100:.2f}%"></div>
          </div>
        </div>""")
    return f'<div class="prob-section">{"".join(rows)}</div>'


def render_raw_table(classes, probs, pred_idx):
    pairs = sorted(zip(classes, probs), key=lambda x: -x[1])
    rows = []
    for cls, prob in pairs:
        is_top   = cls == classes[pred_idx]
        row_cls  = ' class="top-row"' if is_top else ""
        acc_cls  = ' class="right accent"' if is_top else ' class="right"'
        rows.append(
            f'<tr{row_cls}>'
            f'<td>{fmt(cls)}</td>'
            f'<td class="right">{prob:.4f}</td>'
            f'<td{acc_cls}>{prob:.1%}</td>'
            f'</tr>'
        )
    return f"""
    <table class="raw-table">
      <thead><tr>
        <th>Class</th>
        <th class="right">Score</th>
        <th class="right">Probability</th>
      </tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>"""


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    try:
        model, classes = load_model()
        ckpt_mb    = MODEL_PATH.stat().st_size / (1024 ** 2)
        load_error = None
    except Exception as e:
        model, classes = None, []
        load_error = str(e)

    if load_error:
        st.error(f"Model failed to load: {load_error}")
    else:
        st.markdown('<div class="sidebar-heading">Model</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="info-block">
          <div class="info-row">
            <span class="info-key">Architecture</span>
            <span class="info-val">EfficientNet-B0</span>
          </div>
          <div class="info-row">
            <span class="info-key">Input size</span>
            <span class="info-val">{IMAGE_SIZE} × {IMAGE_SIZE}</span>
          </div>
          <div class="info-row">
            <span class="info-key">Checkpoint</span>
            <span class="info-val">{ckpt_mb:.1f} MB</span>
          </div>
          <div class="info-row">
            <span class="info-key">Held-out accuracy</span>
            <span class="info-val" style="color:#c8962e">100%</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        class_entries = "".join(
            f'<div class="class-entry">{fmt(c)}</div>' for c in classes
        )
        st.markdown(f"""
        <div class="sidebar-heading" style="margin-top:0.4rem">Classes</div>
        <div class="info-block">
          <div class="class-list">{class_entries}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-heading" style="margin-top:0.4rem">Settings</div>',
                unsafe_allow_html=True)
    conf_threshold = st.slider(
        "Confidence threshold",
        min_value=0.50, max_value=0.99,
        value=DEFAULT_THRESHOLD, step=0.01,
        label_visibility="collapsed",
    )
    st.markdown(f"""
    <div class="threshold-note">
      Predictions below <strong>{conf_threshold:.0%}</strong> are flagged as low confidence.
      Raise the threshold to be more strict, lower it to be more permissive.
    </div>
    """, unsafe_allow_html=True)


# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
  <div class="page-header-eyebrow">CSC3109 · Group 27</div>
  <div class="page-header-title">Aerial Scene Classifier</div>
  <div class="page-header-sub">
    Upload a satellite or aerial image to classify it using a fine-tuned EfficientNet-B0.
  </div>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.stop()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload an aerial image",
    type=["jpg", "jpeg", "png"],
    help="JPG or PNG. The model expects an overhead or satellite-style aerial image.",
)

if uploaded_file is None:
    class_tags = "".join(
        f'<span class="hint-class">{fmt(c)}</span>'
        for c in ["oil_gas_field", "oil_well", "solar_panel", "storage_tank"]
    )
    st.markdown(f"""
    <div class="upload-hint">
      The model classifies aerial images into one of four categories.
      <div class="hint-classes">{class_tags}</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ── Inference ─────────────────────────────────────────────────────────────────
try:
    image = Image.open(uploaded_file)
    image.load()
except UnidentifiedImageError:
    st.error("The uploaded file could not be read as an image.")
    st.stop()
except OSError as e:
    st.error(f"Could not open image: {e}")
    st.stop()

tensor = preprocess(image)

try:
    pred_idx, probs, inference_ms = run_inference(model, tensor)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

predicted_class = classes[pred_idx]
confidence      = probs[pred_idx]
is_confident    = confidence >= conf_threshold


# ── Results layout ────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1.15], gap="large")

with left_col:
    st.markdown('<div class="img-label">Uploaded image</div>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)

with right_col:

    # Prediction card
    if is_confident:
        st.markdown(f"""
        <div class="pred-card pred-card-ok">
          <div class="pred-eyebrow pred-eyebrow-ok">Prediction</div>
          <div class="pred-name">{fmt(predicted_class)}</div>
          <div class="pred-desc">{CLASS_DESCRIPTIONS.get(predicted_class, "")}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="pred-card pred-card-warn">
          <div class="pred-eyebrow pred-eyebrow-warn">Low confidence prediction</div>
          <div class="pred-name">{fmt(predicted_class)}</div>
          <div class="pred-desc">{CLASS_DESCRIPTIONS.get(predicted_class, "")}</div>
          <div class="warn-note">
            Confidence is <strong>{confidence:.1%}</strong>, below the
            <strong>{conf_threshold:.0%}</strong> threshold. This image may not closely
            resemble any of the four aerial scene categories.
          </div>
        </div>
        """, unsafe_allow_html=True)

    # Metrics
    conf_color = "#c8962e" if is_confident else "#8b6914"
    st.markdown(f"""
    <div class="metrics-row">
      <div class="metric-tile">
        <div class="metric-label">Confidence</div>
        <div class="metric-value" style="color:{conf_color}">{confidence:.1%}</div>
        <div class="metric-sub">{"Above threshold" if is_confident else f"Below {conf_threshold:.0%}"}</div>
      </div>
      <div class="metric-tile">
        <div class="metric-label">Inference time</div>
        <div class="metric-value">{inference_ms:.0f} ms</div>
        <div class="metric-sub">CPU · single image</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Tabs
    tab_probs, tab_gradcam = st.tabs(["Class probabilities", "GradCAM"])

    with tab_probs:
        st.markdown(render_prob_bars(classes, probs, pred_idx), unsafe_allow_html=True)
        with st.expander("Raw values"):
            st.markdown(render_raw_table(classes, probs, pred_idx), unsafe_allow_html=True)

    with tab_gradcam:
        st.markdown(f"""
        <div class="gradcam-context">
          The model classified this image as <strong>{fmt(predicted_class)}</strong> with
          <strong>{confidence:.1%}</strong> confidence. The maps below show which parts of the
          image most influenced that decision, warmer regions had the strongest effect.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Generating activation maps…"):
            try:
                overlay, heatmap = generate_gradcam(model, image, pred_idx)
                g1, g2 = st.columns(2)
                with g1:
                    st.image(overlay, caption="Overlay", use_container_width=True)
                with g2:
                    st.image(heatmap, caption="Activation map", use_container_width=True)
                st.markdown("""
                <div class="gradcam-legend">
                  <span class="legend-item">
                    <span class="legend-dot" style="background:#d73027"></span>High activation
                  </span>
                  <span class="legend-item">
                    <span class="legend-dot" style="background:#fee08b"></span>Moderate
                  </span>
                  <span class="legend-item">
                    <span class="legend-dot" style="background:#4575b4"></span>Low activation
                  </span>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.markdown(
                    f'<div class="error-note">Could not generate activation maps: {e}</div>',
                    unsafe_allow_html=True,
                )