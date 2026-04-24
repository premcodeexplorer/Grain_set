import streamlit as st
import torch
import torch.nn as nn
import timm
from torchvision import transforms
from PIL import Image
import plotly.graph_objects as go
import os

# ──────────────────────────────────────────────
# Model Definition
# ──────────────────────────────────────────────
class GrainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "tf_efficientnetv2_s", pretrained=False,
            num_classes=0, global_pool="avg",
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(1280, 512),
            nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(512, 7),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
CLASS_LABELS = ["NOR", "F&S", "SD", "MY", "AP", "BN", "OTHER"]
CLASS_FULL = {
    "NOR": "Normal \u2014 Healthy Grain", "F&S": "Fusarium & Shriveled",
    "SD": "Sprouted", "MY": "Moldy", "AP": "Attacked by Pests",
    "BN": "Broken", "OTHER": "Impurity / Heated / Unripe",
}
CLASS_GRADE = {
    "NOR": "A", "F&S": "C", "SD": "C", "MY": "C",
    "AP": "C", "BN": "B/C", "OTHER": "Rejected",
}
RECOMMENDATIONS = {
    "NOR":   ("success", "Excellent quality grain. Ready for market."),
    "BN":    ("warning", "Minor damage detected. Grade B quality."),
    "F&S":   ("error",   "Fusarium infection detected. Not suitable for consumption."),
    "SD":    ("error",   "Sprouted grain detected. Not suitable for processing."),
    "MY":    ("error",   "Mold detected. Health risk. Reject immediately."),
    "AP":    ("error",   "Pest damage detected. Not suitable for market."),
    "OTHER": ("error",   "Impurity or damage detected. Reject."),
}
CLASS_CHART_LABELS = [
    "NOR - Normal", "F&S - Fusarium", "SD - Sprouted",
    "MY - Moldy", "AP - Pest Attack", "BN - Broken", "OTHER - Impurity",
]
GRADE_COLORS = {"A": "#346739", "B/C": "#b8860b", "C": "#b92d2d", "Rejected": "#b92d2d"}
BAR_COLORS = ["#79AE6F", "#b92d2d", "#b92d2d", "#b92d2d", "#b92d2d", "#b8860b", "#b92d2d"]

PREPROCESS = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────
@st.cache_resource
def load_model(path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GrainModel()
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device

def predict(model, device, image: Image.Image):
    img = image.convert("RGB")
    tensor = PREPROCESS(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
    return int(probs.argmax()), probs

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="MilletSaarthi", page_icon="\U0001F33E",
    layout="wide", initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────
# CSS — all styling uses Streamlit's native containers
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
*, *::before, *::after { font-family: 'Inter', sans-serif; }

.stApp { background: #F2EDC2; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #2a5430, #346739);
}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] h5, section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] td,
section[data-testid="stSidebar"] th, section[data-testid="stSidebar"] div {
    color: #F2EDC2 !important; font-weight: 500;
}
section[data-testid="stSidebar"] hr { border-color: rgba(159,203,152,0.25) !important; }
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #9FCB98 !important; font-weight: 900 !important; font-size: 2rem !important;
}
section[data-testid="stSidebar"] input {
    background: rgba(242,237,194,0.12) !important; color: #F2EDC2 !important;
    border: 1.5px solid rgba(159,203,152,0.35) !important; border-radius: 8px !important;
}
button[data-testid="collapsedControl"] {
    background: #346739 !important; color: #F2EDC2 !important;
    border-radius: 0 10px 10px 0; border: none !important;
}
button[data-testid="collapsedControl"] svg { fill: #F2EDC2 !important; stroke: #F2EDC2 !important; }

/* ── Typography ── */
h1, h2, h3, h4, h5, h6 { color: #346739 !important; font-weight: 700 !important; }
p, span, li, label, div, .stMarkdown, .stMarkdown p, .stMarkdown span,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] span {
    color: #2d3a2e !important;
}
.hero-box *, .hero-box p, .hero-box span, .hero-box div { color: inherit !important; }

/* ── Hero ── */
.hero-box {
    background: linear-gradient(135deg, #346739 0%, #79AE6F 100%);
    border-radius: 18px; padding: 30px 36px 22px;
    margin-bottom: 6px; box-shadow: 0 4px 20px rgba(52,103,57,0.18);
}
.hero-title { font-size: 2.2rem; font-weight: 900; color: #F2EDC2; margin: 0; line-height: 1.1; }
.hero-sub { font-size: 1rem; font-weight: 500; color: #9FCB98; margin-top: 4px; }
.hero-badge {
    display: inline-block; background: rgba(242,237,194,0.2);
    border: 1px solid rgba(242,237,194,0.35); border-radius: 20px;
    padding: 4px 14px; font-size: 0.78rem; font-weight: 600; color: #F2EDC2; margin-top: 8px;
}

/* ── Model status ── */
.model-status {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(52,103,57,0.08); border: 1.5px solid #9FCB98;
    border-radius: 20px; padding: 5px 16px;
    font-size: 0.82rem; font-weight: 600; color: #346739 !important; margin-bottom: 4px;
}
.status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.status-dot.ok { background: #346739; }
.status-dot.err { background: #b92d2d; }

/* ── Style Streamlit expanders as clean boxes ── */
.streamlit-expanderHeader {
    font-size: 1rem !important; font-weight: 800 !important;
    color: #346739 !important; background: #fff !important;
    border-radius: 14px 14px 0 0 !important;
    border: none !important; padding: 16px 20px !important;
}
.streamlit-expanderContent {
    background: #fff !important; border-radius: 0 0 14px 14px !important;
    border: none !important; padding: 0 20px 20px !important;
}
details[data-testid="stExpander"] {
    background: #fff; border-radius: 14px !important;
    border: 1.5px solid #9FCB98 !important;
    box-shadow: 0 2px 10px rgba(52,103,57,0.06);
    margin-bottom: 14px;
}
details[data-testid="stExpander"] summary {
    font-weight: 800 !important; color: #346739 !important;
    padding: 16px 20px !important;
}
details[data-testid="stExpander"] > div {
    padding: 0 20px 16px !important;
}

/* ── Image ── */
[data-testid="stImage"] img {
    max-height: 300px; width: auto; max-width: 100%;
    object-fit: contain; border-radius: 10px;
    display: block; margin: 0 auto;
}
[data-testid="stImage"] {
    display: flex; justify-content: center;
}

/* ── Confidence result ── */
.result-block {
    background: #fff; border-radius: 14px; padding: 24px 20px;
    border: 1.5px solid #9FCB98; box-shadow: 0 2px 10px rgba(52,103,57,0.06);
    text-align: center;
}
.result-block * { color: inherit !important; }
.conf-val { font-size: 3rem; font-weight: 900; line-height: 1; letter-spacing: -0.04em; }
.conf-lbl { font-size: 0.78rem; font-weight: 700; color: #79AE6F !important;
    text-transform: uppercase; letter-spacing: 0.1em; margin-top: 2px; }
.cls-name { font-size: 1.15rem; font-weight: 800; color: #346739 !important; margin: 8px 0 2px; }
.cls-desc { font-size: 0.88rem; font-weight: 500; color: #5a6e5c !important; margin-bottom: 10px; }
.grade-badge {
    display: inline-block; padding: 6px 20px; border-radius: 10px;
    font-size: 1.05rem; font-weight: 800; color: #fff !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(159,203,152,0.1); border: 2px dashed #9FCB98 !important;
    border-radius: 14px; padding: 12px;
}

/* ── Tables ── */
.stTable table, [data-testid="stTable"] table {
    width: 100%; border-collapse: separate; border-spacing: 0;
    border-radius: 10px; overflow: hidden;
}
.stTable th, [data-testid="stTable"] th {
    background: #346739 !important; color: #F2EDC2 !important;
    font-weight: 700 !important; font-size: 0.88rem; padding: 10px 14px !important;
}
.stTable td, [data-testid="stTable"] td {
    color: #2d3a2e !important; font-weight: 600 !important;
    font-size: 0.88rem; padding: 9px 14px !important;
    border-bottom: 1px solid #e8e4c8; background: #fff !important;
}
.stTable tr:last-child td, [data-testid="stTable"] tr:last-child td {
    background: rgba(159,203,152,0.25) !important;
    font-weight: 800 !important; color: #346739 !important;
}
[data-testid="stTable"] *, .stTable *, table td, table th { color: #2d3a2e !important; }
[data-testid="stTable"] thead *, .stTable thead * { color: #F2EDC2 !important; }

/* ── Section header ── */
.sec-header {
    font-size: 1.05rem; font-weight: 800; color: #346739 !important;
    margin: 20px 0 10px; padding-bottom: 8px;
    border-bottom: 2.5px solid #9FCB98;
    letter-spacing: -0.01em;
}

/* ── Alerts ── */
.stAlert { border-radius: 12px !important; font-weight: 600 !important; }

/* ── Divider ── */
hr { border-color: #9FCB98 !important; opacity: 0.4; }

/* ── Footer ── */
.footer-text {
    text-align: center; color: #79AE6F !important; font-weight: 500;
    font-size: 0.82rem; margin-top: 20px; padding: 12px 0;
    border-top: 1px solid rgba(159,203,152,0.3);
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #F2EDC2; }
::-webkit-scrollbar-thumb { background: #9FCB98; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### About MilletSaarthi")
    st.markdown(
        "**MilletSaarthi** uses a fine-tuned **EfficientNetV2-S** deep learning "
        "model to classify grain quality into **7 categories** across "
        "wheat, maize, sorghum, and rice."
    )
    st.divider()
    st.metric("Test F1 Score", "98.98 %")
    st.markdown("""
| Detail | Value |
|--------|-------|
| **Dataset** | GrainSet (*Nature Scientific Data, 2023*) |
| **Backbone** | EfficientNetV2-S (timm) |
| **Input** | 256 x 256 RGB |
| **Classes** | 7 |
| **Grains** | Wheat, Maize, Sorghum, Rice |
    """)
    st.divider()
    st.markdown("##### Model path")
    model_path = st.text_input("Path", value="best_model.pth", label_visibility="collapsed")

# ──────────────────────────────────────────────
# Hero
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <p class="hero-title">\U0001F33E MilletSaarthi</p>
    <p class="hero-sub">AI-Powered Grain Quality Inspector</p>
    <span class="hero-badge">EfficientNetV2-S &bull; 98.98% F1 Score &bull; 7 Quality Classes</span>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Load model
# ──────────────────────────────────────────────
model_ready = False
if not os.path.isfile(model_path):
    st.markdown(
        '<div class="model-status"><span class="status-dot err"></span> '
        f'Model not found at <b>{model_path}</b></div>', unsafe_allow_html=True)
else:
    try:
        model, device = load_model(model_path)
        st.markdown(
            f'<div class="model-status"><span class="status-dot ok"></span> '
            f'Model loaded &bull; Device: <b>{device}</b></div>', unsafe_allow_html=True)
        model_ready = True
    except Exception as e:
        st.error(f"Failed to load model: {e}")

# ──────────────────────────────────────────────
# Upload & Predict
# ──────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

with col_upload:
    with st.expander("\U0001F4F7  Upload Grain Image", expanded=True):
        uploaded = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        if uploaded:
            image = Image.open(uploaded)
            st.image(image, caption="Uploaded image", use_column_width=True)

with col_result:
    with st.expander("\U0001F50D  Analysis Result", expanded=True):
        if uploaded and model_ready:
            with st.spinner("Analysing grain..."):
                idx, probs = predict(model, device, image)

            label = CLASS_LABELS[idx]
            full = CLASS_FULL[label]
            grade = CLASS_GRADE[label]
            confidence = float(probs[idx]) * 100
            grade_color = GRADE_COLORS.get(grade, "#5a6e5c")

            st.markdown(f"""
<div style="text-align:center; padding:10px 0;">
    <div class="conf-val" style="color:{grade_color};">{confidence:.1f}%</div>
    <div class="conf-lbl">Confidence</div>
    <div class="cls-name">{label}</div>
    <div class="cls-desc">{full}</div>
    <span class="grade-badge" style="background:{grade_color};">Grade {grade}</span>
</div>
""", unsafe_allow_html=True)

            level, msg = RECOMMENDATIONS[label]
            icon = {"success": "\u2705", "warning": "\u26a0\ufe0f", "error": "\u274c"}[level]
            getattr(st, level)(f"{icon} {msg}")
        else:
            st.markdown("""
<div style="text-align:center; padding:40px 10px; opacity:0.4;">
    <p style="font-size:2rem; margin:0;">\U0001F50D</p>
    <p style="font-size:0.88rem; font-weight:700; color:#346739 !important;">
        Upload an image to see results</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Probability chart — full width
# ──────────────────────────────────────────────
if uploaded and model_ready:
    with st.expander("\U0001F4CA  Class Probabilities", expanded=True):
        fig = go.Figure(go.Bar(
            x=CLASS_CHART_LABELS,
            y=[float(p) * 100 for p in probs],
            marker_color=BAR_COLORS,
            marker_line_color="#346739",
            marker_line_width=1.5,
            text=[f"{float(p)*100:.1f}%" for p in probs],
            textposition="outside",
            textfont=dict(size=13, color="#346739", family="Inter"),
            width=0.6,
        ))
        fig.update_layout(
            height=380,
            margin=dict(t=16, b=60, l=50, r=20),
            plot_bgcolor="rgba(159,203,152,0.06)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#346739", family="Inter", size=13),
            yaxis=dict(title="Confidence (%)", range=[0, 115],
                       gridcolor="rgba(159,203,152,0.2)",
                       title_font=dict(size=13, color="#346739")),
            xaxis=dict(tickfont=dict(size=11, color="#346739"),
                       tickangle=-25),
            bargap=0.25,
        )
        st.plotly_chart(fig, use_column_width=True)

# ──────────────────────────────────────────────
# Class Reference — each card is a separate markdown
# ──────────────────────────────────────────────
with st.expander("\U0001F4D6  Quality Classes Reference", expanded=True):
    class_info = [
        ("NOR",   "Normal \u2014 Healthy Grain",   "A",        "#346739"),
        ("F&S",   "Fusarium & Shriveled",           "C",        "#b92d2d"),
        ("SD",    "Sprouted Grain",                  "C",        "#b92d2d"),
        ("MY",    "Moldy Grain",                     "C",        "#b92d2d"),
        ("AP",    "Attacked by Pests",               "C",        "#b92d2d"),
        ("BN",    "Broken Grain",                    "B/C",      "#b8860b"),
        ("OTHER", "Impurity / Heated / Unripe",      "Rejected", "#b92d2d"),
    ]
    ref_cols = st.columns(7)
    for i, (code, name, grade, color) in enumerate(class_info):
        with ref_cols[i]:
            st.markdown(
                f'<div style="background:#f9f9f5; border-radius:12px; padding:14px 10px; '
                f'border-left:4px solid {color}; min-height:110px;">'
                f'<p style="font-size:1rem; font-weight:800; color:{color} !important; margin:0;">{code}</p>'
                f'<p style="font-size:0.72rem; font-weight:600; color:#5a6e5c !important; '
                f'margin:3px 0 8px; line-height:1.3;">{name}</p>'
                f'<span style="display:inline-block; padding:3px 8px; border-radius:6px; '
                f'font-size:0.68rem; font-weight:700; color:#fff !important; '
                f'background:{color};">Grade {grade}</span></div>',
                unsafe_allow_html=True,
            )

# ──────────────────────────────────────────────
# Comparison table
# ──────────────────────────────────────────────
with st.expander("\U0001F3C6  Model Comparison", expanded=True):
    st.table({
        "Model": ["SVM", "VGG-19", "ResNet-50",
                   "ResNet-152 (paper baseline)", "Ours (EfficientNetV2-S)"],
        "F1 Score (%)": ["70.60", "93.00", "95.00", "96.40", "98.98"],
    })

# Footer
st.markdown(
    "<p class='footer-text'>Built with Streamlit & PyTorch &bull; "
    "GrainSet Dataset (Nature Scientific Data, 2023) &bull; EfficientNetV2-S</p>",
    unsafe_allow_html=True)
