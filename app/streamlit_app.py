"""ASL fingerspelling demo with user-confirmed text composition."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src.config import MODELS_DIR
from src.inference import load_classifier, decode_image, classify, apply_label

st.set_page_config(page_title="ASL Studio | Fingerspelling", page_icon="🤟", layout="wide")
st.title("ASL Studio")
st.caption("MobileNet · 29 still-image classes · Fingerspelling to text")
st.info("Prototype: single hand-sign images, not full ASL translation. J and Z involve motion; still images cannot fully represent them.")
path = MODELS_DIR / "mobilenet.keras"

@st.cache_resource
def get_model(path, version):
    return load_classifier(path)

with st.sidebar:
    st.header("Inference")
    threshold = st.slider("Minimum model score", 0.0, 1.0, 0.85, 0.05)
    st.caption("Scores are uncalibrated; a high score does not guarantee correctness.")
    source = st.radio("Input source", ["Upload image", "Camera snapshot"])

if "sequence" not in st.session_state:
    st.session_state.sequence = ""
if source == "Upload image":
    item = st.file_uploader("Upload a centered hand-sign image", type=["jpg", "jpeg", "png"])
else:
    item = st.camera_input("Center one hand sign in the image")

if not path.is_file():
    st.error("Place the recovered model in models/mobilenet.keras first.")
elif item:
    try:
        left, right = st.columns(2)
        raw = item.getvalue()
        result = classify(get_model(path, path.stat().st_mtime_ns), decode_image(raw), threshold)
        top = result["top3"][0]
        with left:
            st.image(raw, caption="Input sign", use_container_width=True)
        with right:
            st.subheader(top["label"] if result["accepted"] else "Uncertain prediction")
            st.metric("Highest model score", f"{top['score']:.1%}")
            for row in result["top3"]:
                st.progress(row["score"], text=f"{row['label']} · {row['score']:.1%}")
            if st.button("Confirm sign", disabled=not result["accepted"]):
                st.session_state.sequence = apply_label(st.session_state.sequence, top["label"])
    except (ValueError, OSError) as e:
        st.error(str(e))

st.subheader("Composed text")
st.text_area("Current sequence", value=st.session_state.sequence, disabled=True, key=f"seq_{st.session_state.sequence}")
a, b, c = st.columns(3)
if a.button("Add space"):
    st.session_state.sequence += " "
    st.rerun()
if b.button("Delete last character"):
    st.session_state.sequence = st.session_state.sequence[:-1]
    st.rerun()
if c.button("Clear text"):
    st.session_state.sequence = ""
    st.rerun()
st.download_button("Download text", st.session_state.sequence, file_name="asl_text.txt")
