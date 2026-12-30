"""Read handwritten digits from a photo or a drawing. Run with: streamlit run app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import UnidentifiedImageError
from tensorflow.keras import models

from drawing_pad import drawing_pad
from photo import SURE, annotate, load_photo, read_photo
from preprocessing import centre, shrink

MODEL_DIR = Path(__file__).parent / "models"


@st.cache_resource(show_spinner="Loading the models...")
def load_models():
    return {
        "Original model": models.load_model(MODEL_DIR / "baseline_cnn.keras"),
        "Improved model": models.load_model(MODEL_DIR / "improved_cnn.keras"),
    }


def predict(model, image):
    """Return the 10 class probabilities for one 28x28 image."""
    return model(image[np.newaxis, ..., np.newaxis], training=False).numpy()[0]


def probability_chart(probs):
    data = pd.DataFrame({"digit": range(10), "probability": probs, "top": probs == probs.max()})
    return alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("probability:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", tickCount=3)),
        y=alt.Y("digit:O", title=None, axis=alt.Axis(labelOverlap=False)),
        color=alt.condition("datum.top", alt.value("#2a78d6"), alt.value("#9aa3ad")),
        tooltip=["digit", alt.Tooltip("probability", format=".1%")],
    ).properties(height=260)


def photo_page(model):
    """Take or upload a photo and read every digit in it."""
    photo_column, result_column = st.columns([1, 1], gap="large")

    with photo_column:
        source = st.radio("Photo source", ["Use the camera", "Upload a photo"],
                          horizontal=True, label_visibility="collapsed")
        if source == "Use the camera":
            file = st.camera_input("Photograph your digits", resolution="1080p")
        else:
            file = st.file_uploader("Choose a photo (on a phone, this can open the camera)",
                                    type=["jpg", "jpeg", "png", "webp"])
        st.caption("Use a dark pen on plain or lined paper, leave a small gap between digits, "
                   "and fill the picture with the page. Hold it upright and in focus.")

    with result_column:
        if file is None:
            st.info("The digits will appear here once you take a photo.")
            return
        try:
            photo = load_photo(file)
        except (UnidentifiedImageError, OSError):
            st.error("That file could not be opened as a picture. Try another photo.")
            return
        with st.spinner("Reading the digits..."):
            lines = read_photo(photo, lambda images: model(
                np.asarray(images)[..., np.newaxis], training=False).numpy())
        digits = [digit for line in lines for number in line for digit in number]
        if not digits:
            st.warning("No digits found. Move closer, add light, or use a darker pen.")
            return

        st.metric("Digits found", len(digits))
        st.write("What it read (digits written close together are joined into one number):")
        st.code("\n".join("  ".join("".join(str(d.value) for d in number) for number in line)
                          for line in lines), language=None)
        unsure = sum(digit.confidence < SURE for digit in digits)
        if unsure:
            st.warning(f"Check the {unsure} marked in orange: the model is less sure there.")
        st.image(annotate(photo, lines), width="stretch")


def drawing_page(networks):
    """Draw one digit and compare the two models."""
    pad_column, result_column = st.columns([1, 2], gap="large")

    with pad_column:
        drawing = drawing_pad()
        auto_centre = st.toggle("Centre and resize my digit first", value=True)
        st.caption("Turn this off, then draw a small digit in a corner to see where the models struggle.")

    with result_column:
        if drawing is None:
            st.info("Your results will appear here once you draw something.")
        else:
            image = centre(drawing) if auto_centre else shrink(drawing)
            results = {name: predict(model, image) for name, model in networks.items()}

            for column, (name, probs) in zip(st.columns(2, gap="medium"), results.items()):
                with column:
                    st.metric(name, int(probs.argmax()))
                    st.caption(f"{probs.max():.1%} confident")
                    st.altair_chart(probability_chart(probs), width="stretch")

            seen, note = st.columns([1, 4], vertical_alignment="center")
            seen.image(image, width=112)
            note.write("This is the 28×28 image the models receive.")
            if len({int(p.argmax()) for p in results.values()}) > 1:
                note.write("**The models disagree on this one.**")


st.set_page_config(page_title="Digit recognition", page_icon="✏️", layout="wide")
st.title("Can a neural network read your handwriting?")
networks = load_models()

mode = st.segmented_control("Mode", ["Photo of many digits", "Draw one digit"],
                            default="Photo of many digits", required=True,
                            label_visibility="collapsed")
if mode == "Draw one digit":
    st.write("Draw one digit from 0 to 9. Two models will try to read it.")
    drawing_page(networks)
else:
    st.write("Photograph a page of handwritten digits. The improved model reads them all at once.")
    photo_page(networks["Improved model"])

with st.expander("How do the two models differ?"):
    st.markdown("""
Both are convolutional neural networks trained on MNIST. The improved one also saw
randomly shifted, rotated and zoomed digits during training.

| Accuracy on the 10,000 MNIST test images | Original | Improved |
|---|---|---|
| Unchanged | 99.16% | 99.40% |
| Rotated 15° | 97.83% | 99.03% |
| Shifted 3 pixels right and down | 41.59% | 98.88% |

The models only know digits, so they will guess a digit even if you draw something else.
A high confidence score does not guarantee a correct answer.
""")
