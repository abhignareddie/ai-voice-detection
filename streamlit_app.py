import io
import os
import librosa
import numpy as np
import soundfile as sf
import streamlit as st
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "results", "model.h5"),
    os.path.join(BASE_DIR, "model.h5"),
]

st.set_page_config(page_title="AI Voice Gender Detection", page_icon="🎤", layout="centered")


def create_model(vector_length: int = 128):
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(vector_length,)),
        tf.keras.layers.Dense(256),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(loss="binary_crossentropy", metrics=["accuracy"], optimizer="adam")
    return model


@st.cache_resource
def load_voice_model():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            model = create_model(vector_length=128)
            model.load_weights(path)
            return model, os.path.relpath(path, BASE_DIR)
    raise FileNotFoundError("Could not find results/model.h5 or model.h5.")


def load_audio_bytes(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        y = np.asarray(data, dtype=np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        return y, sr
    except Exception:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            tmp.write(audio_bytes)
            tmp.flush()
            y, sr = librosa.load(tmp.name, sr=22050, mono=True)
            return y, sr


def predict_gender(model, audio_bytes: bytes) -> tuple[str, float, float]:
    y, sr = load_audio_bytes(audio_bytes)
    if y.size == 0:
        raise ValueError("Audio clip is empty.")
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
    features = mel.astype(np.float32).reshape(1, -1)
    male_prob = float(np.clip(model.predict(features, verbose=0)[0][0], 0.0, 1.0))
    female_prob = 1.0 - male_prob
    gender = "male" if male_prob > female_prob else "female"
    return gender, male_prob, female_prob


st.title("🎤 AI Voice Gender Detection")
st.write("Record your voice or upload an audio clip to predict gender.")

model, model_rel_path = load_voice_model()

tab_record, tab_upload = st.tabs(["🎙️ Record", "📁 Upload File"])

audio_bytes = None
with tab_record:
    recorded = st.audio_input("Record a voice clip")
    if recorded is not None:
        audio_bytes = recorded.getvalue()

with tab_upload:
    uploaded = st.file_uploader(
        "Upload an audio file",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
    )
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()

if audio_bytes:
    st.audio(audio_bytes)
    if st.button("Detect Gender", type="primary"):
        with st.spinner("Analyzing voice..."):
            try:
                gender, male_prob, female_prob = predict_gender(model, audio_bytes)
                st.subheader(f"Prediction: **{gender.capitalize()}**")
                col1, col2 = st.columns(2)
                col1.metric("Male", f"{male_prob * 100:.2f}%")
                col2.metric("Female", f"{female_prob * 100:.2f}%")
                st.progress(male_prob, text=f"Male: {male_prob * 100:.1f}%")
                st.progress(female_prob, text=f"Female: {female_prob * 100:.1f}%")

                img_path = os.path.join(BASE_DIR, f"{gender}.png")
                if os.path.exists(img_path):
                    st.image(img_path, width=260)
            except Exception as exc:
                st.error(f"Could not analyze audio: {type(exc).__name__}: {exc}")

st.caption(f"Model: `{model_rel_path}`")
