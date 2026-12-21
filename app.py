import os
import gradio as gr
import librosa
import numpy as np
import tensorflow as tf

try:
    import spaces
    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False


def gpu_if_available(func):
    if HAS_SPACES and os.environ.get("SPACES_ZERO_GPU") == "1":
        return spaces.GPU(func)
    if HAS_SPACES:
        return spaces.GPU(func)
    return func


MODEL_CANDIDATES = [
    "model.h5",
    "results/model.h5",
]


def load_voice_model():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return tf.keras.models.load_model(path, compile=False), path
    raise FileNotFoundError(
        "Could not find model.h5 in Space root or results/model.h5."
    )


model, model_path = load_voice_model()


def extract_features(audio_path: str, expected_shape: tuple) -> np.ndarray:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    if y.size == 0:
        raise ValueError("Audio file is empty.")

    n_mfcc = 40
    if len(expected_shape) == 2 and expected_shape[-1] and expected_shape[-1] % 3 == 0:
        n_mfcc = max(13, expected_shape[-1] // 3)
    elif len(expected_shape) == 2 and expected_shape[-1]:
        n_mfcc = expected_shape[-1]

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if len(expected_shape) == 2:
        feat = np.mean(mfcc, axis=1)
        target_len = expected_shape[-1] or feat.shape[0]
        if feat.shape[0] < target_len:
            feat = np.pad(feat, (0, target_len - feat.shape[0]))
        elif feat.shape[0] > target_len:
            feat = feat[:target_len]
        return np.expand_dims(feat.astype(np.float32), axis=0)

    target_h = expected_shape[1] or 40
    target_w = expected_shape[2] or 100
    spec = librosa.util.fix_length(mfcc, size=target_w, axis=1)
    if spec.shape[0] != target_h:
        spec = np.resize(spec, (target_h, target_w))
    spec = spec.astype(np.float32)
    if len(expected_shape) == 4:
        channels = expected_shape[-1] or 1
        spec = np.stack([spec] * channels, axis=-1)
        return np.expand_dims(spec, axis=0)
    return np.expand_dims(spec, axis=0)


@gpu_if_available
def predict(audio_path):
    if not audio_path:
        return "Please upload or record an audio clip."

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    try:
        x = extract_features(audio_path, input_shape)
        preds = model.predict(x, verbose=0)
        probs = np.asarray(preds).squeeze()

        if probs.ndim == 0 or probs.size == 1:
            score = float(np.clip(probs, 0.0, 1.0))
            label = "Class 1" if score >= 0.5 else "Class 0"
            return (
                f"Prediction: {label} (score={score:.4f})\n"
                f"Model: {model_path} | Input shape: {input_shape}"
            )

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        return (
            f"Prediction: Class {top_idx} (confidence={confidence:.4f})\n"
            f"Scores: {np.round(probs, 4).tolist()}\n"
            f"Model: {model_path} | Input shape: {input_shape}"
        )
    except Exception as exc:
        return f"Inference error: {exc} (model input shape: {input_shape})"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Voice sample"),
    outputs=gr.Textbox(label="Result"),
    title="AI Voice Detection",
    description=f"Loaded `{model_path}`",
)

demo.launch()
