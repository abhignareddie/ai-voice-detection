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
    if HAS_SPACES:
        return spaces.GPU(duration=30)(func)
    return func


MODEL_CANDIDATES = [
    "results/model.h5",
    "model.h5",
]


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


def load_voice_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for rel_path in MODEL_CANDIDATES:
        full_path = os.path.join(base_dir, rel_path)
        if os.path.exists(full_path):
            model = create_model(vector_length=128)
            model.load_weights(full_path)
            return model, rel_path
    raise FileNotFoundError(
        "Could not find model.h5 in Space root or results/model.h5."
    )


model, model_path = load_voice_model()


def extract_features(audio_path: str) -> np.ndarray:
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    if y.size == 0:
        raise ValueError("Audio file is empty.")
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
    return mel.astype(np.float32).reshape(1, -1)


@gpu_if_available
def predict(audio_path):
    if not audio_path:
        return "Please upload or record an audio clip."

    try:
        features = extract_features(audio_path)
        male_prob = float(np.clip(model.predict(features, verbose=0)[0][0], 0.0, 1.0))
        female_prob = 1.0 - male_prob
        gender = "male" if male_prob > female_prob else "female"
        return (
            f"Gender: {gender}\n"
            f"Probabilities: Male: {male_prob * 100:.2f}% | Female: {female_prob * 100:.2f}%"
        )
    except Exception as exc:
        return f"Inference error: {exc}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Voice sample"),
    outputs=gr.Textbox(label="Result"),
    title="AI Voice Gender Detection",
    description=f"Upload or record a voice clip to detect gender (loaded `{model_path}`).",
)

if __name__ == "__main__":
    demo.launch()
