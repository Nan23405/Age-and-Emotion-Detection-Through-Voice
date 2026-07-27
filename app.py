import os
import numpy as np
import librosa
import tensorflow as tf
import gradio as gr


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

gender_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "Gender_Model.keras")
)

age_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "Age_Model.keras")
)

emotion_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "Emotion_Model.keras")
)




gender_classes = [
    "Female",
    "Male"
]
age_classes = [
    "Teens",
    "Twenties",
    "Thirties",
    "Fourties",
    "Fifties",
    "Sixties",
    "Seventies",
    "Eighties"
]
emotion_classes = [
    "Angry",
    "Calm",
    "Disgust",
    "Fearful",
    "Happy",
    "Neutral",
    "Sad",
    "Surprised"
]



def extract_features(audio_path):
    signal, sr = librosa.load(audio_path, sr=22050)

    target_length = 4 * sr  # 4 seconds

    if len(signal) < target_length:
        signal = np.pad(signal, (0, target_length - len(signal)))
    else:
        signal = signal[:target_length]

    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=40
    )

    if mfcc.shape[1] < 173:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, 173 - mfcc.shape[1])),
            mode="constant"
        )
    else:
        mfcc = mfcc[:, :173]

    return mfcc[np.newaxis, ..., np.newaxis]



# Prediction Functions
def predict_voice(audio_file):

    try:

        # Check if audio is uploaded
        if audio_file is None:
            return "Please upload a voice recording."

        # Extract MFCC features
        features = extract_features(audio_file)

        # ===========================
        # Gender Prediction
        # ===========================
        gender_pred = gender_model.predict(features, verbose=0)

        gender_index = 1 if gender_pred[0][0] >= 0.5 else 0
        gender = gender_classes[gender_index]

        # Reject female voice
        if gender == "Female":
            return (
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "Prediction Result\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
                "👤 Gender           : Female\n\n"
                "❌ Please upload a male voice."
            )

        # ===========================
        # Age Prediction
        # ===========================
        age_pred = age_model.predict(features, verbose=0)

        age_index = np.argmax(age_pred)
        age = age_classes[age_index]

        # ===========================
        # Senior Citizen Check
        # ===========================
        if age in ["Sixties", "Seventies", "Eighties"]:

            emotion_pred = emotion_model.predict(features, verbose=0)

            emotion_index = np.argmax(emotion_pred)
            emotion = emotion_classes[emotion_index]

            return (
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                "Prediction Result\n"
                "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
                f"👤 Gender           : {gender}\n"
                f"🎂 Age              : {age}\n"
                f"🧓 Senior Citizen   : Yes\n"
                f"😊 Emotion          : {emotion}"
            )

        # Male but not senior citizen
        return (
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "Prediction Result\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            f"👤 Gender           : {gender}\n"
            f"🎂 Age              : {age}\n"
            f"🧓 Senior Citizen   : No"
        )

    except Exception as e:
        return (
            "An error occurred while processing the audio.\n\n"
            f"Error: {str(e)}"
        )



# Gradio Interface
demo = gr.Interface(
    fn=predict_voice,
    inputs=gr.Audio(
        type="filepath",
        label="🎤 Upload Voice Recording"
    ),
    outputs=gr.Textbox(
        label="📋 Prediction Result",
        lines=8
    ),
    title="🎙️ Age and Emotion Detection Through Voice",
    description="""
Upload a voice recording to analyze.

• Female voices are rejected.
• Male voices below 60 years show only the predicted age.
• Male voices aged 60 years or above show both age and emotion.
"""
)

if __name__ == "__main__":
    demo.launch(share=True)