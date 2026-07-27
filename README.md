# 🎙️ Age and Emotion Detection Through Voice

An AI-powered voice analysis system that predicts **gender**, **age group**, and **emotion** from a voice recording using Deep Learning. The system follows a sequential prediction pipeline and only performs emotion detection for senior citizens (60+ years).

---

## 📌 Project Overview

This project analyzes a person's voice and performs the following tasks:

- Detects whether the speaker is **Male** or **Female**.
- Rejects female voices with the message:
  > **"Please upload a male voice."**
- Predicts the speaker's age group for male voices.
- If the speaker belongs to the **Sixties, Seventies, or Eighties** age groups, the system identifies the speaker as a **Senior Citizen** and predicts the emotion.
- If the speaker is below 60 years of age, only the predicted age group is displayed.

---

## 🚀 Features

- ✅ Gender Detection
- ✅ Age Group Classification
- ✅ Senior Citizen Identification
- ✅ Emotion Detection for Senior Citizens
- ✅ User-Friendly Gradio Interface
- ✅ Deep Learning Models using TensorFlow/Keras
- ✅ MFCC Feature Extraction using Librosa

---

## 🧠 Workflow

```text
Voice Input
      │
      ▼
Gender Detection
      │
      ├── Female
      │      │
      │      ▼
      │  "Please upload a male voice."
      │
      ▼
Male Voice
      │
      ▼
Age Group Detection
      │
      ├── Below 60
      │      │
      │      ▼
      │  Display Age
      │
      ▼
Senior Citizen (60+)
      │
      ▼
Emotion Detection
      │
      ▼
Display Gender + Age + Emotion
```

---

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Gradio
- Scikit-learn

---

## 📂 Datasets Used

### 1. Mozilla Common Voice
Used for:

- Gender Classification
- Age Group Classification

Age Classes:

- Teens
- Twenties
- Thirties
- Fourties
- Fifties
- Sixties
- Seventies
- Eighties

---

### 2. RAVDESS Dataset

Used for Emotion Detection.

Emotion Classes:

- Angry
- Calm
- Disgust
- Fearful
- Happy
- Neutral
- Sad
- Surprised

---

## 🧠 Deep Learning Models

### Gender Model

- CNN Architecture
- Binary Classification
- Sigmoid Activation
- Output:
  - Female
  - Male

---

### Age Model

- CNN Architecture
- Softmax Output Layer
- 8 Age Categories

---

### Emotion Model

- CNN Architecture
- Softmax Output Layer
- 8 Emotion Classes

---

## 🎵 Audio Preprocessing

The uploaded audio undergoes the following preprocessing steps:

- Load audio at **22050 Hz**
- Normalize audio length to **4 seconds**
- Extract **40 MFCC features**
- Pad/Trim MFCC to **173 frames**
- Feed features into trained CNN models

---

## 📸 Application Screenshots

### Female Voice Detection

<img width="1638" height="793" alt="female_output" src="https://github.com/user-attachments/assets/8ab1f6e8-9b81-4704-b83e-2e565f834c30" />


---

### Male Voice Prediction

<img width="1627" height="775" alt="male_output" src="https://github.com/user-attachments/assets/4eb029e5-c341-4b5a-89fc-9c22d7781b85" />


---

### Senior Citizen Emotion Detection

<img width="1632" height="786" alt="senior_output" src="https://github.com/user-attachments/assets/a842f2e5-a379-442a-abdf-482f0f2f435d" />


---

## 📁 Project Structure

```text
Age-and-Emotion-Detection-Through-Voice/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── models/
│   ├── Gender_Model.keras
│   ├── Age_Model.keras
│   └── Emotion_Model.keras
│
├── notebooks/
│   ├── Gender_Model.ipynb
│   ├── Age_Model.ipynb
│   └── Emotion_Model.ipynb
│
├── sample_audio/
│
└── screenshots/
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Age-and-Emotion-Detection-Through-Voice.git
```

Move into the project folder:

```bash
cd Age-and-Emotion-Detection-Through-Voice
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

---

## 💻 Usage

1. Launch the application.
2. Upload a voice recording.
3. The system predicts:

- Gender
- Age Group

4. If the speaker is a Senior Citizen (60+):

- Emotion is also predicted.

5. Female voices are rejected automatically.

---

## 📊 Model Pipeline

```text
Voice
   │
   ▼
MFCC Feature Extraction
   │
   ▼
Gender Model
   │
   ├── Female → Reject
   │
   ▼
Age Model
   │
   ├── Below 60 → Display Age
   │
   ▼
Emotion Model
   │
   ▼
Display Emotion
```

---

## 🔮 Future Improvements

- Improve model accuracy using larger datasets.
- Predict exact age instead of age groups.
- Support real-time microphone input.
- Deploy the application on Hugging Face Spaces or Streamlit Cloud.
- Add confidence scores for each prediction.

---

## 👩‍💻 Author

**Nancy Singh**

B.Tech in Computer Science and Engineering (AI & ML)

Interested in Artificial Intelligence, Machine Learning, Deep Learning, and Computer Vision.

---

## 📜 License

This project is intended for educational and research purposes.
