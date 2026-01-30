![Features](img/image.png)

# 🎭 Speech Emotion Recognition (SER) System

Created with ❤️ by **Aditya (Haradi Bots)**

---

## 🌟 Introduction

In today’s data-driven world, **detecting emotions** is a powerful tool for personalization and marketing strategy. By understanding a user's emotional state through their voice, AI can adapt in real-time to provide a safer and more empathetic experience.

### Potential Applications:

* **Customer Support:** Automatically playing calming music or routing to a specialist when a caller sounds frustrated.
* **Smart Mobility:** Smart cars that detect anger or fear and adjust speed or safety protocols to prevent accidents.
* **Mental Health:** Monitoring emotional trends over time to assist in wellness tracking.

---

## 📊 Data & Methodology

This system was trained using over **2,000 audio files** in `.wav` format, sourced from prestigious datasets:

1. **RAVDESS:** Emotional speech and song dataset.
2. **SAVEE:** Multimodal British English emotional speech dataset.

### Feature Extraction

The system analyzes audio by extracting complex mathematical features:

* **MFCCs (Mel-frequency cepstral coefficients):** Capturing the "texture" of the voice.
* **Chroma Features:** Relating to the pitch and harmonic content.
* **Spectral Centroid & Contrast:** Identifying the "brightness" and "rhythm" of the sound.
* **ZCR & RMS:** Measuring the energy and speed of the speech.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python installed, then install the required dependencies:

```bash
pip install librosa numpy joblib soundfile

```

### File Structure

```text
.
├── model/
│   ├── best_emotion_model.pkl   # The trained ML model
│   └── feature_scaler.pkl        # The saved feature scaler
├── test/
│   └── sad.wav                   # Sample test file
├── test_audio.py                 # Main execution script
└── README.md

```

---

## 🛠 Usage

You can use the system via the Command Line Interface (CLI) for single files, multiple files, or entire directories.

### 1. Single File Analysis

```bash
python test_audio.py --audio test/sad.wav

```

### 2. Batch Processing (Directory)

```bash
python test_audio.py --directory ./my_audio_folder

```

### 3. Save Results to JSON

```bash
python test_audio.py --audio test/joy.wav --output results.json

```

### Supported Emotions

The current version (v1.0.0) is optimized for:

* ✨ **Euphoric**
* 😊 **Joyful**
* 😢 **Sad**
* 😲 **Surprised**

---

## 📈 Technical Details

| Component | Specification |
| --- | --- |
| **Model Type** | Scikit-Learn (Joblib Serialized) |
| **Audio Sample Rate** | 22050 Hz |
| **Input Duration** | 3.0 Seconds (Padded/Cropped automatically) |
| **Feature Vector** | MFCC, Spectral, Chroma, Contrast, RMS, ZCR |

---

## 👤 Author: Aditya (Haradi Bots)

Let's connect! I'm passionate about AI, Robotics, and Sentiment Analysis.

* **LinkedIn:** [ADITYA .](https://www.google.com/search?q=https://www.linkedin.com/in/aditya-h-b-4a57a5223/)
* **Instagram:** [@haradibots](https://www.instagram.com/haradibots/)
* **Kaggle:** [Haradi Bots | Kaggle](https://www.google.com/search?q=https://www.kaggle.com/adityahb)

---

> **Note:** This project is part of a mission to make AI more human-centric. Feel free to fork, contribute, or reach out for collaboration!

