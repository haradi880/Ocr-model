import os
import librosa
import numpy as np
import joblib
import pandas as pd

class SpeechEmotionRecognizer:
    def __init__(self, model_path, scaler_path):
        """Initialize the emotion recognizer with trained model and scaler"""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.emotion_map = {
            "euphoric": 0,
            "joyfully": 1, 
            "sad": 2,
            "surprised": 3
        }
        self.reverse_emotion_map = {v: k for k, v in self.emotion_map.items()}
    
    def extract_features(self, audio_path):
        """Extract features from audio file using the same method as training"""
        try:
            # Load audio with consistent parameters
            audio, sr = librosa.load(audio_path, sr=22050, duration=3.0)
            
            # Ensure consistent length
            target_length = sr * 3
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
            else:
                audio = audio[:target_length]
            
            features = []
            
            # Basic MFCC features
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=2048, hop_length=512)
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)
            features.extend(mfcc_mean)
            features.extend(mfcc_std)
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
            features.append(np.mean(spectral_centroid))
            features.append(np.std(spectral_centroid))
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            features.append(np.mean(spectral_rolloff))
            features.append(np.std(spectral_rolloff))
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)
            features.append(np.mean(zcr))
            features.append(np.std(zcr))
            
            # RMS energy
            rms = librosa.feature.rms(y=audio)
            features.append(np.mean(rms))
            features.append(np.std(rms))
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            features.extend(chroma_mean)
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            contrast_mean = np.mean(contrast, axis=1)
            features.extend(contrast_mean)
            
            return np.array(features)
        
        except Exception as e:
            print(f"Error processing audio file: {str(e)}")
            return None
    
    def predict_emotion(self, audio_path):
        """Predict emotion from audio file"""
        features = self.extract_features(audio_path)
        if features is None:
            return None, None
        
        # Scale features
        features_scaled = self.scaler.transform([features])
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        
        # Get emotion label and confidence scores
        predicted_emotion = self.reverse_emotion_map[prediction]
        confidence_scores = {
            self.reverse_emotion_map[i]: float(prob) 
            for i, prob in enumerate(probabilities)
        }
        
        return predicted_emotion, confidence_scores
    
    def batch_predict(self, audio_files):
        """Predict emotions for multiple audio files"""
        results = []
        for audio_file in audio_files:
            emotion, confidence = self.predict_emotion(audio_file)
            results.append({
                'file': audio_file,
                'predicted_emotion': emotion,
                'confidence': confidence
            })
        return results

# Usage Example
if __name__ == "__main__":
    # Initialize the recognizer
    recognizer = SpeechEmotionRecognizer(
        model_path=r'model/best_emotion_model.pkl',
        scaler_path=r'model/feature_scaler.pkl'
    )
    
    # Example: Predict emotion for a single file
    audio_file = r"test/sad.wav"
    
    if os.path.exists(audio_file):
        emotion, confidence = recognizer.predict_emotion(audio_file)
        
        print(f"Predicted Emotion: {emotion}")
        print("Confidence Scores:")
        for emotion_name, score in confidence.items():
            print(f"  {emotion_name}: {score:.4f}")
    else:
        print("Audio file not found. Please provide a valid path.")