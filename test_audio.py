"""
Speech Emotion Recognition System
Author: Your Name
Version: 1.0.0
Description: A machine learning system that detects emotions from speech audio files
"""

import os
import librosa
import numpy as np
import joblib
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import json

class SpeechEmotionRecognizer:
    """
    A machine learning model for recognizing emotions from speech audio files.
    Supports four emotions: euphoric, joyfully, sad, surprised.
    """
    
    # Class constants
    SUPPORTED_FORMATS = {'.wav', '.mp3', '.m4a', '.flac', '.aiff'}
    SAMPLE_RATE = 22050
    DURATION = 3.0
    
    def __init__(self, model_path: str, scaler_path: str):
        """
        Initialize the Speech Emotion Recognizer.
        
        Args:
            model_path (str): Path to the trained model file (.pkl)
            scaler_path (str): Path to the feature scaler file (.pkl)
            
        Raises:
            FileNotFoundError: If model or scaler files are not found
            Exception: If there's an error loading the model or scaler
        """
        try:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model file not found: {model_path}")
            if not os.path.exists(scaler_path):
                raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
            
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            
            # Emotion mapping
            self.emotion_map = {
                "euphoric": 0,
                "joyfully": 1, 
                "sad": 2,
                "surprised": 3
            }
            self.reverse_emotion_map = {v: k for k, v in self.emotion_map.items()}
            
            print("✅ Speech Emotion Recognizer initialized successfully!")
            print(f"   - Model: {os.path.basename(model_path)}")
            print(f"   - Supported emotions: {list(self.emotion_map.keys())}")
            
        except Exception as e:
            print(f"❌ Failed to initialize Speech Emotion Recognizer: {e}")
            raise
    
    def _validate_audio_file(self, audio_path: str) -> bool:
        """
        Validate if the audio file exists and is supported.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            bool: True if file is valid, False otherwise
        """
        if not os.path.exists(audio_path):
            print(f"❌ Audio file not found: {audio_path}")
            return False
        
        file_ext = Path(audio_path).suffix.lower()
        if file_ext not in self.SUPPORTED_FORMATS:
            print(f"❌ Unsupported audio format: {file_ext}")
            print(f"   Supported formats: {', '.join(self.SUPPORTED_FORMATS)}")
            return False
        
        return True
    
    def extract_features(self, audio_path: str) -> Optional[np.ndarray]:
        """
        Extract audio features from the given file.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            Optional[np.ndarray]: Extracted features array or None if error
        """
        if not self._validate_audio_file(audio_path):
            return None
        
        try:
            print(f"🎵 Processing: {os.path.basename(audio_path)}")
            
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=self.SAMPLE_RATE, duration=self.DURATION)
            
            # Ensure consistent length
            target_length = int(sr * self.DURATION)
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)), mode='constant')
            else:
                audio = audio[:target_length]
            
            features = []
            
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20, n_fft=2048, hop_length=512)
            features.extend(np.mean(mfcc, axis=1))   # MFCC means
            features.extend(np.std(mfcc, axis=1))    # MFCC standard deviations
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
            features.extend([np.mean(spectral_centroid), np.std(spectral_centroid)])
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)
            features.extend([np.mean(zcr), np.std(zcr)])
            
            # RMS energy
            rms = librosa.feature.rms(y=audio)
            features.extend([np.mean(rms), np.std(rms)])
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            features.extend(np.mean(chroma, axis=1))
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            features.extend(np.mean(contrast, axis=1))
            
            return np.array(features)
            
        except Exception as e:
            print(f"❌ Error processing audio file: {e}")
            return None
    
    def predict_emotion(self, audio_path: str) -> Tuple[Optional[str], Optional[Dict]]:
        """
        Predict emotion from an audio file.
        
        Args:
            audio_path (str): Path to the audio file
            
        Returns:
            Tuple[Optional[str], Optional[Dict]]: 
                - Predicted emotion label (or None if error)
                - Confidence scores for all emotions (or None if error)
        """
        features = self.extract_features(audio_path)
        if features is None:
            return None, None
        
        try:
            # Scale features and make prediction
            features_scaled = self.scaler.transform([features])
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Get emotion label and confidence scores
            predicted_emotion = self.reverse_emotion_map[prediction]
            confidence_scores = {
                self.reverse_emotion_map[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            }
            
            return predicted_emotion, confidence_scores
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            return None, None
    
    def batch_predict(self, audio_files: List[str]) -> List[Dict]:
        """
        Predict emotions for multiple audio files.
        
        Args:
            audio_files (List[str]): List of paths to audio files
            
        Returns:
            List[Dict]: List of prediction results for each file
        """
        results = []
        total_files = len(audio_files)
        
        print(f"🔍 Processing {total_files} audio file(s)...")
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"\n[{i}/{total_files}] Analyzing: {os.path.basename(audio_file)}")
            
            emotion, confidence = self.predict_emotion(audio_file)
            
            result = {
                'file': audio_file,
                'filename': os.path.basename(audio_file),
                'predicted_emotion': emotion,
                'confidence': confidence,
                'success': emotion is not None
            }
            results.append(result)
            
            if emotion:
                top_emotion = max(confidence.items(), key=lambda x: x[1])
                print(f"   🎭 Emotion: {emotion.upper()} ({top_emotion[1]:.1%} confidence)")
        
        return results
    
    def analyze_directory(self, directory_path: str) -> List[Dict]:
        """
        Analyze all supported audio files in a directory.
        
        Args:
            directory_path (str): Path to directory containing audio files
            
        Returns:
            List[Dict]: List of prediction results for each audio file
        """
        if not os.path.exists(directory_path):
            print(f"❌ Directory not found: {directory_path}")
            return []
        
        audio_files = []
        for file_path in Path(directory_path).iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                audio_files.append(str(file_path))
        
        if not audio_files:
            print(f"❌ No supported audio files found in: {directory_path}")
            return []
        
        print(f"📁 Found {len(audio_files)} audio file(s) in directory")
        return self.batch_predict(audio_files)


def print_detailed_results(results: List[Dict]):
    """Print formatted results from batch prediction."""
    print("\n" + "="*60)
    print("📊 PREDICTION RESULTS SUMMARY")
    print("="*60)
    
    successful_predictions = [r for r in results if r['success']]
    failed_predictions = [r for r in results if not r['success']]
    
    if successful_predictions:
        print(f"\n✅ Successfully analyzed {len(successful_predictions)} file(s):")
        for result in successful_predictions:
            emotion = result['predicted_emotion']
            confidence = result['confidence'][emotion]
            print(f"   📄 {result['filename']}")
            print(f"      🎭 {emotion.upper()} ({confidence:.1%} confidence)")
            
            # Show all confidence scores
            for emo, conf in sorted(result['confidence'].items(), key=lambda x: x[1], reverse=True):
                print(f"        {emo}: {conf:.1%}")
    
    if failed_predictions:
        print(f"\n❌ Failed to analyze {len(failed_predictions)} file(s):")
        for result in failed_predictions:
            print(f"   📄 {result['filename']}")


def save_results_to_json(results: List[Dict], output_path: str):
    """Save prediction results to JSON file."""
    try:
        # Convert numpy types to native Python types for JSON serialization
        serializable_results = []
        for result in results:
            serializable_result = {
                'file': result['file'],
                'filename': result['filename'],
                'predicted_emotion': result['predicted_emotion'],
                'success': result['success']
            }
            if result['confidence']:
                serializable_result['confidence'] = {
                    k: float(v) for k, v in result['confidence'].items()
                }
            serializable_results.append(serializable_result)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Results saved to: {output_path}")
        
    except Exception as e:
        print(f"❌ Error saving results to JSON: {e}")


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(
        description="Speech Emotion Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a single audio file
  python test_audio.py --audio test/sad.wav
  
  # Analyze multiple audio files
  python test_audio.py --audio file1.wav file2.wav
  
  # Analyze all audio files in a directory
  python test_audio.py --directory test_audio_files
  
  # Save results to JSON file
  python test_audio.py --audio test/sad.wav --output results.json
        """
    )
    
    parser.add_argument(
        '--audio', 
        nargs='+',
        help='Path to one or more audio files to analyze'
    )
    
    parser.add_argument(
        '--directory',
        help='Path to directory containing audio files to analyze'
    )
    
    parser.add_argument(
        '--output',
        help='Path to save results as JSON file'
    )
    
    parser.add_argument(
        '--model',
        default=r'model/best_emotion_model.pkl',
        help='Path to the trained model file (default: model/best_emotion_model.pkl)'
    )
    
    parser.add_argument(
        '--scaler',
        default=r'model/feature_scaler.pkl',
        help='Path to the feature scaler file (default: model/feature_scaler.pkl)'
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.audio and not args.directory:
        parser.print_help()
        print("\n❌ Please provide either --audio or --directory argument")
        sys.exit(1)
    
    try:
        # Initialize recognizer
        recognizer = SpeechEmotionRecognizer(args.model, args.scaler)
        
        results = []
        
        # Process single/multiple audio files
        if args.audio:
            results.extend(recognizer.batch_predict(args.audio))
        
        # Process directory
        if args.directory:
            results.extend(recognizer.analyze_directory(args.directory))
        
        # Print results
        print_detailed_results(results)
        
        # Save results if requested
        if args.output:
            save_results_to_json(results, args.output)
        
        # Print summary
        successful = len([r for r in results if r['success']])
        total = len(results)
        print(f"\n🎉 Analysis complete: {successful}/{total} files successfully processed")
        
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # If no command-line arguments, run with default test file
    if len(sys.argv) == 1:
        print("🚀 Speech Emotion Recognition System")
        print("="*50)
        
        # Default test
        test_audio = r"test/sad.wav"
        model_path = r"model/best_emotion_model.pkl"
        scaler_path = r"model/feature_scaler.pkl"
        
        if os.path.exists(test_audio) and os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                recognizer = SpeechEmotionRecognizer(model_path, scaler_path)
                emotion, confidence = recognizer.predict_emotion(test_audio)
                
                if emotion:
                    print(f"\n🎵 File: {os.path.basename(test_audio)}")
                    print(f"🎭 Predicted Emotion: {emotion.upper()}")
                    print("\n📊 Confidence Scores:")
                    for emotion_name, score in sorted(confidence.items(), key=lambda x: x[1], reverse=True):
                        print(f"   {emotion_name:<10} {score:>6.1%} {'⭐' if score == max(confidence.values()) else ''}")
                else:
                    print("❌ Could not analyze the audio file.")
                    
            except Exception as e:
                print(f"❌ Error: {e}")
        else:
            print("❌ Required files not found. Please check paths.")
            print(f"   Test audio: {test_audio}")
            print(f"   Model: {model_path}")
            print(f"   Scaler: {scaler_path}")
            
        print(f"\n💡 Tip: Run 'python {sys.argv[0]} --help' for more options")
    else:
        main()