#!/usr/bin/env python3
"""
Language detection using librosa for audio loading (FFmpeg-free approach)
"""

import os
import sys
from pathlib import Path
import numpy as np

def test_with_librosa():
    """Test using librosa for audio loading instead of FFmpeg"""
    
    # Allow overriding via CLI: python librosa_test.py path/to/audio
    audio_file = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\HP\Downloads\12443X0.ep 1.mp3"
    
    print("=" * 60)
    print("MMS Language Detection - Librosa Approach")
    print("=" * 60)
    print(f"Audio file: {audio_file}")
    
    if not Path(audio_file).exists():
        print("ERROR: Audio file not found!")
        return
    
    try:
        print("\nStep 1: Installing/importing required libraries...")
        
        # Import required libraries
        from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
        import torch
        import librosa
        
        print("Libraries imported successfully!")
        
        # Load audio using librosa
        print("\nStep 2: Loading audio with librosa...")
        audio, sr = librosa.load(audio_file, sr=16000, mono=True)
        print(f"Audio loaded: {len(audio)} samples at {sr} Hz")
        print(f"Duration: {len(audio) / sr:.1f} seconds")
        
        # Load model and feature extractor
        print("\nStep 3: Loading MMS language identification model...")
        model_name = "facebook/mms-lid-126"
        
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully on {device}!")
        
        # Process audio
        print("\nStep 4: Processing audio for language detection...")
        
        # Ensure audio is the right length (pad or truncate if needed)
        target_length = 16000 * 10  # 10 seconds max
        if len(audio) > target_length:
            audio = audio[:target_length]
        elif len(audio) < 16000:  # At least 1 second
            audio = np.pad(audio, (0, 16000 - len(audio)), mode='constant')
        
        # Extract features
        inputs = feature_extractor(
            audio, 
            sampling_rate=16000, 
            return_tensors="pt", 
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get predictions
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        predicted_class_ids = torch.argsort(probabilities, dim=-1, descending=True)
        
        print("\n" + "=" * 60)
        print("LANGUAGE DETECTION RESULTS")
        print("=" * 60)
        
        # Language mapping (ISO 639-3 codes to language names)
        language_names = {
            'urd': 'Urdu', 'pus': 'Pashto', 'pan': 'Punjabi', 'snd': 'Sindhi',
            'fas': 'Persian/Farsi', 'ara': 'Arabic', 'eng': 'English', 'hin': 'Hindi',
            'ben': 'Bengali', 'tam': 'Tamil', 'tel': 'Telugu', 'mar': 'Marathi',
            'guj': 'Gujarati', 'kan': 'Kannada', 'mal': 'Malayalam', 'spa': 'Spanish',
            'fra': 'French', 'deu': 'German', 'ita': 'Italian', 'por': 'Portuguese',
            'rus': 'Russian', 'zho': 'Chinese', 'jpn': 'Japanese', 'kor': 'Korean',
            'nld': 'Dutch', 'swe': 'Swedish', 'nor': 'Norwegian', 'dan': 'Danish',
            'fin': 'Finnish', 'pol': 'Polish', 'ces': 'Czech', 'slk': 'Slovak',
            'hun': 'Hungarian', 'ron': 'Romanian', 'bul': 'Bulgarian', 'hrv': 'Croatian',
            'srp': 'Serbian', 'slv': 'Slovenian', 'est': 'Estonian', 'lav': 'Latvian',
            'lit': 'Lithuanian', 'ell': 'Greek', 'tur': 'Turkish', 'heb': 'Hebrew',
            'tha': 'Thai', 'vie': 'Vietnamese', 'ind': 'Indonesian', 'msa': 'Malay',
            'tgl': 'Tagalog', 'swh': 'Swahili', 'amh': 'Amharic', 'som': 'Somali'
        }
        
        # Get language labels (this might need adjustment based on actual model config)
        try:
            # Try to get labels from model config
            id2label = model.config.id2label
            labels = [id2label.get(i, f"lang_{i}") for i in range(len(id2label))]
        except:
            # Fallback: create generic labels
            labels = [f"lang_{i}" for i in range(logits.shape[-1])]
        
        print(f"{'Rank':<6} {'Language':<20} {'Code':<6} {'Confidence':<12}")
        print("-" * 44)
        
        # Show top 5 predictions
        for i in range(min(5, len(labels))):
            class_id = predicted_class_ids[0][i].item()
            confidence = probabilities[0][class_id].item()
            
            if class_id < len(labels):
                lang_code = labels[class_id]
                lang_name = language_names.get(lang_code, lang_code.upper())
            else:
                lang_code = f"id_{class_id}"
                lang_name = f"Language {class_id}"
            
            print(f"{i+1:<6} {lang_name:<20} {lang_code:<6} {confidence:.2%}")
        
        # Primary result
        primary_id = predicted_class_ids[0][0].item()
        primary_confidence = probabilities[0][primary_id].item()
        
        if primary_id < len(labels):
            primary_code = labels[primary_id]
            primary_name = language_names.get(primary_code, primary_code.upper())
        else:
            primary_code = f"id_{primary_id}"
            primary_name = f"Language {primary_id}"
        
        print("\n" + "=" * 60)
        print(f"PRIMARY LANGUAGE: {primary_name}")
        print(f"CONFIDENCE: {primary_confidence:.1%}")
        print("=" * 60)
        
        return {
            'primary_language': primary_name,
            'primary_code': primary_code,
            'confidence': primary_confidence,
            'all_predictions': [(labels[predicted_class_ids[0][i].item()], 
                               probabilities[0][predicted_class_ids[0][i].item()].item()) 
                              for i in range(min(5, len(labels)))]
        }
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        
        # Fallback: Just analyze audio properties
        try:
            print("\nFalling back to basic audio analysis...")
            import librosa
            audio, sr = librosa.load(audio_file, sr=None)
            duration = len(audio) / sr
            print(f"Audio loaded successfully:")
            print(f"- Duration: {duration:.1f} seconds")
            print(f"- Sample rate: {sr} Hz")
            print(f"- Channels: Mono")
            print("\nThe audio file is valid but model loading failed.")
            print("This might be due to model compatibility issues.")
            
        except Exception as e2:
            print(f"Even basic audio loading failed: {e2}")
        
        return None

if __name__ == "__main__":
    result = test_with_librosa()
    if result:
        print(f"\nFINAL RESULT: The audio is in {result['primary_language']} with {result['confidence']:.1%} confidence")
