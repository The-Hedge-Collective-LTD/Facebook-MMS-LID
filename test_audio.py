#!/usr/bin/env python3
"""
Test script for your audio file - Windows compatible
"""

import os
import sys
from pathlib import Path

# Set UTF-8 encoding
os.environ['PYTHONIOENCODING'] = 'utf-8'

def test_audio_file():
    """Test the specific audio file"""
    
    audio_file = r"C:\Users\HP\Downloads\12443X0.ep 1.mp3"
    
    print("=" * 60)
    print("MMS Language Detection Test")
    print("=" * 60)
    print(f"Audio file: {audio_file}")
    
    # Check if file exists
    if not Path(audio_file).exists():
        print("ERROR: Audio file not found!")
        return
    
    print(f"File size: {Path(audio_file).stat().st_size / (1024*1024):.1f} MB")
    
    try:
        # Import required libraries
        print("\nStep 1: Importing libraries...")
        from transformers import Wav2Vec2ForCTC, AutoProcessor
        import torch
        import librosa
        import warnings
        warnings.filterwarnings("ignore")
        
        print("Libraries imported successfully!")
        
        # Check device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Load model
        print("\nStep 2: Loading MMS model...")
        print("This may take a few minutes on first run (downloading ~1GB model)...")
        
        processor = AutoProcessor.from_pretrained("facebook/mms-lid-126")
        model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-lid-126")
        model.to(device)
        model.eval()
        
        print("Model loaded successfully!")
        
        # Load and process audio
        print(f"\nStep 3: Loading audio file...")
        audio, sr = librosa.load(audio_file, sr=16000, mono=True)
        print(f"Audio loaded: {len(audio)/16000:.1f} seconds, {sr} Hz")
        
        # Normalize audio
        if audio.max() > 0:
            audio = audio / audio.max() * 0.95
        
        # Process through model
        print("\nStep 4: Running language detection...")
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get top 5 predictions
        probabilities = torch.softmax(logits, dim=-1)
        mean_probs = probabilities.mean(dim=1).squeeze(0)
        top_probs, top_indices = torch.topk(mean_probs, k=5)
        
        # Language mapping
        language_names = {
            'urd': 'Urdu', 'pus': 'Pashto', 'pan': 'Punjabi', 'snd': 'Sindhi',
            'fas': 'Persian/Farsi', 'ara': 'Arabic', 'eng': 'English', 'hin': 'Hindi',
            'ben': 'Bengali', 'tam': 'Tamil', 'tel': 'Telugu', 'mar': 'Marathi',
            'guj': 'Gujarati', 'kan': 'Kannada', 'mal': 'Malayalam', 'spa': 'Spanish',
            'fra': 'French', 'deu': 'German', 'ita': 'Italian', 'por': 'Portuguese',
            'rus': 'Russian', 'zho': 'Chinese', 'jpn': 'Japanese', 'kor': 'Korean',
            'tha': 'Thai', 'vie': 'Vietnamese', 'ind': 'Indonesian'
        }
        
        print("\n" + "=" * 60)
        print("LANGUAGE DETECTION RESULTS")
        print("=" * 60)
        print(f"{'Rank':<6} {'Language':<20} {'Code':<6} {'Confidence':<12}")
        print("-" * 44)
        
        results = []
        for i, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            lang_code = processor.tokenizer.decode([idx.item()]).strip()
            confidence = prob.item()
            lang_name = language_names.get(lang_code, lang_code.upper())
            
            print(f"{i:<6} {lang_name:<20} {lang_code:<6} {confidence:.2%}")
            results.append((lang_code, confidence, lang_name))
        
        # Show primary result
        primary_lang_code, primary_confidence, primary_lang_name = results[0]
        print("\n" + "=" * 60)
        print(f"PRIMARY LANGUAGE DETECTED: {primary_lang_name}")
        print(f"CONFIDENCE: {primary_confidence:.1%}")
        print("=" * 60)
        
        # Save results
        import json
        result_data = {
            "audio_file": audio_file,
            "primary_language": primary_lang_code,
            "primary_language_name": primary_lang_name,
            "confidence": primary_confidence,
            "all_predictions": [(code, conf, name) for code, conf, name in results],
            "audio_duration_seconds": len(audio) / 16000
        }
        
        with open("detection_result.json", "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nResults saved to: detection_result.json")
        
        return results
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_audio_file()
