#!/usr/bin/env python3
"""
Simple test script for MMS Language Detection (Windows compatible)
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from transformers import Wav2Vec2ForCTC, AutoProcessor
import torch
import librosa
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

def detect_language_simple(audio_path, top_k=5):
    """Simple language detection without emojis"""
    
    print("Initializing MMS Language Detector...")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    try:
        # Load model
        print("Loading processor...")
        processor = AutoProcessor.from_pretrained("facebook/mms-lid-126")
        
        print("Loading model...")
        model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-lid-126")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        
        print("Model loaded successfully!")
        
        # Load audio
        print(f"Processing audio: {Path(audio_path).name}")
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        
        # Normalize audio
        if audio.max() > 0:
            audio = audio / audio.max() * 0.95
        
        # Process through model
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        # Get predictions
        probabilities = torch.softmax(logits, dim=-1)
        mean_probs = probabilities.mean(dim=1).squeeze(0)
        top_probs, top_indices = torch.topk(mean_probs, k=min(top_k, len(mean_probs)))
        
        # Language mapping
        language_names = {
            'urd': 'Urdu', 'pus': 'Pashto', 'pan': 'Punjabi', 'snd': 'Sindhi',
            'fas': 'Persian/Farsi', 'ara': 'Arabic', 'eng': 'English', 'hin': 'Hindi',
            'ben': 'Bengali', 'tam': 'Tamil', 'tel': 'Telugu', 'mar': 'Marathi',
            'guj': 'Gujarati', 'kan': 'Kannada', 'mal': 'Malayalam', 'spa': 'Spanish',
            'fra': 'French', 'deu': 'German', 'ita': 'Italian', 'por': 'Portuguese',
            'rus': 'Russian', 'zho': 'Chinese', 'jpn': 'Japanese', 'kor': 'Korean'
        }
        
        print(f"\nLanguage Detection Results:")
        print(f"{'Rank':<6} {'Language':<20} {'Code':<6} {'Confidence':<12}")
        print("-" * 44)
        
        results = []
        for i, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
            lang_code = processor.tokenizer.decode([idx.item()]).strip()
            confidence = prob.item()
            lang_name = language_names.get(lang_code, lang_code.upper())
            
            print(f"{i:<6} {lang_name:<20} {lang_code:<6} {confidence:.2%}")
            results.append((lang_code, confidence, lang_name))
        
        primary_lang_code, primary_confidence, primary_lang_name = results[0]
        print(f"\nPrimary Language: {primary_lang_name} ({primary_confidence:.1%})")
        
        return results
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        detect_language_simple(audio_file)
    else:
        # Default test file
        audio_file = r"C:\Users\HP\Downloads\12443X0.ep 1.mp3"
        detect_language_simple(audio_file)
