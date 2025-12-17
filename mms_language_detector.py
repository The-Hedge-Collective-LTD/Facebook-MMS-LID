"""
Facebook MMS Language Detection using HuggingFace Transformers
Supports 126 languages including Urdu, Pashto, Punjabi, etc.

Author: AI Assistant
Date: December 2025
"""

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
import torch
import librosa
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import json
import warnings
import logging

# Suppress some warnings for cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("transformers").setLevel(logging.WARNING)


class MMSLanguageDetector:
    """
    Facebook MMS Language Detection using HuggingFace Transformers
    
    This class provides an easy-to-use interface for detecting spoken languages
    in audio files using Facebook's Massively Multilingual Speech (MMS) model.
    
    Supports 126 languages including:
    - Urdu (urd)
    - Pashto (pus) 
    - Punjabi (pan)
    - Sindhi (snd)
    - Persian (fas)
    - Arabic (ara)
    - English (eng)
    - Hindi (hin)
    - And many more...
    """
    
    def __init__(self, model_name: str = "facebook/mms-lid-126", device: Optional[str] = None):
        """
        Initialize MMS language detector
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda', 'cpu', or None (auto-detect)
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"🚀 Initializing MMS Language Detector...")
        print(f"📱 Device: {self.device}")
        print(f"🤖 Model: {model_name}")
        
        try:
            # Load feature extractor and model (audio classification)
            print("📥 Loading feature extractor...")
            self.processor = AutoFeatureExtractor.from_pretrained(model_name)
            
            print("📥 Loading model...")
            self.model = AutoModelForAudioClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            
            print("✅ Model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def preprocess_audio(self, audio_path: str, target_sr: int = 16000) -> torch.Tensor:
        """
        Load and preprocess audio file
        
        Args:
            audio_path: Path to audio file
            target_sr: Target sample rate (16kHz recommended for MMS)
            
        Returns:
            Preprocessed audio tensor
        """
        try:
            # Load audio with librosa
            audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
            
            # Basic validation
            if len(audio) == 0:
                raise ValueError(f"Audio file {audio_path} is empty")
            
            # Normalize audio to prevent clipping
            if audio.max() > 0:
                audio = audio / audio.max() * 0.95
            
            return audio
            
        except Exception as e:
            raise ValueError(f"Error processing audio file {audio_path}: {e}")
    
    def detect_language(
        self, 
        audio_path: str, 
        top_k: int = 5,
        chunk_duration: Optional[float] = None
    ) -> List[Tuple[str, float]]:
        """
        Detect language from audio file
        
        Args:
            audio_path: Path to audio file
            top_k: Number of top predictions to return
            chunk_duration: If specified, process audio in chunks of this duration (seconds)
            
        Returns:
            List of (language_code, confidence) tuples sorted by confidence
        """
        try:
            # Load and preprocess audio
            audio = self.preprocess_audio(audio_path)
            
            # Handle long audio files by chunking
            if chunk_duration and len(audio) > chunk_duration * 16000:
                return self._detect_language_chunked(audio, top_k, chunk_duration)
            
            # Process audio through the model
            inputs = self.processor(
                audio, 
                sampling_rate=16000, 
                return_tensors="pt",
                padding=True
            )
            
            # Move inputs to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            
            # Get language probabilities
            # Average over time dimension for sequence-level prediction
            probabilities = torch.softmax(logits, dim=-1).squeeze(0)
            top_probs, top_indices = torch.topk(probabilities, k=min(top_k, probabilities.shape[-1]))
            
            # Decode language codes using id2label mapping
            id2label = self.model.config.id2label
            results = []
            for prob, idx in zip(top_probs, top_indices):
                lang_code = id2label.get(idx.item(), str(idx.item()))
                confidence = prob.item()
                results.append((lang_code, confidence))
            
            return results
            
        except Exception as e:
            raise RuntimeError(f"Error detecting language for {audio_path}: {e}")
    
    def _detect_language_chunked(
        self, 
        audio: torch.Tensor, 
        top_k: int, 
        chunk_duration: float
    ) -> List[Tuple[str, float]]:
        """
        Process long audio files in chunks and aggregate results
        
        Args:
            audio: Audio tensor
            top_k: Number of top predictions
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            Aggregated language predictions
        """
        chunk_samples = int(chunk_duration * 16000)
        chunks = []
        
        # Split audio into chunks
        for i in range(0, len(audio), chunk_samples):
            chunk = audio[i:i + chunk_samples]
            if len(chunk) > 8000:  # Minimum chunk size (0.5 seconds)
                chunks.append(chunk)
        
        # Process each chunk
        all_predictions = {}
        
        for chunk in chunks:
            inputs = self.processor(
                chunk, 
                sampling_rate=16000, 
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            
            probabilities = torch.softmax(logits, dim=-1).squeeze(0)
            
            # Get top predictions for this chunk
            chunk_top_probs, chunk_top_indices = torch.topk(probabilities, k=top_k)
            
            id2label = self.model.config.id2label
            for prob, idx in zip(chunk_top_probs, chunk_top_indices):
                lang_code = id2label.get(idx.item(), str(idx.item()))
                confidence = prob.item()
                
                if lang_code in all_predictions:
                    all_predictions[lang_code].append(confidence)
                else:
                    all_predictions[lang_code] = [confidence]
        
        # Aggregate predictions (average confidence across chunks)
        final_predictions = []
        for lang_code, confidences in all_predictions.items():
            avg_confidence = sum(confidences) / len(confidences)
            final_predictions.append((lang_code, avg_confidence))
        
        # Sort by confidence and return top-k
        final_predictions.sort(key=lambda x: x[1], reverse=True)
        return final_predictions[:top_k]
    
    def detect_batch(
        self, 
        audio_paths: List[str], 
        top_k: int = 3,
        chunk_duration: Optional[float] = None
    ) -> Dict[str, Dict]:
        """
        Detect language for multiple audio files
        
        Args:
            audio_paths: List of audio file paths
            top_k: Number of top predictions per file
            chunk_duration: Optional chunking for long files
            
        Returns:
            Dictionary mapping file paths to detection results
        """
        results = {}
        total_files = len(audio_paths)
        
        print(f"🎵 Processing {total_files} audio files...")
        
        for i, audio_path in enumerate(audio_paths, 1):
            try:
                print(f"📁 [{i}/{total_files}] Processing: {Path(audio_path).name}")
                
                predictions = self.detect_language(
                    audio_path, 
                    top_k=top_k, 
                    chunk_duration=chunk_duration
                )
                
                results[audio_path] = {
                    'primary_language': predictions[0][0],
                    'confidence': predictions[0][1],
                    'all_predictions': predictions,
                    'status': 'success',
                    'file_name': Path(audio_path).name
                }
                
                # Print result
                primary_lang, confidence = predictions[0]
                print(f"   🗣️  {primary_lang} ({confidence:.1%})")
                
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
                results[audio_path] = {
                    'error': str(e),
                    'status': 'failed',
                    'file_name': Path(audio_path).name
                }
        
        return results
    
    def save_results(self, results: Dict, output_path: str, pretty: bool = True):
        """
        Save detection results to JSON file
        
        Args:
            results: Detection results dictionary
            output_path: Output file path
            pretty: Whether to format JSON nicely
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                if pretty:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                else:
                    json.dump(results, f, ensure_ascii=False)
            
            print(f"💾 Results saved to: {output_path}")
            
        except Exception as e:
            print(f"❌ Error saving results: {e}")
    
    def get_supported_languages(self) -> List[str]:
        """
        Get list of supported language codes
        
        Returns:
            List of 3-letter language codes
        """
        # This is a simplified version - the actual model supports 126 languages
        common_languages = [
            'urd', 'pus', 'pan', 'snd', 'fas', 'ara', 'eng', 'hin', 'ben',
            'tam', 'tel', 'mar', 'guj', 'kan', 'mal', 'spa', 'fra', 'deu',
            'ita', 'por', 'rus', 'zho', 'jpn', 'kor', 'tha', 'vie', 'ind'
        ]
        return common_languages


# Language code mapping for better readability
LANGUAGE_NAMES = {
    'urd': 'Urdu',
    'pus': 'Pashto', 
    'pan': 'Punjabi',
    'pnb': 'Western Punjabi',
    'snd': 'Sindhi',
    'fas': 'Persian/Farsi',
    'ara': 'Arabic',
    'eng': 'English',
    'hin': 'Hindi',
    'ben': 'Bengali',
    'tam': 'Tamil',
    'tel': 'Telugu',
    'mar': 'Marathi',
    'guj': 'Gujarati',
    'kan': 'Kannada',
    'mal': 'Malayalam',
    'spa': 'Spanish',
    'fra': 'French',
    'deu': 'German',
    'ita': 'Italian',
    'por': 'Portuguese',
    'rus': 'Russian',
    'zho': 'Chinese',
    'jpn': 'Japanese',
    'kor': 'Korean',
    'tha': 'Thai',
    'vie': 'Vietnamese',
    'ind': 'Indonesian'
}


def get_language_name(code: str) -> str:
    """
    Convert 3-letter language code to readable name
    
    Args:
        code: 3-letter language code
        
    Returns:
        Human-readable language name
    """
    return LANGUAGE_NAMES.get(code.lower(), code.upper())


def quick_detect(audio_path: str, top_k: int = 3, show_details: bool = True) -> Tuple[str, float]:
    """
    Quick language detection for a single file
    
    Args:
        audio_path: Path to audio file
        top_k: Number of predictions to show
        show_details: Whether to print detailed results
        
    Returns:
        (primary_language_code, confidence)
    """
    detector = MMSLanguageDetector()
    predictions = detector.detect_language(audio_path, top_k=top_k)
    
    if show_details:
        print(f"\n🎵 Audio: {Path(audio_path).name}")
        print("🏆 Top language predictions:")
        for i, (lang, conf) in enumerate(predictions, 1):
            lang_name = get_language_name(lang)
            print(f"   {i}. {lang_name} ({lang}): {conf:.2%}")
    
    return predictions[0]


if __name__ == "__main__":
    # Example usage when run directly
    import sys
    
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        if Path(audio_file).exists():
            primary_lang, confidence = quick_detect(audio_file)
            print(f"\n🎯 Primary language: {get_language_name(primary_lang)} ({confidence:.1%})")
        else:
            print(f"❌ Audio file not found: {audio_file}")
    else:
        print("Usage: python mms_language_detector.py <audio_file>")
        print("Example: python mms_language_detector.py sample.wav")

