#!/usr/bin/env python3
"""
Transcription using Facebook MMS-1B (facebook/mms-1b-all)

This script uses the MMS ASR model to transcribe speech to text
for 1000+ languages, including Balochi and Dari/Hazaragi.

Docs: see Hugging Face model card for facebook/mms-1b-all.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch
import librosa
from transformers import Wav2Vec2ForCTC, AutoProcessor


# Helpful mapping for your common languages
LANG_ALIAS = {
    # Balochi variants -> MMS uses script-specific codes; default to Arabic script
    "balochi": "bcc-script_arabic",
    "balochi_southern": "bcc-script_arabic",
    "balochi_western": "bgn",
    "balochi_eastern": "bgp",
    "bcc": "bcc-script_arabic",
    "bcc_arabic": "bcc-script_arabic",
    "bcc_latin": "bcc-script_latin",
    "bcc-script_arabic": "bcc-script_arabic",
    "bcc-script_latin": "bcc-script_latin",
    "bgn": "bgn",
    "bgp": "bgp",
    # Dari / Persian variants
    "dari": "fas",
    "persian": "fas",
    "farsi": "fas",
    "hazara": "haz",
    "hazaragi": "haz",
    "fas": "fas",
    "prs": "prs",
    "haz": "haz",
    # Urdu (with script variants)
    "urdu": "urd-script_arabic",
    "urd": "urd-script_arabic",
    "urdu_arabic": "urd-script_arabic",
    "urdu_devanagari": "urd-script_devanagari", 
    "urdu_latin": "urd-script_latin",
}


def normalize_lang_code(lang: str) -> str:
    """
    Normalize human language name or code to MMS language code.
    """
    key = lang.strip().lower()
    return LANG_ALIAS.get(key, key)


class MMSTranscriber:
    """
    Wrapper around facebook/mms-1b-all for transcription.
    """

    def __init__(
        self,
        model_name: str = "facebook/mms-1b-all",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Initializing MMS-1B Transcriber...")
        print(f"Device: {self.device}")
        print(f"Model: {self.model_name}")

        # Load processor and model as in HF docs
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def _load_audio(self, audio_path: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int]:
        """
        Load audio and resample to target_sr (16 kHz for MMS).
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        audio, sr = librosa.load(str(path), sr=target_sr, mono=True)

        # Basic normalization
        if audio.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")

        if audio.max() > 0:
            audio = audio / audio.max() * 0.95

        return torch.tensor(audio), target_sr

    def transcribe(
        self,
        audio_path: str,
        lang: str,
    ) -> str:
        """
        Transcribe an audio file in a given language.

        Args:
            audio_path: path to audio file
            lang: MMS language code or alias (e.g. 'bcc', 'bgn', 'bgp', 'fas', 'haz', 'urd', or names like 'balochi')

        Returns:
            Transcribed text (string)
        """
        lang_code = normalize_lang_code(lang)
        # Avoid Unicode console issues with special characters in filenames
        safe_name = Path(audio_path).name.encode("cp1252", errors="ignore").decode("cp1252")
        print(f"\nTranscribing '{safe_name}' as language: {lang_code}")

        # Load audio
        audio, sr = self._load_audio(audio_path)

        # Set target language adapter as in HF example:
        #   processor.tokenizer.set_target_lang("fra")
        #   model.load_adapter("fra")
        self.processor.tokenizer.set_target_lang(lang_code)
        self.model.load_adapter(lang_code)

        # Prepare input
        inputs = self.processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        predicted_ids = torch.argmax(logits, dim=-1)[0]
        transcription = self.processor.decode(predicted_ids)

        return transcription.strip()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="MMS-1B Transcription (facebook/mms-1b-all)",
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to audio file",
    )
    parser.add_argument(
        "--lang",
        type=str,
        required=True,
        help="Language code or name (e.g. bcc, bgn, bgp, fas, haz, urd, balochi, dari)",
    )

    args = parser.parse_args()

    transcriber = MMSTranscriber()
    text = transcriber.transcribe(args.audio, args.lang)

    # Save full Unicode transcription to a UTF-8 text file
    out_file = Path("last_transcription.txt")
    out_file.write_text(text + "\n", encoding="utf-8")

    # Avoid Windows cp1252 console errors for non-Latin characters in terminal
    safe_text = text.encode("cp1252", errors="ignore").decode("cp1252").strip()

    print("\n=== TRANSCRIPTION (console-safe, may miss some characters) ===")
    print(safe_text or "[Transcription contains characters not displayable in this console. See last_transcription.txt]")
    print("================================================================")
    print(f"Full transcription saved to: {out_file.resolve()}")


