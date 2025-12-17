#!/usr/bin/env python3
"""
Command Line Interface for MMS Language Detection

This script provides a user-friendly CLI for detecting languages in audio files
using Facebook's MMS (Massively Multilingual Speech) model.

Usage:
    python cli.py --audio sample.wav
    python cli.py --folder audio_files/ --output results.json
    python cli.py --batch file1.wav file2.wav file3.wav
"""

import argparse
import sys
from pathlib import Path
from typing import List
import json

from mms_language_detector import MMSLanguageDetector, get_language_name


def validate_audio_file(file_path: str) -> bool:
    """Validate if file exists and has audio extension"""
    path = Path(file_path)
    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return False
    
    audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.wma', '.aac'}
    if path.suffix.lower() not in audio_extensions:
        print(f"⚠️  Warning: {file_path} may not be an audio file")
    
    return True


def find_audio_files(folder_path: str) -> List[str]:
    """Find all audio files in a folder"""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ Folder not found: {folder_path}")
        return []
    
    if not folder.is_dir():
        print(f"❌ Not a directory: {folder_path}")
        return []
    
    audio_extensions = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.wma', '.aac'}
    audio_files = set()  # Use set to avoid duplicates
    
    # Search for all files and filter by extension (case-insensitive)
    for file_path in folder.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in audio_extensions:
            audio_files.add(file_path)
    
    return [str(f) for f in sorted(audio_files)]


def print_results_summary(results: dict):
    """Print a nice summary of detection results"""
    total_files = len(results)
    successful = sum(1 for r in results.values() if r.get('status') == 'success')
    failed = total_files - successful
    
    print(f"\n📊 DETECTION SUMMARY")
    print(f"{'='*50}")
    print(f"Total files processed: {total_files}")
    print(f"✅ Successful: {successful}")
    print(f"❌ Failed: {failed}")
    
    if successful > 0:
        print(f"\n🏆 RESULTS:")
        print(f"{'File':<30} {'Language':<15} {'Confidence':<12}")
        print(f"{'-'*57}")
        
        for file_path, result in results.items():
            if result.get('status') == 'success':
                file_name = result.get('file_name', Path(file_path).name)
                lang_code = result.get('primary_language', 'unknown')
                lang_name = get_language_name(lang_code)
                confidence = result.get('confidence', 0)
                
                # Truncate long filenames
                if len(file_name) > 28:
                    file_name = file_name[:25] + "..."
                
                print(f"{file_name:<30} {lang_name:<15} {confidence:.1%}")
    
    if failed > 0:
        print(f"\n❌ FAILED FILES:")
        for file_path, result in results.items():
            if result.get('status') == 'failed':
                file_name = result.get('file_name', Path(file_path).name)
                error = result.get('error', 'Unknown error')
                print(f"   {file_name}: {error}")


def main():
    parser = argparse.ArgumentParser(
        description="🎵 MMS Language Detection CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single file detection
  python cli.py --audio sample.wav
  
  # Process entire folder
  python cli.py --folder audio_files/ --output results.json
  
  # Process multiple specific files
  python cli.py --batch file1.wav file2.wav file3.wav
  
  # Advanced options
  python cli.py --audio long_audio.wav --chunk-duration 30 --top-k 5
  
  # Quiet mode (minimal output)
  python cli.py --folder audio/ --quiet --output results.json
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--audio", 
        type=str, 
        help="Single audio file to process"
    )
    input_group.add_argument(
        "--folder", 
        type=str, 
        help="Folder containing audio files"
    )
    input_group.add_argument(
        "--batch", 
        nargs="+", 
        help="Multiple audio files to process"
    )
    
    # Output options
    parser.add_argument(
        "--output", 
        type=str, 
        default="detection_results.json",
        help="Output JSON file (default: detection_results.json)"
    )
    
    # Detection options
    parser.add_argument(
        "--top-k", 
        type=int, 
        default=3,
        help="Number of top language predictions to return (default: 3)"
    )
    parser.add_argument(
        "--chunk-duration", 
        type=float,
        help="Process long audio files in chunks of this duration (seconds)"
    )
    
    # Model options
    parser.add_argument(
        "--model", 
        type=str, 
        default="facebook/mms-lid-126",
        help="HuggingFace model name (default: facebook/mms-lid-126)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        choices=["cpu", "cuda", "auto"],
        default="auto",
        help="Device to use for inference (default: auto)"
    )
    
    # Output options
    parser.add_argument(
        "--quiet", 
        action="store_true",
        help="Minimal output (only errors and final summary)"
    )
    parser.add_argument(
        "--no-save", 
        action="store_true",
        help="Don't save results to JSON file"
    )
    parser.add_argument(
        "--pretty", 
        action="store_true", 
        default=True,
        help="Pretty-print JSON output (default: True)"
    )
    
    args = parser.parse_args()
    
    # Validate inputs and collect audio files
    audio_files = []
    
    if args.audio:
        if validate_audio_file(args.audio):
            audio_files = [args.audio]
        else:
            sys.exit(1)
    
    elif args.folder:
        audio_files = find_audio_files(args.folder)
        if not audio_files:
            print(f"❌ No audio files found in: {args.folder}")
            sys.exit(1)
        
        if not args.quiet:
            print(f"📁 Found {len(audio_files)} audio files in {args.folder}")
    
    elif args.batch:
        for file_path in args.batch:
            if validate_audio_file(file_path):
                audio_files.append(file_path)
        
        if not audio_files:
            print("❌ No valid audio files provided")
            sys.exit(1)
    
    # Set device
    device = None if args.device == "auto" else args.device
    
    try:
        # Initialize detector
        if not args.quiet:
            print(f"🚀 Initializing MMS Language Detector...")
        
        detector = MMSLanguageDetector(model_name=args.model, device=device)
        
        # Process files
        if len(audio_files) == 1:
            # Single file - show detailed output
            audio_file = audio_files[0]
            
            if not args.quiet:
                print(f"\n🎵 Processing: {Path(audio_file).name}")
            
            predictions = detector.detect_language(
                audio_file, 
                top_k=args.top_k,
                chunk_duration=args.chunk_duration
            )
            
            # Create results structure
            results = {
                audio_file: {
                    'primary_language': predictions[0][0],
                    'confidence': predictions[0][1],
                    'all_predictions': predictions,
                    'status': 'success',
                    'file_name': Path(audio_file).name
                }
            }
            
            # Print detailed results for single file
            if not args.quiet:
                print(f"\n🏆 Language Detection Results:")
                print(f"{'Rank':<6} {'Language':<20} {'Code':<6} {'Confidence':<12}")
                print(f"{'-'*44}")
                
                for i, (lang_code, confidence) in enumerate(predictions, 1):
                    lang_name = get_language_name(lang_code)
                    print(f"{i:<6} {lang_name:<20} {lang_code:<6} {confidence:.2%}")
                
                primary_lang = get_language_name(predictions[0][0])
                print(f"\n🎯 Primary Language: {primary_lang} ({predictions[0][1]:.1%})")
        
        else:
            # Multiple files - batch processing
            results = detector.detect_batch(
                audio_files,
                top_k=args.top_k,
                chunk_duration=args.chunk_duration
            )
        
        # Print summary
        if not args.quiet:
            print_results_summary(results)
        
        # Save results
        if not args.no_save:
            detector.save_results(results, args.output, pretty=args.pretty)
            
            if args.quiet:
                print(f"Results saved to: {args.output}")
        
        # Exit with success
        successful = sum(1 for r in results.values() if r.get('status') == 'success')
        if successful == len(results):
            sys.exit(0)
        else:
            sys.exit(1)
    
    except KeyboardInterrupt:
        print(f"\n⚠️  Process interrupted by user")
        sys.exit(130)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        if not args.quiet:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
