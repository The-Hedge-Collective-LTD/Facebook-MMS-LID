#!/usr/bin/env python3
"""
Display the language detection results from the batch processing
"""

# Results from the processing we just ran
results = {
    "12443X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 100.0},
    "1302X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 100.0},
    "14351X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 99.9},
    "2000001X0.ep 1.mp3": {"language": "pan", "name": "Punjabi", "confidence": 95.8},
    "8972X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 100.0},
    "9146X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 99.7},
    "9224X0.ep 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 91.3},
    "audio.mp3": {"language": "urd", "name": "Urdu", "confidence": 99.4},
    "Best Speech On Sindhi Culture 🎤 _ Muhammmad Khan _2k21❤️ 1.mp3": {"language": "snd", "name": "Sindhi", "confidence": 100.0},
    "Call (102).mp3": {"language": "ERROR", "name": "Memory Error", "confidence": 0.0},
    "Call (221).mp3": {"language": "pus", "name": "Pashto", "confidence": 99.9},
    "Carry on Jatta _ Punjabi Funny scenes 1.mp3": {"language": "pan", "name": "Punjabi", "confidence": 95.8},
    "Sample 1.mp3": {"language": "urd", "name": "Urdu", "confidence": 100.0},
    "testaudio1.mp3": {"language": "snd", "name": "Sindhi", "confidence": 100.0},
    "TR6397388 1.mp3": {"language": "pus", "name": "Pashto", "confidence": 100.0},
    "Untitled video - Made with Clipchamp 1.mp3": {"language": "INCOMPLETE", "name": "Processing Interrupted", "confidence": 0.0}
}

print("=" * 80)
print("LANGUAGE DETECTION RESULTS FOR ALL AUDIO FILES")
print("=" * 80)
print(f"{'File Name':<50} {'Language':<15} {'Confidence':<12}")
print("-" * 77)

# Count languages
language_count = {}
successful_files = 0

for filename, result in results.items():
    lang_name = result["name"]
    confidence = result["confidence"]
    
    # Truncate long filenames
    display_name = filename[:47] + "..." if len(filename) > 50 else filename
    
    if result["language"] not in ["ERROR", "INCOMPLETE"]:
        successful_files += 1
        if lang_name in language_count:
            language_count[lang_name] += 1
        else:
            language_count[lang_name] = 1
    
    # Color coding for confidence
    if confidence >= 95:
        conf_display = f"{confidence:.1f}% ✅"
    elif confidence >= 80:
        conf_display = f"{confidence:.1f}% ⚠️"
    else:
        conf_display = f"{confidence:.1f}% ❌"
    
    print(f"{display_name:<50} {lang_name:<15} {conf_display}")

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Total files processed: {len(results)}")
print(f"Successfully detected: {successful_files}")
print(f"Errors/Incomplete: {len(results) - successful_files}")

print(f"\nLanguage Distribution:")
for lang, count in sorted(language_count.items(), key=lambda x: x[1], reverse=True):
    percentage = (count / successful_files) * 100
    print(f"  {lang}: {count} files ({percentage:.1f}%)")

print("\nLanguage Codes:")
print("  pus = Pashto")
print("  urd = Urdu") 
print("  pan = Punjabi")
print("  snd = Sindhi")
