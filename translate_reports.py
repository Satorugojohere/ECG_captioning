"""
ECG Report Translation Module
Translates German/Swedish reports to English.
"""

import os
from typing import List, Dict
import pandas as pd
from tqdm import tqdm

# Option 1: Using googletrans (free, no API key needed)
try:
    from googletrans import Translator
    TRANSLATOR_TYPE = "googletrans"
except ImportError:
    print("googletrans not installed. Install: pip install googletrans==3.1.0a0")
    TRANSLATOR_TYPE = None

# Option 2: Using deep-translator (better, also free)
try:
    from deep_translator import GoogleTranslator
    TRANSLATOR_TYPE = "deep_translator"
except ImportError:
    if TRANSLATOR_TYPE is None:
        print("deep_translator not installed. Install: pip install deep-translator")


def detect_language(text: str) -> str:
    """
    Detect language of text.
    Returns: 'de' (German), 'en' (English), 'sv' (Swedish), etc.
    """
    if TRANSLATOR_TYPE == "googletrans":
        translator = Translator()
        try:
            detection = translator.detect(text)
            return detection.lang
        except:
            return "en"  # Default to English if detection fails
    
    elif TRANSLATOR_TYPE == "deep_translator":
        # Simple heuristic for PTB-XL dataset
        german_keywords = ['rhythmus', 'normal', 'keine', 'und', 'mit']
        swedish_keywords = ['rytm', 'ingen', 'och', 'med']
        
        text_lower = text.lower()
        german_count = sum(1 for kw in german_keywords if kw in text_lower)
        swedish_count = sum(1 for kw in swedish_keywords if kw in text_lower)
        
        if german_count > swedish_count:
            return 'de'
        elif swedish_count > 0:
            return 'sv'
        else:
            return 'en'
    
    return "en"


def translate_to_english(text: str, source_lang: str = None) -> str:
    """
    Translate text to English.
    
    Args:
        text: Input text in any language
        source_lang: Source language code ('de', 'sv', etc.). Auto-detect if None.
        
    Returns:
        Translated English text
    """
    if not text or text.strip() == "":
        return text
    
    # Auto-detect language if not provided
    if source_lang is None:
        source_lang = detect_language(text)
    
    # Already English, return as-is
    if source_lang == 'en':
        return text
    
    # Translate
    try:
        if TRANSLATOR_TYPE == "googletrans":
            translator = Translator()
            result = translator.translate(text, src=source_lang, dest='en')
            return result.text
        
        elif TRANSLATOR_TYPE == "deep_translator":
            translator = GoogleTranslator(source=source_lang, target='en')
            return translator.translate(text)
        
        else:
            print("No translator available. Install: pip install deep-translator")
            return text
    
    except Exception as e:
        print(f"Translation error: {e}")
        return text


def translate_dataset_reports(csv_path: str, output_path: str = None):
    """
    Translate all non-English reports in a CSV dataset.
    
    Args:
        csv_path: Path to input CSV (e.g., tokenized_reports.csv)
        output_path: Path to save translated CSV. If None, overwrites input.
    """
    if output_path is None:
        output_path = csv_path.replace('.csv', '_translated.csv')
    
    # Load dataset
    df = pd.read_csv(csv_path)
    
    # Assuming columns are 'ecg_id', 'report', or similar
    # Adjust column names based on your actual CSV structure
    report_column = 'report' if 'report' in df.columns else df.columns[1]
    
    print(f"Translating {len(df)} reports...")
    
    translated_reports = []
    languages_detected = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        original_text = row[report_column]
        
        # Detect language
        lang = detect_language(original_text)
        languages_detected.append(lang)
        
        # Translate if not English
        if lang != 'en':
            translated_text = translate_to_english(original_text, lang)
            translated_reports.append(translated_text)
        else:
            translated_reports.append(original_text)
    
    # Add translated column
    df['translated_report'] = translated_reports
    df['detected_language'] = languages_detected
    
    # Save
    df.to_csv(output_path, index=False)
    
    print(f"\nTranslation complete!")
    print(f"Languages detected: {pd.Series(languages_detected).value_counts().to_dict()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    # Test translation
    test_cases = [
        ("Sinusrhythmus, Normaltyp", "de"),  # German
        ("Sinusrytm, normalläge", "sv"),      # Swedish
        ("Normal sinus rhythm", "en"),        # English
    ]
    
    print("Translation Test:\n")
    for text, lang in test_cases:
        translated = translate_to_english(text, lang)
        print(f"Original ({lang}): {text}")
        print(f"Translated:        {translated}\n")
