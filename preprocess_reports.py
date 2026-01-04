"""
ECG Report Preprocessing Pipeline
1. Translates non-English reports to English
2. Expands medical abbreviations
3. Cleans and normalizes text
4. Re-tokenizes for training
"""

import os
import re
import pandas as pd
import pickle
from tqdm import tqdm
from translate_reports import translate_to_english, detect_language
from ecg_abbreviations import expand_abbreviations


def clean_text(text: str) -> str:
    """
    Clean and normalize ECG report text.
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    # Lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove special characters but keep medical punctuation
    # Keep: periods, commas, hyphens (important for medical terms)
    text = re.sub(r'[^a-z0-9\s\.,\-]', '', text)
    
    # Normalize common variations
    text = text.replace('ecg', 'electrocardiogram')
    text = text.replace('ekg', 'electrocardiogram')
    
    return text


def preprocess_report(text: str, translate: bool = True, expand_abbr: bool = True) -> str:
    """
    Full preprocessing pipeline for a single report.
    
    Args:
        text: Raw ECG report text
        translate: Whether to translate to English
        expand_abbr: Whether to expand abbreviations
        
    Returns:
        Preprocessed text
    """
    if not text or text.strip() == "":
        return text
    
    # Step 1: Translation (if needed)
    if translate:
        lang = detect_language(text)
        if lang != 'en':
            text = translate_to_english(text, lang)
    
    # Step 2: Clean text
    text = clean_text(text)
    
    # Step 3: Expand abbreviations
    if expand_abbr:
        text = expand_abbreviations(text)
    
    return text


def preprocess_dataset(input_hdf5_folder: str, 
                       output_hdf5_folder: str = None,
                       splits: list = ['TRAIN', 'VAL', 'TEST']):
    """
    Preprocess all reports in HDF5 dataset files.
    
    Args:
        input_hdf5_folder: Path to folder with original HDF5 files
        output_hdf5_folder: Path to save preprocessed HDF5 files
        splits: List of dataset splits to process
    """
    import h5py
    
    if output_hdf5_folder is None:
        output_hdf5_folder = input_hdf5_folder + "_preprocessed"
    
    os.makedirs(output_hdf5_folder, exist_ok=True)
    
    print(f"Preprocessing dataset: {input_hdf5_folder}")
    print(f"Output folder: {output_hdf5_folder}\n")
    
    stats = {'total': 0, 'translated': 0, 'languages': {}}
    
    for split in splits:
        input_file = os.path.join(input_hdf5_folder, f"{split}_DATASET.hdf5")
        output_file = os.path.join(output_hdf5_folder, f"{split}_DATASET.hdf5")
        
        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping...")
            continue
        
        print(f"Processing {split} split...")
        
        with h5py.File(input_file, 'r') as f_in:
            with h5py.File(output_file, 'w') as f_out:
                # Copy ECG signals as-is
                f_out.create_dataset('secgs', data=f_in['secgs'][:])
                
                # Process captions
                original_captions = f_in['captions'][:]
                preprocessed_captions = []
                
                for caption_bytes in tqdm(original_captions, desc=f"{split} captions"):
                    # Decode from bytes
                    caption = caption_bytes.decode('utf-8') if isinstance(caption_bytes, bytes) else str(caption_bytes)
                    
                    # Detect language for stats
                    lang = detect_language(caption)
                    stats['languages'][lang] = stats['languages'].get(lang, 0) + 1
                    stats['total'] += 1
                    if lang != 'en':
                        stats['translated'] += 1
                    
                    # Preprocess
                    preprocessed = preprocess_report(caption, translate=True, expand_abbr=True)
                    preprocessed_captions.append(preprocessed.encode('utf-8'))
                
                # Save preprocessed captions
                f_out.create_dataset('captions', 
                                    data=preprocessed_captions,
                                    dtype=h5py.string_dtype(encoding='utf-8'))
                
                # Copy caplens
                f_out.create_dataset('caplens', data=f_in['caplens'][:])
        
        print(f"✓ Saved {split} to {output_file}\n")
    
    # Copy encoder.pkl
    encoder_src = os.path.join(input_hdf5_folder, 'encoder.pkl')
    encoder_dst = os.path.join(output_hdf5_folder, 'encoder.pkl')
    if os.path.exists(encoder_src):
        import shutil
        shutil.copy(encoder_src, encoder_dst)
        print(f"✓ Copied encoder.pkl\n")
    
    # Print statistics
    print("\n" + "="*60)
    print("PREPROCESSING STATISTICS")
    print("="*60)
    print(f"Total reports processed: {stats['total']}")
    print(f"Reports translated: {stats['translated']} ({100*stats['translated']/stats['total']:.1f}%)")
    print(f"\nLanguage distribution:")
    for lang, count in sorted(stats['languages'].items(), key=lambda x: -x[1]):
        print(f"  {lang}: {count} ({100*count/stats['total']:.1f}%)")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess ECG reports: translate and expand abbreviations')
    parser.add_argument('--input', type=str, default='data_h5',
                       help='Input folder with HDF5 dataset files')
    parser.add_argument('--output', type=str, default=None,
                       help='Output folder for preprocessed files (default: input_preprocessed)')
    parser.add_argument('--test-only', action='store_true',
                       help='Run quick test on sample texts')
    
    args = parser.parse_args()
    
    if args.test_only:
        # Test preprocessing pipeline
        print("Testing preprocessing pipeline:\n")
        test_cases = [
            "Sinusrhythmus, Normaltyp",  # German
            "SR with RBBB and LAD",       # English with abbreviations
            "AF med snabb ventrikelfrekvens",  # Swedish
        ]
        
        for text in test_cases:
            processed = preprocess_report(text)
            print(f"Original:  {text}")
            print(f"Processed: {processed}\n")
    else:
        # Process full dataset
        preprocess_dataset(args.input, args.output)
