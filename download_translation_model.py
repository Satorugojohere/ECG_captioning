#!/usr/bin/env python3
"""
Download EasyNMT opus-mt model to cache before running on compute nodes.
Run this ONCE on a login node (with internet access) before submitting SLURM jobs.
"""
import os
import nltk
from easynmt import EasyNMT

print("[INFO] Downloading required NLTK data...")
nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)

print("[INFO] Downloading EasyNMT opus-mt model...")
print("[INFO] This will cache the model for offline use on compute nodes.")
print("[INFO] Cache location: ~/.cache/torch/sentence_transformers/")
print("[INFO] This may take several minutes on first run...")

# Initialize model - this downloads weights if not cached
model = EasyNMT('opus-mt')

# Test translation to ensure everything is downloaded
test_text = "Sinusrhythmus normal"
result = model.translate(test_text, target_lang='en', source_lang='de')
print(f"[INFO] Test translation: '{test_text}' -> '{result}'")
print("[INFO] Model successfully cached! You can now run SLURM jobs.")
