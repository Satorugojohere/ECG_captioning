"""
ECG Medical Abbreviation Dictionary
Unifies common ECG abbreviations to their full forms.
"""

# Abbreviation mapping: short → long form
ECG_ABBREVIATIONS = {
    # Rhythm
    "sr": "sinus rhythm",
    "nsr": "normal sinus rhythm",
    "af": "atrial fibrillation",
    "afib": "atrial fibrillation",
    "aflutter": "atrial flutter",
    "vt": "ventricular tachycardia",
    "vf": "ventricular fibrillation",
    "svt": "supraventricular tachycardia",
    "psvt": "paroxysmal supraventricular tachycardia",
    
    # Blocks
    "av block": "atrioventricular block",
    "avb": "atrioventricular block",
    "rbbb": "right bundle branch block",
    "lbbb": "left bundle branch block",
    "lafb": "left anterior fascicular block",
    "lpfb": "left posterior fascicular block",
    
    # Infarction/Ischemia
    "mi": "myocardial infarction",
    "stemi": "st elevation myocardial infarction",
    "nstemi": "non st elevation myocardial infarction",
    "ami": "acute myocardial infarction",
    
    # Hypertrophy
    "lvh": "left ventricular hypertrophy",
    "rvh": "right ventricular hypertrophy",
    "lae": "left atrial enlargement",
    "rae": "right atrial enlargement",
    
    # Conduction
    "wpw": "wolff parkinson white syndrome",
    "lgl": "lown ganong levine syndrome",
    
    # Other
    "pac": "premature atrial contraction",
    "pvc": "premature ventricular contraction",
    "lad": "left axis deviation",
    "rad": "right axis deviation",
    "qt": "qt interval",
    "pr": "pr interval",
    "qrs": "qrs complex",
    "st": "st segment",
    
    # Common medical terms
    "ecg": "electrocardiogram",
    "ekg": "electrocardiogram",
    "bpm": "beats per minute",
    "ms": "milliseconds",
    "mm": "millimeters",
}


def expand_abbreviations(text):
    """
    Expand medical abbreviations in text to their full forms.
    
    Args:
        text: Input caption/report string
        
    Returns:
        Text with abbreviations expanded
    """
    text_lower = text.lower()
    
    # Replace abbreviations (case-insensitive)
    for abbr, full_form in ECG_ABBREVIATIONS.items():
        # Match whole words only (avoid partial matches)
        import re
        pattern = r'\b' + re.escape(abbr) + r'\b'
        text_lower = re.sub(pattern, full_form, text_lower)
    
    return text_lower


if __name__ == "__main__":
    # Test examples
    test_cases = [
        "SR with RBBB",
        "AF with rapid ventricular response",
        "NSR, LVH pattern",
        "STEMI in anterior leads",
        "PVC, LAD, normal QRS"
    ]
    
    print("Abbreviation Expansion Test:\n")
    for test in test_cases:
        expanded = expand_abbreviations(test)
        print(f"Original:  {test}")
        print(f"Expanded:  {expanded}\n")
