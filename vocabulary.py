"""
Vocabulary module for the Visual Vocabulary Learning Assistant.

This module:
- Loads a small Korean–French vocabulary for common COCO objects
- Provides helper functions to access vocabulary entries
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


VOCAB_PATH = Path(__file__).with_name("vocab_ko_fr.json")


def load_vocabulary() -> Dict[str, Dict[str, str]]:
    """
    Load the Korean–French vocabulary from a local JSON file.

    The JSON structure is:
    {
        "car": {
            "korean": "자동차",
            "romanization": "jadongcha",
            "french": "voiture"
        },
        ...
    }
    """
    with VOCAB_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Normalize keys to lower case for robust lookup
    return {k.lower(): v for k, v in data.items()}


def get_entry(
    label: str, vocab: Dict[str, Dict[str, str]]
) -> Optional[Dict[str, str]]:
    """
    Retrieve a vocabulary entry for a YOLO label, if available.
    """
    return vocab.get(label.lower())


def labels_with_vocab(
    detected_labels: List[str], vocab: Dict[str, Dict[str, str]]
) -> List[str]:
    """
    Filter a list of detected YOLO labels to those that have
    a corresponding vocabulary entry.
    """
    unique_labels = {lbl.lower() for lbl in detected_labels}
    return [lbl for lbl in unique_labels if lbl in vocab]

