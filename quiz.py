"""
Quiz logic module for the Visual Vocabulary Learning Assistant.

This module does not depend on Streamlit directly. Instead, it exposes
small helper functions that the UI can call while passing in a generic
state object (e.g. st.session_state).
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, Tuple


def init_quiz_state(state: Dict) -> None:
    """
    Ensure quiz-related keys exist in the state object.

    Expected keys:
    - quiz_correct: number of correct answers
    - quiz_attempts: number of attempts
    - quiz_target_label: current object label being quizzed
    """
    state.setdefault("quiz_correct", 0)
    state.setdefault("quiz_attempts", 0)
    state.setdefault("quiz_target_label", None)


def choose_question(
    state: Dict, candidate_labels: Iterable[str]
) -> str:
    """
    Select (or re-use) a target object label for the next question.

    Parameters
    ----------
    state:
        Mutable state dictionary (e.g. st.session_state).
    candidate_labels:
        Iterable of YOLO labels that have vocabulary entries.
    """
    labels = list(candidate_labels)
    if not labels:
        raise ValueError("No candidate labels available for quiz.")

    # If the current target is still visible, we can keep it for continuity
    current = state.get("quiz_target_label")
    if current in labels:
        return current

    new_target = random.choice(labels)
    state["quiz_target_label"] = new_target
    return new_target


def _normalize_answer(text: str) -> str:
    """
    Simple normalization for user input:
    - strip whitespace
    - lowercase
    - remove spaces and hyphens (for romanization tolerance)
    """
    return text.strip().lower().replace(" ", "").replace("-", "")


def check_answer(
    user_answer: str,
    korean: str,
    romanization: str,
) -> Tuple[bool, str]:
    """
    Compare a user answer with the correct Korean word.

    For pedagogical flexibility, we accept either:
    - Exact Korean (Hangul) match, or
    - Romanization match (very simple heuristic)

    Returns
    -------
    is_correct, feedback_message
    """
    if not user_answer:
        return False, "Veuillez entrer une réponse."

    user_raw = user_answer.strip()

    # Exact Hangul comparison (case-insensitive for safety, though Hangul has no case)
    if user_raw == korean:
        return True, "Parfait ! Vous avez écrit le mot coréen correctement."

    # Romanization comparison (space/ hyphen-insensitive)
    if _normalize_answer(user_raw) == _normalize_answer(romanization):
        return True, "Correct (romanisation acceptée)."

    return (
        False,
        "Ce n'est pas tout à fait ça. Essayez encore ou regardez la réponse correcte ci-dessous.",
    )

