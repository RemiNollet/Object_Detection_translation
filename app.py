"""
Visual Vocabulary Learning Assistant
====================================

Streamlit-based MVP prototype for exploring how Computer Vision
can support foreign language (Korean–French) vocabulary learning.

Main responsibilities of this file:
- Define the web UI using Streamlit
- Connect the detection, vocabulary, and quiz logic modules
- Manage session state for the learning mode and score tracking
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import streamlit as st

from detection import load_model, run_detection
from quiz import check_answer, choose_question, init_quiz_state
from vocabulary import get_entry, labels_with_vocab, load_vocabulary


st.set_page_config(
    page_title="Visual Vocabulary Learning Assistant",
    page_icon="📷",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_model():
    """
    Load the YOLOv8 model once per Streamlit session.

    Using cache_resource avoids re-loading the model on every rerun,
    which keeps the UI responsive.
    """
    return load_model("yolov8n.pt")


@st.cache_resource(show_spinner=False)
def get_vocabulary():
    """
    Load the Korean–French vocabulary from the local JSON file.
    """
    return load_vocabulary()


def main() -> None:
    # ----- Page header & explanation -----
    st.title("Visual Vocabulary Learning Assistant")
    st.markdown(
        """
        This prototype explores how **real-time object detection** can support
        **foreign language vocabulary learning**.

        - The webcam feed is analysed using a pretrained **YOLOv8** model.
        - Detected everyday objects are mapped to a small **Korean–French dictionary**.
        - In *Learning Mode*, you are quizzed on the Korean words for objects
          that appear in the scene.
        """
    )

    # Sidebar controls
    st.sidebar.header("Configuration")
    learning_mode = st.sidebar.toggle("Learning Mode (학습 모드)", value=True)
    st.sidebar.markdown("---")

    # Initialize state for quiz and scoring
    init_quiz_state(st.session_state)

    # Load model and vocabulary (cached)
    model = get_model()
    vocab = get_vocabulary()

    # Layout: left = camera + overlay, right = vocabulary + quiz
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("1. Real-time Object Detection")
        st.caption("Use your webcam and show everyday objects to the camera.")

        img_file_buffer = st.camera_input("Webcam feed", key="webcam")

        detected_labels: List[str] = []

        if img_file_buffer is not None:
            # Convert the uploaded image to an OpenCV BGR image
            bytes_data = img_file_buffer.getvalue()
            np_img = np.frombuffer(bytes_data, np.uint8)
            frame_bgr = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            # Run YOLOv8 detection
            annotated_bgr, detections = run_detection(frame_bgr, model)
            detected_labels = [d["label"] for d in detections]

            # Display annotated frame in RGB format
            frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            st.image(frame_rgb, channels="RGB", caption="Detected objects")

            if not detections:
                st.info(
                    "Aucun objet détecté pour l'instant. Essayez de rapprocher un objet du cadre."
                )

    with col_right:
        st.subheader("2. Vocabulary Mapping (한국어 – Français)")

        if not detected_labels:
            st.write("Montrez un objet à la caméra pour voir le vocabulaire correspondant.")
        else:
            known_labels = labels_with_vocab(detected_labels, vocab)

            if not known_labels:
                st.warning(
                    "Des objets ont été détectés, mais ils ne font pas partie "
                    "du petit dictionnaire de cette démo."
                )
            else:
                for lbl in known_labels:
                    entry = get_entry(lbl, vocab)
                    if not entry:
                        continue
                    st.markdown(
                        f"**{lbl}** → 🇰🇷 `{entry['korean']}` "
                        f"({entry['romanization']}) | 🇫🇷 **{entry['french']}**"
                    )

        st.markdown("---")
        st.subheader("3. Learning Mode Quiz")

        if not learning_mode:
            st.info(
                "Activez *Learning Mode* dans la barre latérale pour recevoir des questions "
                "sur le vocabulaire coréen."
            )
        else:
            # Only ask questions about objects that we (a) see and (b) know in the dictionary.
            candidate_labels = labels_with_vocab(detected_labels, vocab)

            if not candidate_labels:
                st.write(
                    "Pour commencer le quiz, montrez un objet pris en charge par le dictionnaire "
                    "(par exemple: 책, 사과, 가방, 의자...)."
                )
            else:
                # Choose (or keep) the current target label
                target_label = choose_question(st.session_state, candidate_labels)
                target_entry = get_entry(target_label, vocab)

                if target_entry:
                    st.markdown(
                        f"**Question**: Comment dit-on **{target_label}** "
                        f"en coréen ? *(indice français : {target_entry['french']})*"
                    )

                    user_answer = st.text_input(
                        "Votre réponse (en 한글 ou en romanisation)",
                        key="quiz_user_answer",
                    )

                    if st.button("Vérifier ma réponse"):
                        is_correct, message = check_answer(
                            user_answer,
                            korean=target_entry["korean"],
                            romanization=target_entry["romanization"],
                        )

                        # Update score
                        st.session_state["quiz_attempts"] += 1
                        if is_correct:
                            st.session_state["quiz_correct"] += 1

                        if is_correct:
                            st.success(message)
                        else:
                            st.error(message)
                            st.info(
                                f"✅ Réponse correcte : "
                                f"`{target_entry['korean']}` "
                                f"({target_entry['romanization']}) – "
                                f"{target_entry['french']}"
                            )

        # ----- Feedback tracking -----
        st.markdown("---")
        st.subheader("4. Session Feedback")

        correct = int(st.session_state.get("quiz_correct", 0))
        attempts = int(st.session_state.get("quiz_attempts", 0))
        accuracy = (correct / attempts * 100.0) if attempts > 0 else 0.0

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Réponses correctes", correct)
        with col_b:
            st.metric("Nombre de tentatives", attempts)
        with col_c:
            st.metric("Précision", f"{accuracy:.1f} %")


if __name__ == "__main__":
    main()

