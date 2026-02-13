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
    page_title="시각 어휘 학습 보조 도구",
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
    st.title("시각 어휘 학습 보조 도구")
    st.markdown(
        """
        이 프로토타입은 **실시간 물체 인식** 기술이 **외국어 어휘 학습**을 어떻게 지원할 수 있는지 탐구합니다.

        - 웹캠 영상은 사전 학습된 **YOLOv8** 모델을 사용하여 분석됩니다.
        - 감지된 일상 물체들은 작은 **한국어-프랑스어 사전**에 매핑됩니다.
        - *학습 모드*가 활성화되면, 화면에 나타나는 물체들에 대한 한국어 단어를 퀴즈로 학습할 수 있습니다.
        """
    )

    # Sidebar controls
    st.sidebar.header("설정")
    learning_mode = st.sidebar.toggle("학습 모드", value=True)
    st.sidebar.markdown("---")

    # Initialize state for quiz and scoring
    init_quiz_state(st.session_state)

    # Load model and vocabulary (cached)
    model = get_model()
    vocab = get_vocabulary()

    # Layout: left = camera + overlay, right = vocabulary + quiz
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("1. 실시간 물체 인식")
        st.caption("웹캠을 사용하여 일상 물체를 카메라에 보여주세요.")

        img_file_buffer = st.camera_input("웹캠 영상", key="webcam")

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
            st.image(frame_rgb, channels="RGB", caption="감지된 물체")

            if not detections:
                st.info(
                    "아직 감지된 물체가 없습니다. 물체를 프레임에 더 가까이 가져가 보세요."
                )

    with col_right:
        st.subheader("2. 어휘 매핑 (한국어 – 프랑스어)")

        if not detected_labels:
            st.write("카메라에 물체를 보여주시면 해당 어휘를 확인할 수 있습니다.")
        else:
            known_labels = labels_with_vocab(detected_labels, vocab)

            if not known_labels:
                st.warning(
                    "물체가 감지되었지만 이 데모의 작은 사전에 포함되지 않았습니다."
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
        st.subheader("3. 학습 모드 퀴즈")

        if not learning_mode:
            st.info(
                "사이드바에서 *학습 모드*를 활성화하면 한국어 어휘에 대한 질문을 받을 수 있습니다."
            )
        else:
            # Only ask questions about objects that we (a) see and (b) know in the dictionary.
            candidate_labels = labels_with_vocab(detected_labels, vocab)

            if not candidate_labels:
                st.write(
                    "퀴즈를 시작하려면 사전에 포함된 물체를 보여주세요 "
                    "(예: 책, 사과, 가방, 의자...)."
                )
            else:
                # Quiz all detected words, not just one
                st.markdown("**다음 물체들의 한국어 단어를 입력하세요:**")
                
                # Initialize quiz answers state if needed
                if "quiz_answers" not in st.session_state:
                    st.session_state["quiz_answers"] = {}
                
                # Track which labels we've quizzed in this frame
                current_frame_labels = set(candidate_labels)
                
                # Remove answers for labels that are no longer visible
                labels_to_remove = [
                    lbl for lbl in st.session_state["quiz_answers"].keys()
                    if lbl not in current_frame_labels
                ]
                for lbl in labels_to_remove:
                    del st.session_state["quiz_answers"][lbl]
                
                # Create quiz for each detected label
                for idx, target_label in enumerate(sorted(candidate_labels)):
                    target_entry = get_entry(target_label, vocab)
                    if not target_entry:
                        continue
                    
                    st.markdown(f"**{idx + 1}. {target_label}** (프랑스어: {target_entry['french']})")
                    
                    answer_key = f"quiz_answer_{target_label}"
                    user_answer = st.text_input(
                        f"한국어 단어를 입력하세요 (한글 또는 로마자)",
                        key=answer_key,
                        value=st.session_state["quiz_answers"].get(target_label, ""),
                    )
                    
                    # Store answer in session state
                    st.session_state["quiz_answers"][target_label] = user_answer
                    
                    # Check answer button for this specific word
                    check_key = f"check_{target_label}"
                    if st.button(f"답 확인", key=check_key):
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
                                f"✅ 정답: "
                                f"`{target_entry['korean']}` "
                                f"({target_entry['romanization']}) – "
                                f"{target_entry['french']}"
                            )
                    
                    st.markdown("---")

        # ----- Feedback tracking -----
        st.markdown("---")
        st.subheader("4. 세션 피드백")

        correct = int(st.session_state.get("quiz_correct", 0))
        attempts = int(st.session_state.get("quiz_attempts", 0))
        accuracy = (correct / attempts * 100.0) if attempts > 0 else 0.0

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("정답 수", correct)
        with col_b:
            st.metric("시도 횟수", attempts)
        with col_c:
            st.metric("정확도", f"{accuracy:.1f}%")


if __name__ == "__main__":
    main()

