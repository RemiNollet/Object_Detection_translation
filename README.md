## Object_Detection_translation

동국대학교 한국어 6급 과정에서 작성하는 논문을 위한 프로토타입입니다.

**논문 주제**: 컴퓨터 비전 기술의 발전과 외국어 학습에서의 활용 가능성

이 프로토타입은 논문의 **4장 "간단한 시연 예시"**에 해당하며, 다음 내용을 다룹니다:
- 4.1 시연 목적 및 전체 구조 설명
- 4.2 물체 인식을 활용한 어휘 제시 예시
- 4.3 교육적 효과 및 한계점

---

## Visual Vocabulary Learning Assistant (MVP) / 시각 어휘 학습 보조 도구

This repository contains a small, fully local prototype called **"Visual Vocabulary Learning Assistant"**, implemented in **Python**, **Streamlit**, **OpenCV**, and **Ultralytics YOLOv8**. It connects real‑time object detection with a **Korean–French vocabulary quiz**.

### How to run locally

1. **Create and activate a virtual environment (recommended)**  
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # on macOS / Linux
   # .venv\Scripts\activate   # on Windows PowerShell
   ```

2. **Install dependencies**  
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit app**  
   ```bash
   streamlit run app.py
   ```

4. **Grant webcam access** in the browser when prompted, and show everyday objects (cup, book, laptop, etc.) to the camera.

---

### How the prototype works / 작동 원리

- 웹캠 영상은 **Streamlit**을 통해 캡처됩니다.
- 각 프레임은 사전 학습된 **YOLOv8** 모델(`yolov8n.pt`)로 처리되어 COCO 데이터셋의 일반적인 물체를 감지합니다.
- 감지된 물체 레이블(예: `"cup"`, `"book"`, `"laptop"`)은 `vocab_ko_fr.json`에 저장된 작은 **한국어-프랑스어 사전**에 매핑됩니다.
- *학습 모드*가 활성화되면:
  - 현재 화면에 보이는 사전에 포함된 **모든 물체**에 대해 퀴즈가 제공됩니다.
  - 학습자에게 각 물체의 한국어 단어를 입력하도록 요청합니다.
  - **한글** 또는 **로마자** 입력을 모두 허용합니다.
  - 즉각적인 피드백을 제공합니다:
    - 정답 → 초록색 성공 메시지
    - 오답 → 정확한 한국어 단어, 로마자 표기, 프랑스어 번역 표시
- 앱은 **세션 피드백**을 추적합니다:
  - 정답 수
  - 시도 횟수
  - 정확도 백분율

---

### Educational objective / 교육적 목적 (4.3 교육적 효과)

이 MVP의 목표는 **시각적 맥락**이 어휘 학습을 어떻게 지원할 수 있는지 탐구하는 것입니다. 학습자는 고립된 단어 목록을 암기하는 대신, 주변의 **실제 물체**를 보고 즉시 다음을 연관시킵니다:

- **한국어 단어** (한글)
- **로마자 표기** (발음 지원용)
- **프랑스어 번역** (의미적 기반 제공)

이것은 다음을 지원합니다:

- **맥락화된 어휘 습득**: 단어가 구체적인 시각적 장면과 연결됩니다.
- **능동적 회상**: 학습자는 단어를 인식하는 것뿐만 아니라 한국어 단어를 직접 생성해야 합니다.
- **즉각적인 피드백**: 오류가 즉시 수정되어 올바른 형태를 강화합니다.

**한계점**:
- 현재 프로토타입은 제한된 어휘 사전(약 50개 물체)만 포함합니다.
- 실시간 비디오 스트림이 아닌 정적 이미지 기반으로 작동합니다.
- 발음 연습이나 음성 인식 기능이 없습니다.
- 개인화된 학습 경로나 적응형 난이도 조절이 없습니다.

---

### Link with Computer Vision and CNNs / 컴퓨터 비전 및 CNN과의 연관성 (4.1 전체 구조 설명)

- 물체 인식기는 **합성곱 신경망(CNN)**을 기반으로 한 최신 아키텍처인 **YOLOv8**을 사용합니다.
- CNN은 대규모 이미지 데이터셋에서 계층적 시각적 특징(엣지, 텍스처, 형태)을 자동으로 학습합니다.
- YOLOv8은 이러한 특징을 사용하여 단일 순전파로 실시간에 여러 물체를 **위치 파악**하고 **분류**합니다.
- 이 프로젝트에서는 많은 일상 물체(컵, 의자, 개, 책 등)를 인식하는 방법을 이미 알고 있는 **사전 학습된 COCO 모델**을 재사용합니다.
- 언어 학습 로직은 이러한 시각적 감지 위에 계층화되어, **AI 파이프라인**이 인식(비전)과 교육학(어휘 학습)을 결합하는 방법을 보여줍니다.

**전체 구조**:
1. **입력 계층**: 웹캠을 통한 이미지 캡처
2. **인식 계층**: YOLOv8 모델을 통한 물체 감지 및 분류
3. **매핑 계층**: 감지된 레이블을 한국어-프랑스어 사전에 매핑
4. **학습 계층**: 퀴즈 생성 및 피드백 제공
5. **출력 계층**: 시각적 주석, 어휘 표시, 학습 통계

---

### 물체 인식을 활용한 어휘 제시 예시 (4.2)

이 프로토타입은 다음과 같은 방식으로 물체 인식을 활용합니다:

1. **실시간 감지**: 웹캠에 보이는 모든 물체를 자동으로 감지
2. **다중 물체 처리**: 한 프레임에서 여러 물체를 동시에 인식하고 각각에 대해 어휘를 제공
3. **시각적 주석**: 감지된 물체 주변에 바운딩 박스와 레이블 표시
4. **맥락 기반 학습**: 실제 환경에서 보이는 물체와 어휘를 연결하여 자연스러운 학습 환경 제공
5. **인터랙티브 퀴즈**: 감지된 모든 물체에 대해 한국어 단어를 입력하도록 요청하여 능동적 학습 촉진

### Possible extensions for future research / 향후 연구를 위한 확장 가능성

- **Richer vocabulary**  
  - Extend the JSON dictionary to cover more objects, verbs, adjectives, and example sentences.  
  - Add support for multiple target languages (e.g. Korean–French–English tri-lingual hints).

- **Adaptive learning**  
  - Personalised difficulty based on learner performance (e.g. more frequent review of weak items).  
  - Spaced repetition algorithms that resurface words just before they are forgotten.

- **Pronunciation and speech**  
  - Integrate text‑to‑speech to model Korean pronunciation.  
  - Add speech recognition so learners can *say* the word instead of typing it.

- **Multimodal feedback**  
  - Combine visual context (camera) with textual examples and audio to strengthen memory traces.

- **Data collection and analytics**  
  - Log anonymised interaction data (response times, error types, confusion pairs) for research on second language acquisition and human–AI interaction.

Overall, this MVP is deliberately simple and local, but it demonstrates a **complete end‑to‑end pipeline** from **computer vision (CNN‑based object detection)** to **pedagogical interaction** in a foreign language learning context.

