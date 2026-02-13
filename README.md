## Object_Detection_translation

For my Korean level 6 class, while writing a report about usefulness of computer vision in language learning, I decided to create a quick prototype.

---

## Visual Vocabulary Learning Assistant (MVP)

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

### How the prototype works

- The webcam image is captured via **Streamlit**.
- Each frame is processed by a pretrained **YOLOv8** model (`yolov8n.pt`), which detects common objects from the COCO dataset.
- Detected object labels (e.g. `"cup"`, `"book"`, `"laptop"`) are mapped to a small **Korean–French dictionary** stored in `vocab_ko_fr.json`.
- When *Learning Mode* is enabled, the app:
  - Randomly selects one of the currently visible objects that exists in the dictionary.
  - Asks the learner: **"How do you say this object in Korean?"**.
  - Accepts answers either in **Hangul** (한글) or **romanization**.
  - Provides immediate feedback:
    - Correct → green success message.
    - Incorrect → shows the correct Korean word, romanization, and French translation.
- The app keeps track of **session feedback**:
  - Number of correct answers.
  - Number of attempts.
  - Accuracy percentage.

---

### Educational objective

The goal of this MVP is to explore how **visual context** can support vocabulary learning. Instead of memorising isolated word lists, learners see **real-world objects** around them and immediately associate them with:

- the **Korean word** (한글),
- its **romanization** (for pronunciation support),
- and the **French translation** (for semantic grounding).

This supports:

- **Contextualised vocabulary acquisition**: words are tied to concrete visual scenes.
- **Active recall**: learners must produce the Korean word, not just recognise it.
- **Immediate feedback**: errors are corrected on the spot, reinforcing the correct form.

---

### Link with Computer Vision and CNNs

- The object detector is based on **YOLOv8**, a modern architecture built on top of **Convolutional Neural Networks (CNNs)**.
- CNNs automatically learn hierarchical visual features (edges, textures, shapes) from large image datasets.
- YOLOv8 uses these features to **localise** and **classify** multiple objects in real time in a single forward pass.
- In this project, we reuse a **pretrained COCO model**, which already knows how to recognise many everyday objects (cup, chair, dog, book, etc.).
- The language-learning logic is then layered on top of these visual detections, illustrating how **AI pipelines** can combine perception (vision) and pedagogy (vocabulary learning).

---

### Possible extensions for future research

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

