# Speech-Understanding-Assignment_2

**Author :** Nikhil Upadhye (B23CM1044)  
**File:** `speech_assignment2_B23CM1044.ipynb`

##  Overview
This repository contains the implementation for the Speech Understanding Assignment 2. The project involves building a complex, multi-stage speech processing pipeline focusing on Code-Switched Speech-to-Text (STT), Phonetic Mapping, Zero-Shot Text-to-Speech (TTS) with prosody transfer, and Adversarial Robustness.

##  Key Features & Pipeline Modules

### Part I: Robust Code-Switched Transcription (STT)
* **Frame-Level Language Identification (LID):** Detects code-switching boundaries within single utterances.
* **Denoising & Preprocessing:** Enhances audio quality prior to acoustic modeling.
* **Constrained Decoding with N-gram Logit Biasing:** Applies an N-gram language model during the decoding phase to smooth out code-switching transitions and prevent abrupt transcription errors.

### Part II: Phonetic Mapping & Translation
* **Low-Resource Language (LRL) Translation:** Maps the transcribed code-switched text into a target low-resource language.
* **Phonetic Alignment:** Uses custom heuristic mapping to handle out-of-vocabulary sounds and phonotactic constraints between the source and target languages.

### Part III: Zero-Shot Cross-Lingual Voice Cloning (TTS)
* **Flat Synthesis vs. Prosody Warping:** Implements zero-shot voice cloning for the translated text.
* **Dynamic Time Warping (DTW):** Aligns the synthesized speech with the source prosody, ensuring natural cadence and preventing artificial stretching during pauses.
* **Ablation Study:** Compares flat synthesis against prosody-warped synthesis using Mel-Cepstral Distortion (MCD) metrics.

### Part IV: Adversarial Robustness & Spoofing Detection
* **Acoustic Feature Extraction:** Computes Linear Frequency Cepstral Coefficients (LFCC) and/or Constant Q Cepstral Coefficients (CQCC).
* **FGSM Perturbations:** Evaluates the robustness of the system by generating Fast Gradient Sign Method (FGSM) adversarial examples.
* **Boundary Analysis:** Computes a Confusion Matrix for the code-switching boundaries under clean vs. adversarial conditions.

##  Dependencies & Setup
The entire pipeline is implemented in Google Colab (`.ipynb`). To run the notebook successfully, ensure you have the following libraries installed:
```bash
pip install torch torchaudio numpy pandas librosa matplotlib scikit-learn
# Add any specific TTS/STT dependencies like transformers, speechbrain, or whisper if applicable
