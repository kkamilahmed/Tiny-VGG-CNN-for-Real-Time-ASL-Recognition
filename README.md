# ASL Vision Translator

**ASL Vision Translator** is a real-time American Sign Language (ASL) recognition and translation system built with **Python**, **PyTorch**, **MediaPipe**, and **OpenCV**.  
It detects hand gestures, recognizes ASL letters, and displays the corresponding output in real time. Future plans include continuous sentence recognition, bidirectional speech-to-ASL translation, and deployment on edge devices for accessible, low-latency translation.

---

## Features

### Current Functionality
- **Real-Time Hand Gesture Recognition**  
  Uses **MediaPipe** to detect and track hand landmarks from live video input.  
- **CNN-Based ASL Letter Recognition**  
  TinyVGG-style CNN trained on **Sign Language MNIST**, achieving **96% accuracy** for single letters.  
- **OpenCV Integration**  
  Processes live video, extracts hand regions, and displays predictions in real-time.  

### Future Functionality
- **Continuous Sentence Recognition**  
  3D CNN + LSTM architecture to capture spatiotemporal sequences of gestures and predict full ASL sentences.  
- **Edge Deployment**  
  Optimize models for deployment on **low-power devices** (Raspberry Pi, Jetson, etc.) for offline, low-latency translation.  
- **Bidirectional Translation**  
  Convert **spoken language to ASL gestures** and vice versa using text-to-ASL and speech-to-text modules.

---

## System Architecture

```mermaid
flowchart TD
    Camera[Camera / Video Input]
    MediaPipe[MediaPipe Hand Tracker]
    Preprocess[Preprocessing & Landmark Extraction]
    CNN_Model[CNN Letter Prediction]
    LSTM_Model[3D CNN + LSTM Sentence Prediction]
    Display[Text Output / 3D Model Animation]
    Speech_Input[Speech Input]
    Text2ASL[Text-to-ASL Generator]

    Camera --> MediaPipe
    MediaPipe --> Preprocess
    Preprocess --> CNN_Model
    Preprocess --> LSTM_Model
    CNN_Model --> Display
    LSTM_Model --> Display
    Speech_Input --> Text2ASL
    Text2ASL --> Display
