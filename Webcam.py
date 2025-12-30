import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os
import numpy as np
import torch
import torch.nn as nn

# Class names for ASL (no J or Z as they require motion)
class_names = {
    0:'A', 1:'B', 2:'C', 3:'D', 4:'E', 5:'F', 6:'G', 7:'H', 8:'I',
    9:'K', 10:'L', 11:'M', 12:'N', 13:'O', 14:'P', 15:'Q', 16:'R',
    17:'S', 18:'T', 19:'U', 20:'V', 21:'W', 22:'X', 23:'Y'
}

# Load your trained PyTorch model
MODEL_PATH = 'asl_model.pt'  # Change this to your model path
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load the TorchScript model
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()  # Set to evaluation mode

# Download MediaPipe hand model
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Model downloaded!")

# Create hand landmarker
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
detector = vision.HandLandmarker.create_from_options(options)

def extract_hand_roi(frame, hand_landmarks):
    """Extract and preprocess hand region for CNN prediction"""
    h, w, _ = frame.shape
    
    # Get bounding box coordinates
    x_coords = [landmark.x for landmark in hand_landmarks]
    y_coords = [landmark.y for landmark in hand_landmarks]
    
    x_min = int(min(x_coords) * w)
    x_max = int(max(x_coords) * w)
    y_min = int(min(y_coords) * h)
    y_max = int(max(y_coords) * h)
    
    # Add padding (increased for better context)
    padding = 40
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    
    # Extract ROI
    roi = frame[y_min:y_max, x_min:x_max]
    
    if roi.size == 0:
        return None, None
    
    # Convert to grayscale
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Apply histogram equalization to normalize lighting
    gray_roi = cv2.equalizeHist(gray_roi)
    
    # Apply slight Gaussian blur to reduce noise
    gray_roi = cv2.GaussianBlur(gray_roi, (3, 3), 0)
    
    # Apply adaptive thresholding for better contrast (optional - test both)
    # gray_roi = cv2.adaptiveThreshold(gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                  cv2.THRESH_BINARY, 11, 2)
    
    # Resize to 28x28
    resized = cv2.resize(gray_roi, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Normalize (0-1 range)
    normalized = resized / 255.0
    
    # Convert to torch tensor and add batch + channel dimensions
    tensor = torch.from_numpy(normalized).float()
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 28, 28)
    tensor = tensor.to(device)
    
    return tensor, (x_min, y_min, x_max, y_max)

# Initialize webcam
cap = cv2.VideoCapture(0)

print("ASL Sign Language Recognition")
print(f"Using device: {device}")
print("Show hand signs to the camera")
print("Press 'q' to quit")

prediction_text = ""
confidence = 0
prediction_buffer = []  # Store recent predictions
buffer_size = 5  # Smooth predictions over 5 frames

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Detect hands
    results = detector.detect(mp_image)
    
    if results.hand_landmarks:
        hand_landmarks = results.hand_landmarks[0]
        
        # Extract and process hand ROI
        processed_img, bbox = extract_hand_roi(frame, hand_landmarks)
        
        if processed_img is not None:
            # Make prediction
            with torch.no_grad():
                outputs = model(processed_img)
                probabilities = torch.softmax(outputs, dim=1)
                confidence_score, predicted_class = torch.max(probabilities, 1)
                
                predicted_class = predicted_class.item()
                confidence = confidence_score.item()
            
            # Add to prediction buffer for smoothing
            prediction_buffer.append((predicted_class, confidence))
            if len(prediction_buffer) > buffer_size:
                prediction_buffer.pop(0)
            
            # Use majority voting from buffer
            if len(prediction_buffer) >= 3:  # Need at least 3 predictions
                high_conf_predictions = [p for p, c in prediction_buffer if c > 0.6]
                if high_conf_predictions:
                    # Get most common prediction
                    prediction_text = max(set(high_conf_predictions), 
                                        key=high_conf_predictions.count)
                    prediction_text = class_names[prediction_text]
                    # Average confidence
                    confidence = sum(c for p, c in prediction_buffer) / len(prediction_buffer)
                else:
                    prediction_text = "Uncertain"
            else:
                if confidence > 0.7:
                    prediction_text = class_names[predicted_class]
                else:
                    prediction_text = "Uncertain"
            
            # Draw bounding box
            x_min, y_min, x_max, y_max = bbox
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Draw hand landmarks
        h, w, _ = frame.shape
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)
    else:
        prediction_text = "No hand detected"
        confidence = 0
        prediction_buffer.clear()  # Clear buffer when no hand detected
    
    # Display prediction
    cv2.putText(frame, f'Sign: {prediction_text}', (10, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.putText(frame, f'Confidence: {confidence:.2f}', (10, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
    # Instructions
    cv2.putText(frame, 'Press Q to quit', (10, frame.shape[0] - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow('ASL Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()