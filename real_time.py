"""
Real-time ASL recognition using trained model
Shows predictions on webcam feed
"""

import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MPImage
import mediapipe as mp
import joblib

# Load trained model and scaler (prefer ROI model if available)
try:
    model = joblib.load("model_roi.pkl")
    scaler = joblib.load("scaler_roi.pkl")
    use_roi = True
    print("✓ ROI Model and scaler loaded successfully!")
except FileNotFoundError:
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        use_roi = False
        print("⚠ Using original model (ROI model not found)")
    except FileNotFoundError:
        print("✗ Error: No models found!")
        print("  First run: python train_model.py or python train_model_roi.py")
        exit()

# Initialize MediaPipe Hand Landmarker
try:
    model_path = "hand_landmarker.task"
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    print("✓ MediaPipe Hand Landmarker initialized!")
except Exception as e:
    print(f"✗ Error loading hand_landmarker.task: {e}")
    exit()

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("✗ Error: Cannot open webcam")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n" + "="*50)
print("Real-time ASL Recognition")
print("="*50)
print("Press ESC to quit")
print("Press ENTER to save line")
print("Press 'c' to clear all text")
print("="*50 + "\n")

# Store text as list of lines instead of single string with newlines
recognized_lines = []
current_line = ""
last_prediction = None
prediction_confidence = 0.0
frame_count = 0
prediction_buffer = []  # For smoothing predictions
last_landmarks = None  # For stillness detection
stillness_count = 0  # Frames hand has been still
STILLNESS_THRESHOLD = 15  # 0.5 seconds at ~30fps
MOVEMENT_THRESHOLD = 0.02  # Max allowed movement for stillness

while True:
    success, frame = cap.read()
    if not success:
        print("Error reading frame")
        break

    # Flip for selfie view
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        # Detect hand landmarks
        image = MPImage(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = landmarker.detect(image)

        if results.hand_landmarks:
            # Extract landmarks (direct list, not .landmark attribute)
            landmarks = results.hand_landmarks[0]

            # Check for stillness (hand movement detection)
            is_still = True
            if last_landmarks is not None:
                max_movement = 0
                for curr_lm, last_lm in zip(landmarks, last_landmarks):
                    movement = ((curr_lm.x - last_lm.x)**2 + (curr_lm.y - last_lm.y)**2)**0.5
                    max_movement = max(max_movement, movement)
                
                is_still = max_movement < MOVEMENT_THRESHOLD
            
            # Update stillness counter
            if is_still:
                stillness_count += 1
            else:
                stillness_count = 0
            
            last_landmarks = landmarks

            # Extract hand bounding box from landmarks
            x_coords = [lm.x for lm in landmarks]
            y_coords = [lm.y for lm in landmarks]
            min_x, max_x = min(x_coords), max(x_coords)
            min_y, max_y = min(y_coords), max(y_coords)
            
            # Add padding (10% around hand)
            padding = 0.1
            x_min = max(0, int((min_x - padding) * w))
            x_max = min(w, int((max_x + padding) * w))
            y_min = max(0, int((min_y - padding) * h))
            y_max = min(h, int((max_y + padding) * h))

            # Convert to feature vector with ROI normalization if using ROI model
            landmark_list = []
            if use_roi:
                # ROI normalization: normalize landmarks relative to hand bounding box
                bbox_width = max_x - min_x
                bbox_height = max_y - min_y
                
                # Avoid division by zero
                if bbox_width > 0 and bbox_height > 0:
                    for lm in landmarks:
                        norm_x = (lm.x - min_x) / bbox_width
                        norm_y = (lm.y - min_y) / bbox_height
                        norm_z = lm.z
                        landmark_list.extend([norm_x, norm_y, norm_z])
                else:
                    for lm in landmarks:
                        landmark_list.extend([lm.x, lm.y, lm.z])
            else:
                # Original absolute coordinates
                for lm in landmarks:
                    landmark_list.extend([lm.x, lm.y, lm.z])

            # Scale features
            landmark_array = np.array([landmark_list])
            landmark_scaled = scaler.transform(landmark_array)

            # Get prediction
            prediction = model.predict(landmark_scaled)[0]
            prediction_proba = model.predict_proba(landmark_scaled)[0]
            confidence = np.max(prediction_proba)

            # Smooth predictions (use last 5 frames)
            prediction_buffer.append(prediction)
            if len(prediction_buffer) > 5:
                prediction_buffer.pop(0)

            # Get majority vote
            smoothed_prediction = max(set(prediction_buffer), 
                                     key=prediction_buffer.count)

            # Add to text only if hand is still, prediction changed AND confidence is high
            # ROI model is more confident, so we can use lower threshold (0.60 vs 0.75)
            confidence_threshold = 0.45 if use_roi else 0.60
            if (smoothed_prediction != last_prediction and confidence > confidence_threshold and 
                stillness_count >= STILLNESS_THRESHOLD):
                last_prediction = smoothed_prediction
                current_line += smoothed_prediction
                print(f"Detected: {smoothed_prediction} (confidence: {confidence:.2f})")
                stillness_count = 0  # Reset counter after detection

            # Draw hand bounding box
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
            
            # Draw hand landmarks
            for lm in landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            # Draw info
            cv2.putText(frame, f"Prediction: {smoothed_prediction}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {confidence:.2f}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        else:
            cv2.putText(frame, "No hand detected", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            prediction_buffer = []
            last_prediction = None
            last_landmarks = None
            stillness_count = 0

    except Exception as e:
        cv2.putText(frame, f"Error: {str(e)[:30]}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Draw text box in lower right with recognized text
    # Text box dimensions
    text_box_width = 350
    text_box_height = 160
    text_box_x = w - text_box_width - 20
    text_box_y = h - text_box_height - 20
    
    # Draw dark background for text box
    cv2.rectangle(frame, (text_box_x, text_box_y), (w - 20, h - 20), (0, 0, 0), -1)
    # Draw border
    cv2.rectangle(frame, (text_box_x, text_box_y), (w - 20, h - 20), (0, 255, 255), 2)
    
    # Display label
    cv2.putText(frame, "Recognized Text:", 
               (text_box_x + 10, text_box_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    
    # Display text lines (show last 2 saved lines + current line)
    all_display_lines = recognized_lines[-2:] + [current_line]
    for i, line in enumerate(all_display_lines[-3:]):
        # Current line in green, previous lines in white
        text_color = (0, 255, 0) if i == len(all_display_lines[-3:]) - 1 else (255, 255, 255)
        cv2.putText(frame, line, 
                   (text_box_x + 10, text_box_y + 60 + (i * 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

    # Instructions
    cv2.putText(frame, "ESC: quit | ENTER: save line | c: clear all", 
               (10, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    # Stillness indicator
    if results.hand_landmarks:
        stillness_percent = int((stillness_count / STILLNESS_THRESHOLD) * 100)
        color = (0, 255, 0) if stillness_percent >= 100 else (0, 255, 255)
        cv2.putText(frame, f"Stillness: {min(stillness_percent, 100)}%", 
                   (10, h - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Show frame
    cv2.imshow('ASL Recognition', frame)

    # Keyboard input
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        print("\nQuitting...")
        break
    elif key == 13:  # ENTER key
        if current_line:
            recognized_lines.append(current_line)
            print(f"Line saved: {current_line}")
            current_line = ""
        print("New line started")
    elif key == ord('c'):
        recognized_lines = []
        current_line = ""
        print("All text cleared")

cap.release()
cv2.destroyAllWindows()

# Print final output
if recognized_lines or current_line:
    print("\nFinal text:")
    for line in recognized_lines:
        print(f"  {line}")
    if current_line:
        print(f"  {current_line} (unsaved)")
