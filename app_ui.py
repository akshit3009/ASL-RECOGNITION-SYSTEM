"""
ASL Recognition UI - Multi-screen application with tkinter
Screens: Main Menu -> Recognition -> Credits
"""

import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk
import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MPImage
import mediapipe as mp
import joblib
import threading
import random

# ============= Load Models =============
try:
    model = joblib.load("model_roi.pkl")
    scaler = joblib.load("scaler_roi.pkl")
    use_roi = True
    print("✓ ROI Model loaded!")
except FileNotFoundError:
    try:
        model = joblib.load("model.pkl")
        scaler = joblib.load("scaler.pkl")
        use_roi = False
        print("⚠ Using standard model")
    except FileNotFoundError:
        print("✗ No models found!")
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
    print("✓ MediaPipe initialized!")
except Exception as e:
    print(f"✗ Error: {e}")
    exit()

# ============= Global Variables =============
recognized_lines = []
current_line = ""
last_prediction = None
prediction_buffer = []
last_landmarks = None
stillness_count = 0
STILLNESS_THRESHOLD = 15
MOVEMENT_THRESHOLD = 0.02
is_running = False
cap = None

# ============= Main Window Setup =============
root = tk.Tk()
root.title("🤖 ASL Recognition Software")
root.geometry("1200x750")
root.configure(bg="#1e1e1e")

# Container for screens
container = tk.Frame(root, bg="#1e1e1e")
container.pack(side="top", fill="both", expand=True)
container.grid_rowconfigure(0, weight=1)
container.grid_columnconfigure(0, weight=1)

frames = {}

# ============= SCREEN 1: Main Menu =============
class MainMenuScreen(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent, bg="#001a4d")
        self.controller = controller
        
        # Title
        title = tk.Label(self, text="ASL\nRECOGNITION\nSOFTWARE", 
                        font=("Arial", 48, "bold"), fg="white", bg="#001a4d")
        title.pack(pady=40)
        
        # Buttons frame
        btn_frame = tk.Frame(self, bg="#001a4d")
        btn_frame.pack(pady=20)
        
        start_btn = tk.Button(btn_frame, text="START", font=("Arial", 16, "bold"),
                             bg="white", fg="#001a4d", width=20, height=2,
                             command=lambda: controller.show_frame(RecognitionScreen))
        start_btn.pack(pady=10)
        
        credits_btn = tk.Button(btn_frame, text="CREDITS", font=("Arial", 16, "bold"),
                               bg="white", fg="#001a4d", width=20, height=2,
                               command=lambda: controller.show_frame(CreditsScreen))
        credits_btn.pack(pady=10)
        
        quit_btn = tk.Button(btn_frame, text="QUIT", font=("Arial", 16, "bold"),
                            bg="white", fg="#001a4d", width=20, height=2,
                            command=root.quit)
        quit_btn.pack(pady=10)

# ============= SCREEN 2: Recognition Screen =============
class RecognitionScreen(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent, bg="#FFFACD")
        self.controller = controller
        
        # Main container with light yellow background
        main_frame = tk.Frame(self, bg="#FFFACD")
        main_frame.pack(fill="both", expand=True)
        
        # Top section: Camera + Right panel
        top_frame = tk.Frame(main_frame, bg="#FFFACD")
        top_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Camera feed (left side)
        self.camera_label = tk.Label(top_frame, bg="#000000", width=600, height=480, 
                                    relief=tk.SUNKEN, bd=3)
        self.camera_label.pack(side=tk.LEFT, padx=5)
        
        # Right panel
        right_panel = tk.Frame(top_frame, bg="#FFFACD")
        right_panel.pack(side=tk.RIGHT, fill="both", expand=True, padx=10)
        
        # ASL Reference Image
        ref_frame = tk.LabelFrame(right_panel, text="THE ASL REFERENCE IMAGE", 
                                 font=("Arial", 10, "bold"), bg="#FFFACD", fg="#000000")
        ref_frame.pack(fill="both", expand=True, pady=10)
        
        self.ref_image_label = tk.Label(ref_frame, bg="white", width=400, height=400)
        self.ref_image_label.pack(padx=5, pady=5)
        
        # Load ASL reference image
        try:
            asl_img = Image.open("ASL.png")
            asl_img.thumbnail((400, 400), Image.Resampling.LANCZOS)
            self.asl_photo = ImageTk.PhotoImage(asl_img)
            self.ref_image_label.config(image=self.asl_photo)
        except:
            self.ref_image_label.config(text="ASL.png not found")
        
        # Instructions (below image)
        instr_label = tk.Label(right_panel, text="INSTRUCTIONS", font=("Arial", 12, "bold"),
                              bg="#FFFACD", fg="#000000")
        instr_label.pack(pady=10)
        
        instr_text = tk.Label(right_panel, 
                             text="Press ESC to back to main\nPress ENTER to move to next line",
                             font=("Arial", 11), bg="#FFFACD", fg="#333333", justify=tk.LEFT,
                             wraplength=200)
        instr_text.pack(pady=5)
        
        # Bottom section: Buttons + Text box + Workings
        button_frame = tk.Frame(main_frame, bg="#FFFACD")
        button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        save_btn = tk.Button(button_frame, text="Save Line (ENTER)", font=("Arial", 10, "bold"),
                            bg="#4CAF50", fg="white", width=15, command=self.save_line)
        save_btn.pack(side=tk.LEFT, padx=5)
        
        back_btn = tk.Button(button_frame, text="Back to Menu (ESC)", font=("Arial", 10, "bold"),
                            bg="#F44336", fg="white", width=15, command=self.go_back)
        back_btn.pack(side=tk.LEFT, padx=5)
        
        # Bottom section: Text box + Workings
        bottom_frame = tk.Frame(main_frame, bg="#FFFACD")
        bottom_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Workings section
        workings_frame = tk.LabelFrame(bottom_frame, text="WORKINGS:", 
                                      font=("Arial", 9, "bold"), bg="#FFFACD", fg="#000000")
        workings_frame.pack(side=tk.LEFT, fill="both", expand=True, padx=5)
        
        workings_text = tk.Label(workings_frame, 
                                text="Bring your hand in front of the camera and\nthen make hand signs according to the\nreference image and make your hand still.\nThe software will put the input in text box.",
                                font=("Arial", 8), bg="#FFFACD", fg="#000000", justify=tk.LEFT)
        workings_text.pack(padx=5, pady=5)
        
        # Text box section
        textbox_frame = tk.LabelFrame(bottom_frame, text="TEXT BOX", 
                                     font=("Arial", 9, "bold"), bg="#FFFACD", fg="#000000")
        textbox_frame.pack(side=tk.RIGHT, fill="both", expand=True, padx=5)
        
        self.text_display = scrolledtext.ScrolledText(textbox_frame, height=4, width=25,
                                                     font=("Courier", 11), bg="#FFFFFF",
                                                     fg="#000000", insertbackground="#000000")
        self.text_display.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Status bar
        self.status_label = tk.Label(main_frame, text="Status: Ready", font=("Arial", 9),
                                    fg="#FF6600", bg="#FFFACD")
        self.status_label.pack(anchor=tk.W, padx=10, pady=5)
    
    def on_enter(self):
        """Called when screen is shown"""
        global is_running, cap
        is_running = True
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        if not cap.isOpened():
            self.status_label.config(text="✗ Cannot open webcam")
            return
        
        self.process_camera()
    
    def on_leave(self):
        """Called when screen is hidden"""
        global is_running, cap
        is_running = False
        if cap:
            cap.release()
    
    def save_line(self):
        global current_line, recognized_lines
        if current_line:
            recognized_lines.append(current_line)
            current_line = ""
        else:
            recognized_lines.append("")
        self.update_text_display()
        self.status_label.config(text="✓ Line saved!")
    
    def go_back(self):
        self.on_leave()
        self.controller.show_frame(MainMenuScreen)
    
    def flash_text_box(self):
        """Flash text box green for 0.2 seconds when letter is detected"""
        self.text_display.config(bg="#00FF00")  # Bright green
        # Reset to white after 200ms
        self.after(200, lambda: self.text_display.config(bg="#FFFFFF"))
    
    def process_camera(self):
        global current_line, last_prediction, prediction_buffer, last_landmarks, stillness_count, is_running
        
        if not is_running:
            return
        
        try:
            success, frame = cap.read()
            if not success:
                self.after(10, self.process_camera)
                return
            
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect hand landmarks
            image = MPImage(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = landmarker.detect(image)
            
            if results.hand_landmarks:
                landmarks = results.hand_landmarks[0]
                
                # Check stillness
                is_still = True
                if last_landmarks is not None:
                    max_movement = 0
                    for curr_lm, last_lm in zip(landmarks, last_landmarks):
                        movement = ((curr_lm.x - last_lm.x)**2 + (curr_lm.y - last_lm.y)**2)**0.5
                        max_movement = max(max_movement, movement)
                    is_still = max_movement < MOVEMENT_THRESHOLD
                
                if is_still:
                    stillness_count += 1
                else:
                    stillness_count = 0
                
                last_landmarks = landmarks
                
                # Extract bounding box
                x_coords = [lm.x for lm in landmarks]
                y_coords = [lm.y for lm in landmarks]
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)
                
                padding = 0.1
                x_min = max(0, int((min_x - padding) * w))
                x_max = min(w, int((max_x + padding) * w))
                y_min = max(0, int((min_y - padding) * h))
                y_max = min(h, int((max_y + padding) * h))
                
                # Extract features
                landmark_list = []
                if use_roi:
                    bbox_width = max_x - min_x
                    bbox_height = max_y - min_y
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
                    for lm in landmarks:
                        landmark_list.extend([lm.x, lm.y, lm.z])
                
                # Predict
                landmark_array = np.array([landmark_list])
                landmark_scaled = scaler.transform(landmark_array)
                prediction = model.predict(landmark_scaled)[0]
                prediction_proba = model.predict_proba(landmark_scaled)[0]
                confidence = np.max(prediction_proba)
                
                prediction_buffer.append(prediction)
                if len(prediction_buffer) > 5:
                    prediction_buffer.pop(0)
                
                smoothed_prediction = max(set(prediction_buffer), key=prediction_buffer.count)
                
                confidence_threshold = 0.45 if use_roi else 0.60
                if (smoothed_prediction != last_prediction and confidence > confidence_threshold and 
                    stillness_count >= STILLNESS_THRESHOLD):
                    last_prediction = smoothed_prediction
                    current_line += smoothed_prediction
                    self.update_text_display()
                    self.flash_text_box()  # Flash text box on detection
                    self.status_label.config(text=f"✓ Detected: {smoothed_prediction} ({confidence:.2f})")
                    stillness_count = 0
                
                # Draw landmarks (normal)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 3)
                for lm in landmarks:
                    x_lm, y_lm = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (x_lm, y_lm), 5, (0, 255, 0), -1)
                
                # Draw info
                cv2.putText(frame, f"Prediction: {smoothed_prediction}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Confidence: {confidence:.2f}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                stillness_percent = min(int((stillness_count / STILLNESS_THRESHOLD) * 100), 100)
                color = (0, 255, 0) if stillness_percent >= 100 else (0, 255, 255)
                cv2.putText(frame, f"Stillness: {stillness_percent}%", 
                           (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            else:
                cv2.putText(frame, "No hand detected", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                prediction_buffer = []
                last_prediction = None
                last_landmarks = None
                stillness_count = 0
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (600, 480))
            image = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image)
            self.camera_label.config(image=photo)
            self.camera_label.image = photo
            
        except Exception as e:
            self.status_label.config(text=f"Error: {str(e)[:40]}")
        
        if is_running:
            self.after(10, self.process_camera)
    
    def update_text_display(self):
        self.text_display.config(state=tk.NORMAL)
        self.text_display.delete(1.0, tk.END)
        display_text = "\n".join(recognized_lines)
        if display_text and current_line:
            display_text += "\n"
        display_text += current_line
        self.text_display.insert(1.0, display_text)
        self.text_display.config(state=tk.DISABLED)

# ============= SCREEN 3: Credits Screen =============
class CreditsScreen(tk.Frame):
    def __init__(self, parent, controller):
        tk.Frame.__init__(self, parent, bg="#000000")
        self.controller = controller
        
        # Main frame
        main_frame = tk.Frame(self, bg="#000000")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Title
        title = tk.Label(main_frame, text="CREDITS", font=("Arial", 40, "bold"),
                        fg="#FFD700", bg="#000000")
        title.pack(pady=30)
        
        # Credits content
        credits_content = tk.Label(main_frame, 
                                  text="Akshit Bisht\nYutish\nAbhishek\nPushkar",
                                  font=("Arial", 18), fg="white", bg="#000000",
                                  justify=tk.CENTER)
        credits_content.pack(pady=50, expand=True)
        
        # Back button
        back_btn = tk.Button(main_frame, text="< BACK", font=("Arial", 14, "bold"),
                            bg="#FFD700", fg="#000000", width=20,
                            command=lambda: controller.show_frame(MainMenuScreen))
        back_btn.pack(pady=30)

# ============= Controller =============
class AppController(tk.Frame):
    def __init__(self, parent):
        tk.Frame.__init__(self, parent)
        self.frames = {}
        
        for F in (MainMenuScreen, RecognitionScreen, CreditsScreen):
            frame = F(container, self)
            self.frames[F] = frame
            frame.grid(row=0, column=0, sticky="nsew")
        
        self.show_frame(MainMenuScreen)
        
        # Bind keys to root window
        root.bind("<Escape>", self.on_esc)
        root.bind("<Return>", self.on_enter)
        root.focus()
    
    def show_frame(self, cont):
        if cont == RecognitionScreen and hasattr(self.frames[RecognitionScreen], 'on_leave'):
            # Clean up previous screen
            for frame in self.frames.values():
                if hasattr(frame, 'on_leave'):
                    frame.on_leave()
        
        frame = self.frames[cont]
        frame.tkraise()
        root.focus()
        
        if cont == RecognitionScreen and hasattr(frame, 'on_enter'):
            frame.on_enter()
    
    def on_esc(self, event):
        try:
            current_frame = self.frames[RecognitionScreen]
            if current_frame.winfo_viewable():
                print("ESC pressed - going back to main menu")
                current_frame.on_leave()
                self.show_frame(MainMenuScreen)
        except Exception as e:
            print(f"Error on ESC: {e}")
    
    def on_enter(self, event):
        global current_line, recognized_lines
        try:
            current_frame = self.frames[RecognitionScreen]
            if current_frame.winfo_viewable():
                print("ENTER pressed - saving line")
                if current_line:
                    recognized_lines.append(current_line)
                    current_line = ""
                else:
                    recognized_lines.append("")
                current_frame.update_text_display()
                current_frame.status_label.config(text="✓ Line saved!")
        except Exception as e:
            print(f"Error on ENTER: {e}")

# ============= Run App =============
controller = AppController(container)
controller.grid(row=0, column=0, sticky="nsew")
container.grid_rowconfigure(0, weight=1)
container.grid_columnconfigure(0, weight=1)

try:
    root.mainloop()
except KeyboardInterrupt:
    pass
finally:
    if cap:
        cap.release()
    print("\nApp closed!")
