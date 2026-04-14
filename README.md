# 🤖 ASL Sign Recognition Software

Real-time American Sign Language (A-Z) recognition using computer vision and machine learning.

## 📋 Requirements

- **Python 3.8+**
- **Webcam** (HD recommended, 1280×720+)
- **8GB RAM** (minimum)
- **Modern CPU** (Intel i5/AMD Ryzen 5 or better)

---

## 🚀 Quick Start

### 1️⃣ Install Python Dependencies

```bash
pip install -r requirements.txt
```

**What gets installed:**
- `opencv-python` - Camera & video processing
- `mediapipe` - Hand landmark detection
- `scikit-learn` - Machine learning model
- `joblib` - Model loading
- `pandas` - Data handling
- `numpy` - Numerical operations
- `Pillow` - Image display

### 2️⃣ Run the Application

```bash
python app_ui.py
```

### 3️⃣ Use the Application

**Main Menu Screen:**
- Click **START** → Begin recognition
- Click **CREDITS** → View project credits
- Click **QUIT** → Exit

**Recognition Screen:**
- Hold your hand in front of camera
- Make ASL signs for letters A-Z
- Keep hand **still** when making sign (stillness meter shows progress)
- Letter appears in text box when recognized ✓

**Controls:**
- **ENTER Key** (or "Save Line" button) → Move to next line
- **ESC Key** (or "Back to Menu" button) → Return to main menu

---

## 📸 How It Works

1. **Detects** your hand in real-time (21 hand landmarks)
2. **Extracts** hand shape features
3. **Normalizes** features to be position-independent
4. **Predicts** which letter it is (A-Z)
5. **Displays** result instantly

**Recognition Tips:**
- ✓ Clear lighting (natural light best)
- ✓ Hand fully visible in frame
- ✓ Hold sign **still** for ~0.5 seconds
- ✓ Use consistent hand position from training
- ✗ Avoid extreme angles
- ✗ Avoid partial hand visibility

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 94% |
| **Response Time** | 40ms |
| **FPS** | 25 |
| **Confidence Threshold** | 45% |

---

## 📁 Files Included

| File | Purpose |
|------|---------|
| `app_ui.py` | Main application with GUI |
| `real_time.py` | Backup terminal-only version |
| `model_roi.pkl` | Trained ML model (~1.2MB) |
| `scaler_roi.pkl` | Feature scaler (~50KB) |
| `hand_landmarker.task` | MediaPipe hand detector (~100MB) |
| `ASL.png` | Reference image for all 26 signs |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

---

## ⚙️ Technical Details

**Model Architecture:**
- **Algorithm:** RandomForest Classifier (200 trees)
- **Features:** 63 ROI-normalized hand landmarks
- **Training Data:** 2,600 images (100 per letter)
- **Framework:** scikit-learn

**Hand Detection:**
- **Detector:** MediaPipe Hand Landmarker
- **Landmarks:** 21 points per hand
- **Coordinates:** X (horizontal), Y (vertical), Z (depth)

**Optimization:**
- Position-invariant (works anywhere in frame)
- Scale-invariant (works for different hand sizes)
- Real-time capable (25 FPS on CPU)

---

## 🐛 Troubleshooting

### **Issue: "No hand detected"**
- Ensure hand is fully visible
- Check lighting
- Move hand closer to camera
- Ensure webcam is working

### **Issue: "Low confidence / words not registering"**
- Keep hand **still** (wait for stillness meter to reach 100%)
- Improve lighting
- Make clear, distinct signs
- Move hand to center of frame

### **Issue: "Webcam not found"**
- Check if another app is using webcam
- Restart the application
- Try unplugging/replugging camera
- Check device permissions

### **Issue: "Application won't start"**
- Verify Python 3.8+ installed: `python --version`
- Reinstall dependencies: `pip install -r requirements.txt --force-reinstall`
- Run with admin privileges

### **Issue: "Very slow / laggy"**
- Close other applications
- Reduce monitor resolution
- Ensure good CPU performance
- Check if GPU is available (would help)

---

## 🎮 Alternative: Terminal Mode

If GUI doesn't work, try terminal version:

```bash
python real_time.py
```

**Controls:**
- Press **ESC** → Quit
- Press **ENTER** → Save line
- Press **c** → Clear all text

---

## 📚 Model Information

**Training Process:**
1. Extracted 21-point hand landmarks from 2,600 images
2. Normalized to ROI (Region of Interest) 
3. Standardized features to 0-1 range
4. Trained 200 decision trees (RandomForest)
5. Achieved 94% accuracy on test set

**Why ROI Normalization?**
- Hand position doesn't matter
- Hand size doesn't matter
- Only hand **shape** is learned

**Real-time Smoothing:**
- Majority vote on last 5 predictions
- Reduces jitter
- Confidence must exceed 45% threshold
- Hand must be still for 15 frames (~0.5s)

---

## 🎯 Use Cases

✓ Sign language learning practice
✓ Accessibility tool
✓ Real-time transcription
✓ Interactive applications
✓ Research & development

---

## 📝 Credits

**Team Members:**
- Akshit Bisht
- Yutish
- Abhishek
- Pushkar

---

## 📄 License

For educational and personal use.

---

## 💡 Future Improvements

- Multi-hand support
- Hand gesture recognition (not just static signs)
- Word prediction/autocomplete
- Mobile app version
- GPU acceleration
- Support for more sign languages

---

## 📞 Support

For issues or questions:
1. Check troubleshooting section above
2. Verify all files are present
3. Ensure Python 3.8+ and all dependencies installed
4. Try terminal version (`real_time.py`)

---

**Enjoy! 🚀**
