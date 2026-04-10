import cv2
import numpy as np
from textblob import TextBlob

# Load pre-trained Haar Cascade Classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize video capture (use webcam)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initial values
angle = 0
brightness = 0
crop_factor = 0
PANEL_HEIGHT = 200

print("=== Controls ===")
print("R - Rotate Right | L - Rotate Left")
print("+ - Brightness Up | - - Brightness Down")
print("C - Crop In       | V - Crop Out")
print("0 - Reset All     | Q - Quit")
print("================")

def get_sentiment(people_count, brightness):
    """Generate scene description and analyze with TextBlob"""
    if people_count == 0:
        desc = "No people detected. The scene looks empty and quiet."
    elif people_count == 1:
        desc = "One person detected. The scene looks calm and peaceful."
    elif people_count <= 3:
        desc = "A small group of happy smiling people enjoying together."
    else:
        desc = "A large joyful crowd of people celebrating and having fun!"

    if brightness > 30:
        desc += " The image is bright and cheerful."
    elif brightness < -30:
        desc += " The image looks dark and gloomy."

    blob = TextBlob(desc)
    polarity    = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity

    if polarity > 0.3:
        mood  = "POSITIVE"
        color = (0, 200, 0)       # Green
    elif polarity < -0.1:
        mood  = "NEGATIVE"
        color = (0, 0, 220)       # Red
    else:
        mood  = "NEUTRAL"
        color = (180, 180, 0)     # Yellow

    return desc, polarity, subjectivity, mood, color

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image")
        break

    h, w = frame.shape[:2]

    # === CROP ===
    if crop_factor > 0:
        m = crop_factor
        frame = frame[m:h-m, m:w-m]
        frame = cv2.resize(frame, (w, h))

    # === ROTATE ===
    matrix = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    frame = cv2.warpAffine(frame, matrix, (w, h))

    # === BRIGHTNESS ===
    frame = cv2.convertScaleAbs(frame, alpha=1, beta=brightness)

    # === FACE DETECTION (from your reference code) ===
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, fw, fh) in faces:
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (255, 0, 0), 2)

    # === INFO PANEL (outside/below the webcam frame) ===
    panel = np.zeros((PANEL_HEIGHT, w, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)  # Dark background

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Get TextBlob sentiment
    desc, polarity, subjectivity, mood, mood_color = get_sentiment(len(faces), brightness)

    # Line 1 - People Count
    cv2.putText(panel, f"People Count : {len(faces)}",
                (15, 35), font, 0.7, (255, 0, 0), 2)

    # Line 2 - Controls status
    cv2.putText(panel, f"Rotation: {angle}deg   Brightness: {brightness}   Crop: {crop_factor}px",
                (15, 68), font, 0.52, (200, 200, 200), 1)

    # Line 3 & 4 - Scene description (word wrap)
    words = desc.split()
    line, lines = "", []
    for word in words:
        if len(line + word) < 58:
            line += word + " "
        else:
            lines.append(line.strip())
            line = word + " "
    lines.append(line.strip())

    for i, l in enumerate(lines[:2]):
        cv2.putText(panel, l, (15, 105 + i * 26), font, 0.52, (255, 255, 180), 1)

    # Line 5 - Sentiment mood
    cv2.putText(panel, f"Sentiment : {mood}",
                (15, 162), font, 0.65, mood_color, 2)

    # Line 6 - Polarity & Subjectivity
    cv2.putText(panel, f"Polarity: {polarity:.2f}   Subjectivity: {subjectivity:.2f}",
                (15, 190), font, 0.52, (180, 180, 180), 1)

    # === COMBINE webcam frame + panel ===
    combined = np.vstack([frame, panel])
    cv2.imshow('Face Tracking and Counting', combined)

    # === KEY CONTROLS ===
    key = cv2.waitKey(1) & 0xFF

    if   key == ord('r'): angle -= 10
    elif key == ord('l'): angle += 10
    elif key == ord('+') or key == ord('='): brightness = min(brightness + 10, 100)
    elif key == ord('-'): brightness = max(brightness - 10, -100)
    elif key == ord('c'): crop_factor = min(crop_factor + 10, min(h, w) // 4)
    elif key == ord('v'): crop_factor = max(crop_factor - 10, 0)
    elif key == ord('0'):
        angle = 0
        brightness = 0
        crop_factor = 0
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()