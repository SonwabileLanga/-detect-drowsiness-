from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import time
import threading
import os

app = Flask(__name__)

# Global variables
camera = None
alert_playing = False
last_alert_time = 0
alert_cooldown = 3  # seconds between alerts

def init_camera():
    """Initialize camera"""
    global camera
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Could not open camera")
        return False
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Camera initialized successfully")
    return True

def play_alert():
    """Play alert sound using system beep"""
    global alert_playing, last_alert_time
    
    current_time = time.time()
    if not alert_playing and (current_time - last_alert_time) > alert_cooldown:
        alert_playing = True
        last_alert_time = current_time
        
        # Use system beep (works on macOS)
        def play_sound():
            os.system('afplay /System/Library/Sounds/Glass.aiff')
            time.sleep(1)
            global alert_playing
            alert_playing = False
        
        thread = threading.Thread(target=play_sound)
        thread.daemon = True
        thread.start()

def detect_drowsiness_simple(frame):
    """Simple drowsiness detection using OpenCV's built-in face detection"""
    # Load face and eye cascade classifiers
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    drowsy = False
    eye_count = 0
    
    for (x, y, w, h) in faces:
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Extract face region
        face_roi = frame[y:y+h, x:x+w]
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Detect eyes in the face
        eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 3)
        eye_count = len(eyes)
        
        # Draw eye rectangles
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
        
        # Simple logic: if no eyes detected, consider drowsy
        if eye_count < 1:
            drowsy = True
        
        break  # Only process the first face
    
    return drowsy, eye_count

def generate_frames():
    """Generate video frames with simple drowsiness detection"""
    global camera
    
    if camera is None:
        if not init_camera():
            print("Failed to initialize camera")
            return
    
    while True:
        success, frame = camera.read()
        if not success:
            print("Failed to read frame from camera")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect drowsiness
        drowsy, eye_count = detect_drowsiness_simple(frame)
        
        # Add status text
        status_color = (0, 0, 255) if drowsy else (0, 255, 0)
        status_text = "DROWSY! ALERT!" if drowsy else "AWAKE"
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Add eye count
        cv2.putText(frame, f"Eyes detected: {eye_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Play alert if drowsy
        if drowsy:
            play_alert()
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            print("Failed to encode frame")
            continue
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Main page"""
    return render_template('simple_index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Get current drowsiness status"""
    if camera is None:
        return jsonify({'drowsy': False, 'eye_count': 0})
    
    success, frame = camera.read()
    if not success:
        return jsonify({'drowsy': False, 'eye_count': 0})
    
    drowsy, eye_count = detect_drowsiness_simple(frame)
    return jsonify({
        'drowsy': drowsy,
        'eye_count': eye_count
    })

@app.route('/test_alert')
def test_alert():
    """Test alert sound"""
    play_alert()
    return jsonify({'status': 'Alert played'})

@app.route('/debug')
def debug():
    """Debug page"""
    return render_template('debug_index.html')

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    
    print("Starting Simple Drowsiness Detection System...")
    print("Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

