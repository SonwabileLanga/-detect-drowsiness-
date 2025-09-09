from flask import Flask, render_template, Response, jsonify, request
import cv2
import dlib
import numpy as np
import threading
import time
import pygame
import os
from drowsiness_detector import DrowsinessDetector
from ariadne import QueryType, make_executable_schema, graphql_sync
from ariadne.constants import PLAYGROUND_HTML

app = Flask(__name__)

# Initialize drowsiness detector
detector = DrowsinessDetector()

# ---------------------- GraphQL schema (Ariadne) ----------------------
type_defs = """
type Status {
    drowsy: Boolean!
    eyeRatio: Float!
    mouthRatio: Float!
}

type Query {
    status: Status!
}
"""

query = QueryType()

@query.field("status")
def resolve_status(_, info):
    global camera
    if camera is None:
        init_camera()
    success, frame = camera.read()
    if not success:
        return {"drowsy": False, "eyeRatio": 0.0, "mouthRatio": 0.0}
    drowsy, eye_ratio, mouth_ratio = detector.detect_drowsiness(frame)
    return {"drowsy": drowsy, "eyeRatio": float(eye_ratio), "mouthRatio": float(mouth_ratio)}

schema = make_executable_schema(type_defs, query)

# Global variables for camera and alert
camera = None
alert_playing = False
last_alert_time = 0
alert_cooldown = 3  # seconds between alerts

def init_camera():
    """Initialize camera"""
    global camera
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def play_alert():
    """Play alert sound"""
    global alert_playing, last_alert_time
    
    current_time = time.time()
    if not alert_playing and (current_time - last_alert_time) > alert_cooldown:
        alert_playing = True
        last_alert_time = current_time
        
        # Play alert sound in a separate thread
        def play_sound():
            pygame.mixer.init()
            # Create a simple beep sound
            frequency = 1000  # Hz
            duration = 0.5  # seconds
            sample_rate = 22050
            frames = int(duration * sample_rate)
            arr = np.sin(2 * np.pi * frequency * np.linspace(0, duration, frames))
            arr = (arr * 32767).astype(np.int16)
            sound = pygame.sndarray.make_sound(arr)
            sound.play()
            time.sleep(duration)
            global alert_playing
            alert_playing = False
        
        thread = threading.Thread(target=play_sound)
        thread.daemon = True
        thread.start()

def generate_frames():
    """Generate video frames with drowsiness detection"""
    global camera
    
    if camera is None:
        init_camera()
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Detect drowsiness
        drowsy, eye_ratio, mouth_ratio = detector.detect_drowsiness(frame)
        
        # Draw face landmarks and drowsiness indicators
        frame = detector.draw_landmarks(frame)
        
        # Add status text
        status_color = (0, 0, 255) if drowsy else (0, 255, 0)
        status_text = "DROWSY! ALERT!" if drowsy else "AWAKE"
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        
        # Add eye and mouth ratios
        cv2.putText(frame, f"Eye Ratio: {eye_ratio:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Mouth Ratio: {mouth_ratio:.2f}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Play alert if drowsy
        if drowsy:
            play_alert()
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Get current drowsiness status"""
    if camera is None:
        return jsonify({'drowsy': False, 'eye_ratio': 0, 'mouth_ratio': 0})
    
    success, frame = camera.read()
    if not success:
        return jsonify({'drowsy': False, 'eye_ratio': 0, 'mouth_ratio': 0})
    
    drowsy, eye_ratio, mouth_ratio = detector.detect_drowsiness(frame)
    return jsonify({
        'drowsy': drowsy,
        'eye_ratio': eye_ratio,
        'mouth_ratio': mouth_ratio
    })

@app.route('/test_alert')
def test_alert():
    """Test alert sound"""
    play_alert()
    return jsonify({'status': 'Alert played'})

# ---------------------- GraphQL Routes ----------------------
@app.route('/graphql', methods=['GET'])
def graphql_playground():
    return PLAYGROUND_HTML, 200

@app.route('/graphql', methods=['POST'])
def graphql_server():
    data = request.get_json()
    success, result = graphql_sync(
        schema,
        data,
        context_value={'request': request},
        debug=app.debug
    )
    status_code = 200 if success else 400
    return jsonify(result), status_code

if __name__ == '__main__':
    # Initialize pygame mixer for audio
    pygame.mixer.init()
    
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static/css', exist_ok=True)
    
    print("Starting Drowsiness Detection System...")
    print("Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
