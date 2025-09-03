import cv2
import dlib
import numpy as np
import math
import os

class DrowsinessDetector:
    def __init__(self):
        """Initialize the drowsiness detector"""
        self.face_detector = dlib.get_frontal_face_detector()
        
        # Download the shape predictor if it doesn't exist
        self.shape_predictor_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(self.shape_predictor_path):
            print("Downloading facial landmarks predictor...")
            self.download_shape_predictor()
        
        self.shape_predictor = dlib.shape_predictor(self.shape_predictor_path)
        
        # Drowsiness thresholds
        self.EAR_THRESHOLD = 0.25  # Eye Aspect Ratio threshold
        self.MAR_THRESHOLD = 0.5   # Mouth Aspect Ratio threshold
        self.CONSECUTIVE_FRAMES = 3  # Number of consecutive frames for drowsiness
        
        # Frame counters
        self.ear_counter = 0
        self.mar_counter = 0
        
    def download_shape_predictor(self):
        """Download the dlib shape predictor file"""
        import urllib.request
        
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        filename = "shape_predictor_68_face_landmarks.dat.bz2"
        
        try:
            print("Downloading shape predictor... This may take a few minutes.")
            urllib.request.urlretrieve(url, filename)
            
            # Extract the bz2 file
            import bz2
            with bz2.BZ2File(filename, 'rb') as source:
                with open(self.shape_predictor_path, 'wb') as target:
                    target.write(source.read())
            
            # Remove the bz2 file
            os.remove(filename)
            print("Shape predictor downloaded successfully!")
            
        except Exception as e:
            print(f"Error downloading shape predictor: {e}")
            print("Please manually download shape_predictor_68_face_landmarks.dat from:")
            print("http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            print("Extract it and place it in the project directory.")
    
    def get_eye_aspect_ratio(self, eye_landmarks):
        """Calculate Eye Aspect Ratio (EAR)"""
        # Calculate distances between vertical eye landmarks
        A = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        B = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Calculate distance between horizontal eye landmarks
        C = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        
        # Calculate EAR
        ear = (A + B) / (2.0 * C)
        return ear
    
    def get_mouth_aspect_ratio(self, mouth_landmarks):
        """Calculate Mouth Aspect Ratio (MAR)"""
        # Calculate distances between vertical mouth landmarks
        A = np.linalg.norm(mouth_landmarks[2] - mouth_landmarks[10])
        B = np.linalg.norm(mouth_landmarks[4] - mouth_landmarks[8])
        
        # Calculate distance between horizontal mouth landmarks
        C = np.linalg.norm(mouth_landmarks[0] - mouth_landmarks[6])
        
        # Calculate MAR
        mar = (A + B) / (2.0 * C)
        return mar
    
    def get_landmarks(self, frame, face):
        """Get facial landmarks for a detected face"""
        landmarks = self.shape_predictor(frame, face)
        landmarks_points = np.array([[p.x, p.y] for p in landmarks.parts()])
        return landmarks_points
    
    def detect_drowsiness(self, frame):
        """Detect drowsiness in the frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector(gray)
        
        drowsy = False
        eye_ratio = 0
        mouth_ratio = 0
        
        for face in faces:
            landmarks = self.get_landmarks(gray, face)
            
            # Get eye landmarks (left and right eyes)
            left_eye = landmarks[36:42]   # Left eye landmarks
            right_eye = landmarks[42:48]  # Right eye landmarks
            
            # Get mouth landmarks
            mouth = landmarks[48:68]      # Mouth landmarks
            
            # Calculate eye aspect ratios
            left_ear = self.get_eye_aspect_ratio(left_eye)
            right_ear = self.get_eye_aspect_ratio(right_eye)
            eye_ratio = (left_ear + right_ear) / 2.0
            
            # Calculate mouth aspect ratio
            mouth_ratio = self.get_mouth_aspect_ratio(mouth)
            
            # Check for drowsiness
            if eye_ratio < self.EAR_THRESHOLD:
                self.ear_counter += 1
            else:
                self.ear_counter = 0
            
            if mouth_ratio > self.MAR_THRESHOLD:
                self.mar_counter += 1
            else:
                self.mar_counter = 0
            
            # Determine if drowsy
            if self.ear_counter >= self.CONSECUTIVE_FRAMES or self.mar_counter >= self.CONSECUTIVE_FRAMES:
                drowsy = True
            
            break  # Only process the first face
        
        return drowsy, eye_ratio, mouth_ratio
    
    def draw_landmarks(self, frame):
        """Draw facial landmarks on the frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector(gray)
        
        for face in faces:
            landmarks = self.get_landmarks(gray, face)
            
            # Draw face rectangle
            x, y, w, h = face.left(), face.top(), face.width(), face.height()
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw eye landmarks
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            for point in left_eye:
                cv2.circle(frame, tuple(point), 2, (255, 0, 0), -1)
            
            for point in right_eye:
                cv2.circle(frame, tuple(point), 2, (255, 0, 0), -1)
            
            # Draw mouth landmarks
            mouth = landmarks[48:68]
            for point in mouth:
                cv2.circle(frame, tuple(point), 2, (0, 0, 255), -1)
            
            # Draw eye rectangles
            left_eye_rect = cv2.boundingRect(left_eye)
            right_eye_rect = cv2.boundingRect(right_eye)
            
            cv2.rectangle(frame, 
                         (left_eye_rect[0], left_eye_rect[1]), 
                         (left_eye_rect[0] + left_eye_rect[2], left_eye_rect[1] + left_eye_rect[3]), 
                         (255, 0, 0), 1)
            
            cv2.rectangle(frame, 
                         (right_eye_rect[0], right_eye_rect[1]), 
                         (right_eye_rect[0] + right_eye_rect[2], right_eye_rect[1] + right_eye_rect[3]), 
                         (255, 0, 0), 1)
            
            break  # Only process the first face
        
        return frame
