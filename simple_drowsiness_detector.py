import cv2
import numpy as np
import time
import threading
import pygame
import os

class SimpleDrowsinessDetector:
    def __init__(self):
        """Initialize the simple drowsiness detector using OpenCV's built-in face detection"""
        # Load OpenCV's built-in face cascade classifier
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Drowsiness detection parameters
        self.eye_closed_frames = 0
        self.eye_closed_threshold = 10  # frames
        self.last_eye_detection_time = time.time()
        self.eye_detection_timeout = 2.0  # seconds
        
    def detect_eyes(self, frame, face_roi):
        """Detect eyes in the face region"""
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        eyes = self.eye_cascade.detectMultiScale(gray_face, 1.1, 3)
        return eyes
    
    def detect_drowsiness(self, frame):
        """Detect drowsiness using simple eye detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        drowsy = False
        eye_count = 0
        
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]
            
            # Detect eyes in the face
            eyes = self.detect_eyes(frame, face_roi)
            eye_count = len(eyes)
            
            # Draw face rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Draw eye rectangles
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 2)
            
            break  # Only process the first face
        
        # Simple drowsiness logic: if no eyes detected for too long, consider drowsy
        current_time = time.time()
        
        if eye_count < 2:  # Less than 2 eyes detected
            if current_time - self.last_eye_detection_time > self.eye_detection_timeout:
                self.eye_closed_frames += 1
                if self.eye_closed_frames > self.eye_closed_threshold:
                    drowsy = True
        else:
            self.eye_closed_frames = 0
            self.last_eye_detection_time = current_time
        
        return drowsy, eye_count
    
    def draw_landmarks(self, frame):
        """Draw detection results on frame"""
        return frame

