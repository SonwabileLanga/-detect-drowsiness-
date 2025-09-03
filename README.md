# Drowsiness Detection System

A Flask-based web application that uses computer vision and facial landmark detection to monitor driver drowsiness in real-time. The system detects when a driver is becoming drowsy and plays an alert sound to help prevent accidents.

## Features

- **Real-time Video Monitoring**: Uses your webcam to monitor facial expressions
- **Facial Landmark Detection**: Tracks eye and mouth movements using dlib
- **Drowsiness Detection**: Analyzes Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR)
- **Audio Alerts**: Plays warning sounds when drowsiness is detected
- **Modern Web Interface**: Beautiful, responsive UI with real-time metrics
- **Safety Monitoring**: Continuous monitoring with configurable thresholds

## How It Works

The system uses computer vision techniques to:

1. **Face Detection**: Identifies faces in the video stream using dlib's face detector
2. **Facial Landmarks**: Extracts 68 facial landmark points using dlib's shape predictor
3. **Eye Monitoring**: Calculates Eye Aspect Ratio (EAR) to detect eye closure
4. **Mouth Monitoring**: Calculates Mouth Aspect Ratio (MAR) to detect yawning
5. **Drowsiness Detection**: Triggers alerts when thresholds are exceeded
6. **Audio Alerts**: Plays warning sounds to wake up the driver

## Installation

### Prerequisites

- Python 3.7 or higher
- Webcam
- Internet connection (for downloading facial landmark model)

### Step 1: Clone or Download

Download the project files to your local machine.

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installing dlib might require additional system dependencies:

#### For Windows:
```bash
pip install cmake
pip install dlib
```

#### For macOS:
```bash
brew install cmake
pip install dlib
```

#### For Ubuntu/Linux:
```bash
sudo apt-get install cmake
sudo apt-get install libopenblas-dev liblapack-dev
pip install dlib
```

### Step 3: Run the Application

```bash
python app.py
```

The application will:
1. Download the facial landmark model (if not present)
2. Start the Flask server
3. Open your webcam
4. Launch the web interface

### Step 4: Access the Web Interface

Open your web browser and navigate to:
```
http://localhost:5000
```

## Usage

1. **Start the Camera**: Click "Start Camera" to begin monitoring
2. **Position Yourself**: Sit directly in front of the camera with good lighting
3. **Monitor Status**: Watch the real-time status and metrics
4. **Test Alerts**: Use "Test Alert" to verify audio functionality
5. **Safety Monitoring**: The system will automatically detect drowsiness and play alerts

## Configuration

You can modify the detection thresholds in `drowsiness_detector.py`:

```python
self.EAR_THRESHOLD = 0.25  # Eye Aspect Ratio threshold (lower = more sensitive)
self.MAR_THRESHOLD = 0.5   # Mouth Aspect Ratio threshold (higher = more sensitive)
self.CONSECUTIVE_FRAMES = 3  # Frames needed to trigger alert
```

## File Structure

```
drowsiness-detection-system/
├── app.py                      # Main Flask application
├── drowsiness_detector.py      # Core detection logic
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── templates/
│   └── index.html             # Web interface template
└── static/
    └── css/
        └── style.css          # Styling for the web interface
```

## Technical Details

### Detection Algorithms

- **Eye Aspect Ratio (EAR)**: Measures eye openness using the ratio of vertical to horizontal eye distances
- **Mouth Aspect Ratio (MAR)**: Measures mouth openness to detect yawning
- **Consecutive Frame Analysis**: Requires multiple consecutive frames to trigger alerts (reduces false positives)

### Performance

- **Real-time Processing**: Optimized for real-time video processing
- **Low Latency**: Minimal delay between detection and alert
- **Resource Efficient**: Uses efficient computer vision algorithms

## Safety Disclaimer

⚠️ **IMPORTANT SAFETY NOTICE**

This system is designed as a supplementary safety tool and should **NEVER** be relied upon as the sole method for preventing drowsy driving. Always:

- Take regular breaks during long drives
- Get adequate sleep before driving
- Pull over safely if you feel drowsy
- Use this system only as an additional safety measure

## Troubleshooting

### Common Issues

1. **Camera not working**: Ensure your webcam is connected and not being used by another application
2. **dlib installation fails**: Install cmake and system dependencies first
3. **No face detected**: Ensure good lighting and position yourself directly in front of the camera
4. **Audio not working**: Check your system audio settings and volume

### Performance Issues

- Close other applications using the camera
- Ensure good lighting conditions
- Position yourself directly in front of the camera
- Check that your system meets the minimum requirements

## Contributing

Feel free to contribute to this project by:
- Reporting bugs
- Suggesting new features
- Improving the detection algorithms
- Enhancing the user interface

## License

This project is open source and available under the MIT License.

## Support

For support or questions, please create an issue in the project repository.

---

**Drive Safely!** 🚗💨
