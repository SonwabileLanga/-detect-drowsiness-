#!/usr/bin/env python3
"""
Installation script for Drowsiness Detection System
This script helps install dependencies and set up the system
"""

import subprocess
import sys
import os
import urllib.request
import bz2

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 7):
        print("❌ Python 3.7 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version {version.major}.{version.minor}.{version.micro} is compatible")
    return True

def install_requirements():
    """Install Python requirements"""
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found")
        return False
    
    return run_command(f"{sys.executable} -m pip install -r requirements.txt", "Installing Python packages")

def download_shape_predictor():
    """Download dlib shape predictor if not present"""
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    
    if os.path.exists(predictor_path):
        print("✅ Shape predictor already exists")
        return True
    
    print("🔄 Downloading facial landmarks model...")
    url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    filename = "shape_predictor_68_face_landmarks.dat.bz2"
    
    try:
        print("📥 Downloading compressed model (this may take a few minutes)...")
        urllib.request.urlretrieve(url, filename)
        
        print("📦 Extracting model...")
        with bz2.BZ2File(filename, 'rb') as source:
            with open(predictor_path, 'wb') as target:
                target.write(source.read())
        
        os.remove(filename)
        print("✅ Shape predictor downloaded and extracted successfully")
        return True
        
    except Exception as e:
        print(f"❌ Failed to download shape predictor: {e}")
        print("📝 Manual download instructions:")
        print("1. Go to: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print("2. Download and extract the file")
        print("3. Place 'shape_predictor_68_face_landmarks.dat' in the project directory")
        return False

def create_directories():
    """Create necessary directories"""
    directories = ['templates', 'static/css']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✅ Directory structure created")

def main():
    """Main installation process"""
    print("🚀 Drowsiness Detection System - Installation Script")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("\n❌ Installation failed at requirements step")
        print("💡 Try installing dependencies manually:")
        print("   pip install -r requirements.txt")
        return False
    
    # Download shape predictor
    if not download_shape_predictor():
        print("\n⚠️  Shape predictor download failed")
        print("💡 You can still run the system, but it will try to download it automatically")
    
    print("\n🎉 Installation completed successfully!")
    print("\n📋 Next steps:")
    print("1. Run: python app.py")
    print("2. Open: http://localhost:5000")
    print("3. Click 'Start Camera' to begin monitoring")
    print("\n⚠️  Safety reminder: This is a supplementary tool only!")
    print("   Always practice safe driving habits.")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
