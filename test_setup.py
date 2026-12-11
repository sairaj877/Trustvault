
import cv2
import flask
import numpy
import cryptography
import serial
import ultralytics
import reportlab
from PIL import Image

print("\n================================")
print(" TRUSTVAULT SETUP VERIFICATION")
print("================================")

print("Flask:", flask.__version__ if hasattr(flask, "__version__") else "Installed")
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("Cryptography: Installed")
print("PySerial: Installed")
print("Ultralytics:", ultralytics.__version__)
print("ReportLab: Installed")
print("Pillow: Installed")

print("\nALL IMPORT TESTS PASSED!")
print("TRUSTVAULT ENVIRONMENT READY")
