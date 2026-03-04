import os
import sys
import subprocess
import tempfile

print("Masked-Scheduler...")
# Install required packages
try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python"])
except Exception as e:
    print(f"Warning: Failed to install opencv-python: {e}")
    print("You may need to install it manually with: pip install opencv-python")

print("Installation complete!")
