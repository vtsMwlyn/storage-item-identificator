# Run these code in Google Colaboratory
# https://colab.research.google.com/drive/1iB8PpK0MagTGn8wL9pAwypBQU3KGkBsd?usp=sharing

# Minjem NVIDIA (tapi kadang bisa kadang ngga)
!nvidia-smi

# Masukin konten gdrive ke project
from google.colab import drive
drive.mount('/content/gdrive')

# Setting main directory (disesuaikan sama gdrive-mu, make sure direktorinya ke suatu folder yang di dalamnya ada folder image, folder label, dan file config.yaml)
ROOT_DIR = '/content/gdrive/MyDrive/Daigaku no Fairu/Purojekuto/Project AI x Computer Vision in IoT/KonpyuutaBishonPurojekuto'

# Install ultralytics buat import library
!pip install ultralytics

# import library
import os
from ultralytics import YOLO
import cv2

# Pilih dan load model (sesuaikan sama versi YOLO yang mau dipake)
model = YOLO("yolov8n.yaml")
# model = YOLO("yolov6n.yaml")

# Training
results = model.train(data=os.path.join(ROOT_DIR, "config.yaml"), epochs=250)

# Save hasil training (make sure direktorinya sama kayak di ROOT_DIR)
import locale
locale.getpreferredencoding = lambda: "UTF-8"
!scp -r /content/runs '/content/gdrive/MyDrive/Daigaku no Fairu/Purojekuto/Project AI x Computer Vision in IoT/KonpyuutaBishonPurojekuto'
