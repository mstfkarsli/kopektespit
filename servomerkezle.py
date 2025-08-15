import cv2
from ultralytics import YOLO
import numpy as np
import time
from gpiozero import AngularServo

# Servo ayarları
SERVO_PIN = 18  # Servo'nun bağlı olduğu GPIO pini
servo = AngularServo(SERVO_PIN, min_angle=0, max_angle=180)

# Servo açısını ayarlamak için fonksiyon
def set_servo_angle(angle):
    servo.angle = angle

# YOLO modelini yükle
model = YOLO("kopekmodel.pt")

# Webcam'i başlat
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Kamera açılamadı!")
    exit()

ret, frame = cap.read()
if ret:
    height, width = frame.shape[:2]
    image_center_x = width // 2
else:
    print("Görüntü alınamadı!")
    exit()

# FPS kontrolü
FPS = 5
frame_interval = 1.0 / FPS

current_angle = 90  # Ortada başla

while True:
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        print("Görüntü alınamadı!")
        break

    results = model(frame)

    object_center_x = None

    for result in results:
        boxes = result.boxes.xyxy
        confidences = result.boxes.conf
        classes = result.boxes.cls

        for box, conf, cls in zip(boxes, confidences, classes):
            x1, y1, x2, y2 = map(int, box)
            label = f"{model.names[int(cls)]}: {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if conf > 0.5:
                object_center_x = (x1 + x2) // 2

    if object_center_x is not None:
        delta_x = object_center_x - image_center_x
        angle_change = delta_x // 10
        current_angle += angle_change
        current_angle = max(0, min(180, current_angle))
        set_servo_angle(current_angle)

    cv2.imshow("Nesne Tespiti ve Servo Kontrolü", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    elapsed_time = time.time() - start_time
    time.sleep(max(0, frame_interval - elapsed_time))

cap.release()
cv2.destroyAllWindows()