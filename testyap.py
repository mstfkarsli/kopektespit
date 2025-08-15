import asyncio
import platform
import cv2
from ultralytics import YOLO
import numpy as np

# YOLO modelini yükle (önceden eğitilmiş model kullanılacak)
model = YOLO("kopekmodel.pt")  # YOLOv8 nano model, tarayıcıda hafif bir seçenek

async def main():
    # Webcam'i başlat
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera açılamadı!")
        return

    FPS = 30  # Frame rate kontrolü
    while True:
        # Kamera görüntüsünü al
        ret, frame = cap.read()
        if not ret:
            print("Görüntü alınamadı!")
            break

        # YOLO ile nesne tespiti
        results = model(frame)

        # Tespit edilen nesneleri çiz
        for result in results:
            boxes = result.boxes.xyxy  # Koordinatlar
            confidences = result.boxes.conf  # Güven skorları
            classes = result.boxes.cls  # Sınıf etiketleri

            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = map(int, box)  # Dikdörtgen köşeleri
                label = f"{model.names[int(cls)]}: {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Yeşil dikdörtgen
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Görüntüyü göster (tarayıcıda bu kısım simüle edilecek)
        cv2.imshow("Nesne Tespiti", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # 'q' ile çıkış
            break

        await asyncio.sleep(1.0 / FPS)  # Frame rate kontrolü

if platform.system() == "Emscripten":
    asyncio.ensure_future(main())
else:
    if __name__ == "__main__":
        asyncio.run(main())

# Kamera ve pencereleri kapat
cap.release()
cv2.destroyAllWindows()