import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # Load YOLOv8 model

cap = cv2.VideoCapture(0)  # Open default webcam

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow("YOLOv8 Real-time Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
