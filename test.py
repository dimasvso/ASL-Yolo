import time
import cv2
from ultralytics import YOLO

model = YOLO("weight/best.pt")

cap = cv2.VideoCapture(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print(
    "Kamera berhasil dijalankan! Tekan tombol 'q' pada jendela video untuk keluar."
)

prev_time = 0

while cap.isOpened():
  success, frame = cap.read()
  if not success:
    print("Gagal membaca frame dari kamera.")
    break

  frame = cv2.flip(frame, 1)

  results = model(frame, conf=0.6, verbose=False)

  annotated_frame = results[0].plot()

  curr_time = time.time()
  fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
  prev_time = curr_time

  cv2.putText(
      annotated_frame,
      f"FPS: {int(fps)}",
      (15, 30),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (0, 255, 0),
      2,
  )

  cv2.imshow("Hasil Deteksi Bahasa Isyarat - LKS", annotated_frame)

  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()
print("Program ditutup dengan sukses.")