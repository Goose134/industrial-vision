import cv2

print("Поиск доступных камер...\n")

for index in range(5):
    print(f"Проверяем камеру {index}...")

    # DirectShow — часто лучше работает с USB-камерами Windows
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("  Камера не открылась")
        cap.release()
        continue

    success, frame = cap.read()

    if success and frame is not None:
        height, width = frame.shape[:2]
        print(f"  НАЙДЕНА! Разрешение: {width}x{height}")
    else:
        print("  Открылась, но не передаёт кадры")

    cap.release()

print("\nПроверка завершена")