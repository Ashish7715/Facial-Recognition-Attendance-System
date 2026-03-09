# from __future__ import annotations

# from pathlib import Path
# import time

# import cv2
# import requests


# API_URL = "http://127.0.0.1:8000/recognitions/recognize-and-attend"
# OUTPUT_IMAGE = Path("artifacts/webcam_capture.jpg")


# def main() -> None:
#     OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)

#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         raise RuntimeError("Could not open webcam.")

#     print("Webcam opened.")
#     print("Warming up camera for 3 seconds... Please look at the camera.")

#     frame = None

#     try:
#         start = time.time()
#         while time.time() - start < 3:
#             ret, current_frame = cap.read()
#             if not ret:
#                 raise RuntimeError("Failed to read frame from webcam.")
#             frame = current_frame
#             time.sleep(0.05)
#     finally:
#         cap.release()

#     if frame is None:
#         raise RuntimeError("No frame captured from webcam.")

#     cv2.imwrite(str(OUTPUT_IMAGE), frame)
#     print(f"Captured frame saved to: {OUTPUT_IMAGE}")

#     with open(OUTPUT_IMAGE, "rb") as f:
#         files = {"file": (OUTPUT_IMAGE.name, f, "image/jpeg")}
#         response = requests.post(API_URL, files=files, timeout=60)

#     print(f"STATUS CODE: {response.status_code}")
#     print(response.text)


# if __name__ == "__main__":
#     main()

from __future__ import annotations

from pathlib import Path

import cv2
import requests


API_URL = "http://127.0.0.1:8000/recognitions/recognize-and-attend"
OUTPUT_IMAGE = Path("artifacts/webcam_capture.jpg")


def main() -> None:
    OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Webcam opened.")
    print("Press SPACE to capture and send frame.")
    print("Press ESC to exit without sending.")

    captured_frame = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Failed to read frame from webcam.")

            preview = frame.copy()
            cv2.putText(
                preview,
                "SPACE = capture | ESC = exit",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Attendance Camera Test", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                print("Exited without capture.")
                return

            if key == 32:  # SPACE
                captured_frame = frame
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured_frame is None:
        print("No frame captured.")
        return

    cv2.imwrite(str(OUTPUT_IMAGE), captured_frame)
    print(f"Captured frame saved to: {OUTPUT_IMAGE}")

    with open(OUTPUT_IMAGE, "rb") as f:
        files = {"file": (OUTPUT_IMAGE.name, f, "image/jpeg")}
        response = requests.post(API_URL, files=files, timeout=60)

    print(f"STATUS CODE: {response.status_code}")
    print(response.text)


if __name__ == "__main__":
    main()