from pathlib import Path
import sys
import cv2
from insightface.app import FaceAnalysis


def main(image_path: str) -> None:
    image_file = Path(image_path)

    if not image_file.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_file}")

    img = cv2.imread(str(image_file))
    if img is None:
        raise FileNotFoundError(f"OpenCV could not read image: {image_file}")

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"])
    app.prepare(ctx_id=0, det_size=(640, 640))  # change to -1 if needed

    faces = app.get(img)

    print(f"\nDetected faces: {len(faces)}")
    for i, face in enumerate(faces, start=1):
        print(f"\nFace {i}")
        print("bbox:", face.bbox)
        print("kps:", face.kps)
        print("det_score:", face.det_score)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python scripts/test_insightface_detection.py <path_to_image>"
        )

    main(sys.argv[1])