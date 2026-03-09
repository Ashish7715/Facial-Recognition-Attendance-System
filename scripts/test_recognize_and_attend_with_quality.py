from __future__ import annotations

import json
from pathlib import Path

import requests

API_BASE_URL = "http://localhost:8000"
ENDPOINT = f"{API_BASE_URL}/recognitions/recognize-and-attend"

TEST_IMAGE_PATH = Path("test_images/face1.jpg")


def main() -> None:
    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE_PATH}")

    with TEST_IMAGE_PATH.open("rb") as image_file:
        files = {"file": (TEST_IMAGE_PATH.name, image_file, "image/jpeg")}
        response = requests.post(ENDPOINT, files=files, timeout=60)

    print("STATUS CODE:", response.status_code)
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()