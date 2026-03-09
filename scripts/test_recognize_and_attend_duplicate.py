from __future__ import annotations

import json
from pathlib import Path

import requests

API_BASE_URL = "http://localhost:8000"
ENDPOINT = f"{API_BASE_URL}/recognitions/recognize-and-attend"

# Update this path to a real enrolled test image in your project
TEST_IMAGE_PATH = Path("test_images/face1.jpg")


def post_image() -> requests.Response:
    with TEST_IMAGE_PATH.open("rb") as image_file:
        files = {
            "file": (TEST_IMAGE_PATH.name, image_file, "image/jpeg"),
        }
        return requests.post(ENDPOINT, files=files, timeout=60)


def print_response(title: str, response: requests.Response) -> None:
    print("=" * 80)
    print(title)
    print("STATUS CODE:", response.status_code)
    print("=" * 80)

    try:
        payload = response.json()
        print(json.dumps(payload, indent=2))
    except Exception:
        print(response.text)


def main() -> None:
    if not TEST_IMAGE_PATH.exists():
        raise FileNotFoundError(f"Test image not found: {TEST_IMAGE_PATH}")

    first_response = post_image()
    print_response("FIRST REQUEST", first_response)

    second_response = post_image()
    print_response("SECOND REQUEST", second_response)


if __name__ == "__main__":
    main()