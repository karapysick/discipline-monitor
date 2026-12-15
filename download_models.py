"""Download the large SFace model from the official OpenCV Zoo source."""

from __future__ import annotations

import hashlib
import pathlib
import urllib.request


URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
DESTINATION = pathlib.Path(__file__).parent / "models" / "face_recognition_sface.onnx"
SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if DESTINATION.exists() and sha256(DESTINATION) == SHA256:
        print(f"Already verified: {DESTINATION}")
        return

    temporary = DESTINATION.with_suffix(".onnx.download")
    try:
        urllib.request.urlretrieve(URL, temporary)
        actual = sha256(temporary)
        if actual != SHA256:
            raise RuntimeError(f"SHA256 mismatch: expected {SHA256}, received {actual}")
        temporary.replace(DESTINATION)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Downloaded and verified: {DESTINATION}")


if __name__ == "__main__":
    main()
