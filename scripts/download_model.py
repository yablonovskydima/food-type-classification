"""Download the released ONNX models into checkpoints/<experiment>/onnx/model.onnx."""

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/yablonovskydima/food-type-classification/releases/download/v1.0"
MODELS = {
    "resnet18_scratch": "6ef2823407f5f4da797d64f562e05c6bb7b67658ac07893c9fe6d877774c7fbc",
    "resnet18_pretrained": "d75ba359f647e296800f70ad626505a31c9dbf90cf227384e570c865654b7179",
}


def model_path(name: str) -> Path:
    return ROOT / "checkpoints" / name / "onnx" / "model.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, force: bool) -> None:
    destination = model_path(name)
    if destination.exists() and not force:
        if sha256(destination) == MODELS[name]:
            print(f"{name}: already downloaded ({destination})")
        else:
            print(f"{name}: kept the local model, it differs from the release (--force replaces)")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    url = f"{RELEASE_URL}/{name}.onnx"
    print(f"{name}: downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        if sha256(partial) != MODELS[name]:
            raise ValueError(f"Checksum mismatch for {url}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{name}: saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the released Food-11 ONNX models")
    parser.add_argument("--model", choices=sorted(MODELS), action="append", help="Default: all")
    parser.add_argument("--force", action="store_true", help="Replace existing local models")
    options = parser.parse_args(args)
    try:
        for name in options.model or MODELS:
            download(name, options.force)
    except urllib.error.HTTPError as error:
        print(
            f"Download failed: {error}. Is the release published and the repository public?",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
