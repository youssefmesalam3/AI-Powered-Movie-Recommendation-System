import argparse
import csv
import random
import urllib.request
from pathlib import Path


LEGEND_URL = "https://raw.githubusercontent.com/muxspace/facial_expressions/master/data/legend.csv"
IMAGE_BASE_URL = "https://raw.githubusercontent.com/muxspace/facial_expressions/master/images"

EMOTION_MAP = {
    "anger": "angry",
    "happiness": "happy",
    "surprise": "surprise",
    "fear": "fear",
    "disgust": "disgust",
    "neutral": "neutral",
    "sadness": "sad",
}

TARGET_CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def ensure_dirs(base_dir: Path):
    for cls in TARGET_CLASSES:
        (base_dir / cls).mkdir(parents=True, exist_ok=True)


def read_legend():
    raw = urllib.request.urlopen(LEGEND_URL, timeout=30).read().decode("utf-8", errors="ignore").splitlines()
    reader = csv.DictReader(raw)
    rows = []
    for row in reader:
        src_emotion = (row.get("emotion") or "").strip().lower()
        dst_emotion = EMOTION_MAP.get(src_emotion)
        image_name = (row.get("image") or "").strip()
        if not dst_emotion or not image_name:
            continue
        rows.append((dst_emotion, image_name))
    return rows


def download_image(url: str, path: Path) -> bool:
    try:
        urllib.request.urlretrieve(url, str(path))
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap labeled emotion test images from a public dataset.")
    parser.add_argument("--base-dir", default="tests/emotion_test_images", help="Output base directory")
    parser.add_argument("--per-class", type=int, default=20, help="Number of images to download per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    base_dir = Path(args.base_dir)
    ensure_dirs(base_dir)

    rows = read_legend()
    by_class = {cls: [] for cls in TARGET_CLASSES}
    for cls, image_name in rows:
        by_class[cls].append(image_name)

    total_downloaded = 0
    for cls in TARGET_CLASSES:
        candidates = by_class.get(cls, [])
        random.shuffle(candidates)
        target_dir = base_dir / cls

        existing = len([p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        needed = max(0, args.per_class - existing)
        if needed == 0:
            print(f"{cls}: already has {existing} images")
            continue

        downloaded = 0
        for image_name in candidates:
            if downloaded >= needed:
                break
            out_name = f"{cls}_{downloaded + existing + 1:03d}.jpg"
            out_path = target_dir / out_name
            if out_path.exists():
                continue

            url = f"{IMAGE_BASE_URL}/{image_name}"
            if download_image(url, out_path):
                downloaded += 1
                total_downloaded += 1

        print(f"{cls}: downloaded {downloaded}, total now {existing + downloaded}")

    print(f"\nDone. Downloaded {total_downloaded} images.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
