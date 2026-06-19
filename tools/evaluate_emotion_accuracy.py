import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from processing.emotion_service import emotion_service, EmotionServiceError


EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_images(base_dir: Path):
    samples = []
    for emotion in EMOTIONS:
        folder = base_dir / emotion
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                samples.append((emotion, path))
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate local emotion detector accuracy on labeled test images.")
    parser.add_argument(
        "--base-dir",
        default="tests/emotion_test_images",
        help="Base directory with emotion-labeled folders.",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    samples = get_images(base_dir)
    if not samples:
        print(f"No labeled images found in {base_dir}.")
        print("Run: python tools/collect_emotion_test_images.py")
        return 1

    confusion = {true_emotion: defaultdict(int) for true_emotion in EMOTIONS}
    backend_counts = defaultdict(int)
    total = 0
    correct = 0
    failures = []

    for true_emotion, image_path in samples:
        try:
            image_bytes = image_path.read_bytes()
            result = emotion_service.analyze_emotion(image_bytes)
            pred = result.get("dominant_emotion", "unknown")
            backend = result.get("model_backend", "unknown")
            backend_counts[backend] += 1
        except EmotionServiceError as exc:
            pred = "error"
            failures.append((image_path.name, str(exc)))
        except Exception as exc:
            pred = "error"
            failures.append((image_path.name, f"unexpected: {exc}"))

        confusion[true_emotion][pred] += 1
        total += 1
        if pred == true_emotion:
            correct += 1

    accuracy = (correct / total) * 100.0 if total else 0.0
    print("\n=== Emotion Evaluation Report ===")
    print(f"Total samples: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nBackend usage:")
    for backend, count in sorted(backend_counts.items(), key=lambda item: item[0]):
        print(f"- {backend}: {count}")

    print("\nPer-class accuracy:")
    for emotion in EMOTIONS:
        class_total = sum(confusion[emotion].values())
        class_correct = confusion[emotion].get(emotion, 0)
        class_acc = (class_correct / class_total) * 100.0 if class_total else 0.0
        print(f"- {emotion:8s}: {class_acc:6.2f}% ({class_correct}/{class_total})")

    print("\nConfusion matrix (rows=true, cols=pred):")
    header = "true\\pred ".ljust(12) + " ".join(f"{e[:7]:>8s}" for e in EMOTIONS) + f" {'error':>8s}"
    print(header)
    for true_emotion in EMOTIONS:
        row_vals = [confusion[true_emotion].get(pred, 0) for pred in EMOTIONS]
        row_vals.append(confusion[true_emotion].get("error", 0))
        row = f"{true_emotion:10s} " + " ".join(f"{val:8d}" for val in row_vals)
        print(row)

    if failures:
        print("\nFailures:")
        for name, message in failures[:20]:
            print(f"- {name}: {message}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
