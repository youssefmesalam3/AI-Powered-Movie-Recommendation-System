import argparse
import os
import time
from pathlib import Path

import cv2


EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


def ensure_dirs(base_dir: Path) -> None:
    for emotion in EMOTIONS:
        (base_dir / emotion).mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect labeled facial emotion test images from webcam.")
    parser.add_argument(
        "--base-dir",
        default="tests/emotion_test_images",
        help="Base directory containing emotion class folders.",
    )
    parser.add_argument(
        "--per-emotion",
        type=int,
        default=8,
        help="How many images to capture for each emotion.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds between captures.",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    ensure_dirs(base_dir)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return 1

    print("Webcam opened.")
    print("Instructions:")
    print("- Press SPACE to start captures for the shown emotion.")
    print("- During capture, hold that expression naturally.")
    print("- Press Q anytime to quit.")

    try:
        for emotion in EMOTIONS:
            saved = 0
            print(f"\nPrepare expression: {emotion.upper()} ({args.per_emotion} images)")
            print("Press SPACE when ready...")

            waiting = True
            while waiting:
                ok, frame = cap.read()
                if not ok:
                    print("ERROR: Failed to read frame.")
                    return 1

                preview = frame.copy()
                cv2.putText(preview, f"Emotion: {emotion}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                cv2.putText(preview, "Press SPACE to capture, Q to quit", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Emotion Dataset Collector", preview)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return 0
                if key == ord(" "):
                    waiting = False

            while saved < args.per_emotion:
                ok, frame = cap.read()
                if not ok:
                    print("ERROR: Failed to read frame.")
                    return 1

                filename = f"{emotion}_{int(time.time() * 1000)}_{saved + 1}.jpg"
                output_path = base_dir / emotion / filename
                cv2.imwrite(str(output_path), frame)
                saved += 1

                preview = frame.copy()
                cv2.putText(preview, f"Saved {saved}/{args.per_emotion}: {emotion}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Emotion Dataset Collector", preview)
                if (cv2.waitKey(100) & 0xFF) == ord("q"):
                    return 0
                time.sleep(max(0.0, args.delay))

            print(f"Done: {emotion}")

        print("\nCollection complete.")
        return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
