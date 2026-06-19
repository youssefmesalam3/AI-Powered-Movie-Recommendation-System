# Emotion Test Images

This folder contains labeled images used to evaluate facial emotion detection.

## Structure

Put images into these folders:

- `angry/`
- `disgust/`
- `fear/`
- `happy/`
- `neutral/`
- `sad/`
- `surprise/`

## How To Collect Quickly

Use the webcam collector:

```bash
python tools/collect_emotion_test_images.py
```

It will guide you through each emotion and save captured images into the correct class folder.

## How To Evaluate

```bash
python tools/evaluate_emotion_accuracy.py
```

The script prints:

- overall accuracy
- per-class accuracy
- confusion matrix
- low-confidence / wrong predictions
