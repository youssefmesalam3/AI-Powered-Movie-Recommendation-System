"""
processing/emotion_service.py
------------------------------
Facial emotion detection service.

Priority chain:
  1. Google Gemini 2.5 Flash   (if GOOGLE_API_KEY is set)
  2. FER+ ONNX via OpenCV      (if opencv-python is installed – no API key)

Public API:
  emotion_service.analyze(image_bytes) -> dict
  EmotionServiceError (with .code attribute)
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

log = logging.getLogger(__name__)

VALID_EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
MAX_BYTES      = 8 * 1024 * 1024   # 8 MB
GEMINI_MODEL   = "gemini-2.5-flash"
ONNX_LABELS    = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]


# ─────────────────────────────────────────────────────────────────────────────
# Error type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EmotionServiceError(Exception):
    message: str
    code: str = "emotion_analysis_failed"

    def __str__(self) -> str:
        return self.message


# ─────────────────────────────────────────────────────────────────────────────
# Image utilities
# ─────────────────────────────────────────────────────────────────────────────

def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise EmotionServiceError("Image payload is empty.", code="empty_image")
    if len(image_bytes) > MAX_BYTES:
        raise EmotionServiceError("Image exceeds 8 MB limit.", code="image_too_large")
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise EmotionServiceError("Unsupported image format.", code="invalid_image") from exc
    except Exception as exc:
        raise EmotionServiceError("Failed to decode image.", code="image_decode_failed") from exc
    pil.thumbnail((640, 640))
    return np.array(pil)


def _to_jpeg_bytes(image_bytes: bytes) -> bytes:
    img = _decode_image(image_bytes)
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# Score helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_scores(raw: dict[str, Any], dominant: str, conf: float) -> dict[str, float]:
    scores: dict[str, float] = {}
    for e in VALID_EMOTIONS:
        v = raw.get(e, 0.0) if isinstance(raw, dict) else 0.0
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = 0.0
        scores[e] = max(0.0, v)

    if sum(scores.values()) <= 0:
        scores = {e: 0.0 for e in VALID_EMOTIONS}
        scores[dominant] = conf
        others = [e for e in VALID_EMOTIONS if e != dominant]
        share  = max(0.0, 1.0 - conf) / max(1, len(others))
        for e in others:
            scores[e] = share

    total = sum(scores.values()) or 1.0
    return {e: round(scores[e] / total, 4) for e in VALID_EMOTIONS}


def _calibrate(scores: dict[str, float]) -> dict[str, float]:
    c = dict(scores)
    # crying face misread as happy
    if c.get("happy", 0) > 0.50 and c.get("sad", 0) > 0.22:
        shift = min(0.12, c["happy"] * 0.18)
        c["happy"] = max(0.0, c["happy"] - shift)
        c["sad"]   = c.get("sad", 0) + shift
    # neutral over-prediction
    neg = sum(c.get(e, 0) for e in ("sad", "angry", "fear", "disgust"))
    if c.get("neutral", 0) > 0.50 and neg > 0.42:
        shift    = min(0.10, c["neutral"] * 0.15)
        c["neutral"] = max(0.0, c["neutral"] - shift)
        strongest = max(("sad", "angry", "fear", "disgust"), key=lambda e: c.get(e, 0))
        c[strongest] = c.get(strongest, 0) + shift
    # surprise vs fear confusion
    if c.get("surprise", 0) > 0.35 and c.get("fear", 0) > 0.20:
        shift = min(0.06, c["surprise"] * 0.15)
        c["surprise"] = max(0.0, c["surprise"] - shift)
        c["fear"]     = c.get("fear", 0) + shift
    total = sum(c.values()) or 1.0
    return {k: round(v / total, 4) for k, v in c.items()}


def _build_result(scores: dict[str, float], backend: str, warning: str | None = None) -> dict:
    calibrated = _calibrate(scores)
    dominant   = max(calibrated, key=calibrated.__getitem__)
    return {
        "dominant_emotion": dominant,
        "confidence":       calibrated[dominant],
        "scores":           dict(sorted(calibrated.items(), key=lambda kv: kv[1], reverse=True)),
        "model_backend":    backend,
        "model_warning":    warning,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Gemini backend
# ─────────────────────────────────────────────────────────────────────────────

_GEMINI_PROMPT = (
    "You are a facial emotion classifier. Analyse the face in this image. "
    "Return ONLY valid JSON with exactly these keys: "
    "dominant_emotion (string), confidence (float 0-1), scores (object with all "
    "seven emotions as floats 0-1, summing to ~1). "
    "Valid emotions: angry, disgust, fear, happy, neutral, sad, surprise."
)

_HTTP_ERROR_MAP = {
    "api key": "invalid_api_key", "permission": "invalid_api_key",
    "unauth": "invalid_api_key", "403": "invalid_api_key",
    "quota": "quota_exceeded", "rate": "quota_exceeded", "429": "quota_exceeded",
    "timeout": "network_error", "connection": "network_error",
    "network": "network_error", "dns": "network_error",
}


def _gemini_error_code(msg: str) -> str:
    lower = msg.lower()
    for key, code in _HTTP_ERROR_MAP.items():
        if key in lower:
            return code
    return "model_error"


def _analyze_gemini(image_bytes: bytes) -> dict:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise EmotionServiceError(
            "GOOGLE_API_KEY not set. Set it in your environment to use Gemini.",
            code="missing_api_key",
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise EmotionServiceError(
            "google-genai SDK not installed. Run: pip install google-genai",
            code="missing_model_dependency",
        ) from exc

    jpeg_bytes = _to_jpeg_bytes(image_bytes)

    try:
        client   = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model    = GEMINI_MODEL,
            contents = [
                _GEMINI_PROMPT,
                types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:
        raise EmotionServiceError(
            f"Gemini request failed: {exc}",
            code=_gemini_error_code(str(exc)),
        ) from exc

    raw_text = getattr(response, "text", "") or ""
    raw_text = raw_text.strip()
    # Strip markdown fences if present
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```[a-z]*\n?", "", raw_text).rstrip("`").strip()

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise EmotionServiceError("Gemini response was not valid JSON.", code="invalid_response")
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise EmotionServiceError("Gemini JSON parse failed.", code="invalid_response") from exc

    dominant = str(payload.get("dominant_emotion", "")).strip().lower()
    if dominant not in VALID_EMOTIONS:
        raise EmotionServiceError(
            f"Gemini returned unknown emotion: {dominant!r}", code="invalid_response"
        )

    try:
        conf = float(payload.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except (TypeError, ValueError) as exc:
        raise EmotionServiceError("Invalid confidence value.", code="invalid_response") from exc

    scores = _normalize_scores(payload.get("scores", {}), dominant, conf)
    return _build_result(scores, backend=GEMINI_MODEL)


# ─────────────────────────────────────────────────────────────────────────────
# ONNX / OpenCV fallback backend
# ─────────────────────────────────────────────────────────────────────────────

_ONNX_URLS = [
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
]
_ONNX_PATH = Path("Files/models/emotion-ferplus-8.onnx")
_onnx_net  = None
_onnx_err  = ""


def _get_onnx_net():
    global _onnx_net, _onnx_err
    if _onnx_net is not None:
        return _onnx_net
    try:
        import cv2
    except ImportError as exc:
        _onnx_err = f"OpenCV not installed: {exc}"
        return None

    _ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not _ONNX_PATH.exists():
        downloaded = False
        for url in _ONNX_URLS:
            try:
                log.info("Downloading FER+ ONNX model from %s …", url)
                urllib.request.urlretrieve(url, str(_ONNX_PATH))
                downloaded = True
                break
            except Exception as exc:
                log.warning("Download failed (%s): %s", url, exc)
        if not downloaded:
            _onnx_err = "Could not download FER+ ONNX model."
            return None

    try:
        _onnx_net = cv2.dnn.readNetFromONNX(str(_ONNX_PATH))
        return _onnx_net
    except Exception as exc:
        _onnx_err = f"Failed to load ONNX model: {exc}"
        return None


def _analyze_onnx(image_bytes: bytes) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise EmotionServiceError(f"OpenCV unavailable: {exc}", code="opencv_unavailable") from exc

    net = _get_onnx_net()
    if net is None:
        raise EmotionServiceError(f"ONNX backend unavailable: {_onnx_err}", code="onnx_unavailable")

    img  = _decode_image(image_bytes)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces   = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(48, 48))

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        roi = img[y:y + h, x:x + w]
    else:
        roi = img

    gray_face = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    gray_face = cv2.resize(gray_face, (64, 64), interpolation=cv2.INTER_AREA)
    blob      = gray_face.astype(np.float32)[None, None, :, :] / 255.0

    try:
        net.setInput(blob)
        logits = net.forward().flatten()
    except Exception:
        # Try colour blob as fallback
        colour_face = cv2.resize(roi, (64, 64))
        colour_blob = cv2.dnn.blobFromImage(colour_face, 1.0 / 255.0, (64, 64), swapRB=True)
        net.setInput(colour_blob)
        logits = net.forward().flatten()

    exps  = np.exp(logits - np.max(logits))
    probs = exps / np.sum(exps)

    raw: dict[str, float] = {lbl: float(p) for lbl, p in zip(ONNX_LABELS, probs)}

    # Map FER+ "contempt" → 70% neutral, 30% disgust
    app_scores = {
        "neutral":  raw.get("neutral", 0) + 0.70 * raw.get("contempt", 0),
        "happy":    raw.get("happy",   0),
        "surprise": raw.get("surprise",0),
        "sad":      raw.get("sad",     0),
        "angry":    raw.get("angry",   0),
        "disgust":  raw.get("disgust", 0) + 0.30 * raw.get("contempt", 0),
        "fear":     raw.get("fear",    0),
    }
    total = sum(app_scores.values()) or 1.0
    app_scores = {k: float(v / total) for k, v in app_scores.items()}

    return _build_result(app_scores, backend="opencv-onnx-ferplus")


# ─────────────────────────────────────────────────────────────────────────────
# Public service facade
# ─────────────────────────────────────────────────────────────────────────────

class EmotionService:
    """
    Try Gemini first (if GOOGLE_API_KEY is set), then ONNX/OpenCV fallback.
    Raises EmotionServiceError only if ALL backends fail.
    """

    def analyze(self, image_bytes: bytes) -> dict:
        """Analyse *image_bytes* and return emotion result dict."""
        if os.getenv("GOOGLE_API_KEY"):
            try:
                return _analyze_gemini(image_bytes)
            except EmotionServiceError as exc:
                if exc.code == "missing_api_key":
                    pass   # no key, skip silently
                else:
                    log.warning("Gemini failed (%s: %s) — trying ONNX …", exc.code, exc)

        try:
            return _analyze_onnx(image_bytes)
        except EmotionServiceError:
            pass

        raise EmotionServiceError(
            "No emotion backend available. Set GOOGLE_API_KEY for Gemini, "
            "or install opencv-python for local inference.",
            code="no_backend",
        )

    # Keep old call signature used in original flask_app
    def analyze_emotion(self, image_bytes: bytes) -> dict:
        return self.analyze(image_bytes)


emotion_service = EmotionService()
