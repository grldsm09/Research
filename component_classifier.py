
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any
import logging

import cv2
from ultralytics import YOLO

from config import (
    YOLO_MODEL_PATHS,
    USE_DUAL_MODEL_INFERENCE,
    DETECTION_CONFIDENCE_THRESHOLD,
    DETECTION_IOU_THRESHOLD,
    DETECTION_IMGSZ,
    ENSEMBLE_NMS_IOU_THRESHOLD,
    ENSEMBLE_KEEP_HIGHEST_CONF_ONLY,
    MIN_BBOX_WIDTH,
    MIN_BBOX_HEIGHT,
    OCR_CONFIDENCE_THRESHOLD,
)

logger = logging.getLogger(__name__)

_MODELS: List[YOLO] | None = None


def _normalize_label(name: str) -> str:
    return str(name or "").strip().lower().replace(" ", "_")


def _short_label(name: str) -> str:
    name = _normalize_label(name)

    mapping = {
        "resistor": "R",
        "capacitor": "C",
        "inductor": "L",
        "battery": "BAT",
        "dc_source": "V",
        "voltage_source": "V",
        "ac_source": "AC",
        "diode": "D",
        "led": "LED",
        "switch": "SW",
        "ground": "GND",
        "gnd": "GND",
        "transistor": "Q",
        "opamp": "U",
        "ic": "IC",
        "wire": "WIRE",
        "junction": "J",
    }
    return mapping.get(name, name.upper()[:8] if name else "UNK")

def _resolve_model_paths() -> List[Path]:
    paths: List[Path] = []

    for p in YOLO_MODEL_PATHS:
        p = Path(p)
        if p.exists():
            paths.append(p)

    if not paths:
        raise FileNotFoundError("No valid YOLO model path found in config.")

    if USE_DUAL_MODEL_INFERENCE:
        return paths

    return [paths[0]]

def load_models() -> List[YOLO]:
    global _MODELS
    if _MODELS is not None:
        return _MODELS

    paths = _resolve_model_paths()
    _MODELS = [YOLO(str(p)) for p in paths]

    print("=== LOADED MODELS ===")
    for p in paths:
        print(str(p))

    return _MODELS


def _bbox_iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0

    return inter_area / union


def _run_single_model(model: YOLO, image_path: Path, model_source: str) -> List[Dict[str, Any]]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Cannot read detection image: {image_path}")

    img_h, img_w = img.shape[:2]

    results = model.predict(
        source=str(image_path),
        conf=DETECTION_CONFIDENCE_THRESHOLD,
        iou=DETECTION_IOU_THRESHOLD,
        imgsz=DETECTION_IMGSZ,
        verbose=False,
    )


    detections: List[Dict[str, Any]] = []

    for result in results:
        names = result.names
        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if x2 <= x1 or y2 <= y1:
                continue

            box_w = x2 - x1
            box_h = y2 - y1
            box_area = box_w * box_h

            if box_w < MIN_BBOX_WIDTH or box_h < MIN_BBOX_HEIGHT:
                continue

            # extra filter for tiny weak false positives
            if conf < 0.45 and box_area < 500:
                continue

            # border-noise filter: tiny weak boxes near the edges are often false
            margin = 12
            near_border = (
                x1 < margin or
                y1 < margin or
                x2 > (img_w - margin) or
                y2 > (img_h - margin)
            )
            if near_border and conf < 0.55 and box_area < 900:
                continue

            raw_label = str(names.get(cls_id, f"class_{cls_id}"))
            label = _normalize_label(raw_label)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "raw_label": raw_label,
                "label": label,
                "short_label": _short_label(label),
                "full_label": label,
                "confidence": conf,
                "model_source": model_source,
                "labels": [],
            })

    return detections


def _merge_detections(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not detections:
        return []

    detections = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []

    for det in detections:
        det_bbox = det.get("bbox", [])
        det_label = det.get("short_label", "")

        matched_idx = None

        for i, kept_det in enumerate(kept):
            kept_bbox = kept_det.get("bbox", [])
            kept_label = kept_det.get("short_label", "")

            if det_label != kept_label:
                continue

            iou = _bbox_iou(det_bbox, kept_bbox)
            if iou >= ENSEMBLE_NMS_IOU_THRESHOLD:
                matched_idx = i
                break

        if matched_idx is None:
            kept.append(det)
            continue

        if ENSEMBLE_KEEP_HIGHEST_CONF_ONLY:
            if float(det.get("confidence", 0.0)) > float(kept[matched_idx].get("confidence", 0.0)):
                kept[matched_idx] = det
        else:
            # simple weighted merge
            old = kept[matched_idx]
            if float(det.get("confidence", 0.0)) > float(old.get("confidence", 0.0)):
                kept[matched_idx] = det

    return kept


def detect_components(image_path: str | Path) -> List[Dict[str, Any]]:
    image_path = Path(image_path)
    models = load_models()

    all_detections: List[Dict[str, Any]] = []

    if USE_DUAL_MODEL_INFERENCE and len(models) > 1:
        for idx, model in enumerate(models, start=1):
            dets = _run_single_model(model, image_path, model_source=f"model_{idx}")
            all_detections.extend(dets)
        final_detections = _merge_detections(all_detections)
    else:
        final_detections = _run_single_model(models[0], image_path, model_source="single_model")

    print("=== FINAL DETECTIONS FROM CLASSIFIER ===")
    for d in final_detections:
        print({
            "label": d.get("label"),
            "short_label": d.get("short_label"),
            "bbox": d.get("bbox"),
            "confidence": round(float(d.get("confidence", 0.0)), 3),
            "model_source": d.get("model_source"),
        })

    return final_detections

def extract_labels_ocr(image_path: str | Path, detections: List[Dict[str, Any]], expand_px: int) -> List[Dict[str, Any]]:
    """
    Lightweight OCR hook.
    Keeps compatibility with your pipeline even if OCR is unavailable or optional.
    If you already have your own OCR code, you can replace the internals here.
    """
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Cannot read OCR image: {image_path}")

    # If you have pytesseract/easyocr later, integrate it here.
    # For now, preserve structure and return unchanged detections.
    for det in detections:
        if "labels" not in det or det["labels"] is None:
            det["labels"] = []

    return detections


def summarise_detections(detections: List[Dict[str, Any]]) -> str:
    if not detections:
        return "No components detected."

    lines = []
    for i, det in enumerate(detections, start=1):
        label = det.get("label", "unknown")
        conf = float(det.get("confidence", 0.0))
        bbox = det.get("bbox", [])
        ocr_labels = det.get("labels", []) or []

        txts = []
        for item in ocr_labels:
            txt = str(item.get("text", "")).strip()
            score = float(item.get("confidence", 0.0))
            if txt and score >= OCR_CONFIDENCE_THRESHOLD:
                txts.append(txt)

        line = f"{i}. {label} | conf={conf:.2f} | bbox={bbox}"
        if txts:
            line += f" | ocr={', '.join(txts)}"
        lines.append(line)

    return "\n".join(lines)
