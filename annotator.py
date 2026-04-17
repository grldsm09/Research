from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any, Optional
import cv2


def _normalize_text(text: str) -> str:
    return str(text or "").strip().lower().replace(" ", "_")


def _safe_bbox(bbox) -> Optional[tuple[int, int, int, int]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(int, bbox)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2
    except Exception:
        return None

def _label_candidates(det: Dict[str, Any]) -> List[str]:
    vals = [
        det.get("label", ""),
        det.get("short_label", ""),
        det.get("full_label", ""),
    ]
    out = []
    for v in vals:
        nv = _normalize_text(v)
        if nv:
            out.append(nv)

    for lbl in det.get("labels", []) or []:
        txt = _normalize_text(lbl.get("text", ""))
        if txt:
            out.append(txt)

    return list(dict.fromkeys(out))

def _score_detection_for_issue(issue: Dict[str, Any], det: Dict[str, Any]) -> int:
    """
    Higher score = better match.
    """
    score = 0
    issue_component = _normalize_text(issue.get("component", ""))
    issue_type = _normalize_text(issue.get("type", ""))
    issue_message = _normalize_text(issue.get("message", ""))

    candidates = _label_candidates(det)
    det_label = _normalize_text(det.get("label", ""))

    if issue_component:
        if issue_component in candidates:
            score += 100
        elif issue_component in det_label:
            score += 80

    # Helpful weak matching from error text
    if "resistor" in issue_component or "resistor" in issue_message or "resistor" in issue_type:
        if "resistor" in det_label:
            score += 30

    if "capacitor" in issue_component or "capacitor" in issue_message or "capacitor" in issue_type:
        if "capacitor" in det_label:
            score += 30

    if "battery" in issue_component or "source" in issue_component or "voltage" in issue_type:
        if det_label in {"battery", "source", "dc_source", "voltage_source"}:
            score += 30

    if "led" in issue_component or "led" in issue_message or "led" in issue_type:
        if "led" in det_label:
            score += 30

    if "switch" in issue_component or "switch" in issue_message or "switch" in issue_type:
        if "switch" in det_label:
            score += 30

    # Prefer higher-confidence detections slightly
    try:
        score += int(float(det.get("confidence", 0.0)) * 10)
    except Exception:
        pass

    return score

def _find_matching_detection(issue: Dict[str, Any], detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    best_det = None
    best_score = -1

    for det in detections:
        bbox = _safe_bbox(det.get("bbox"))
        if bbox is None:
            continue

        score = _score_detection_for_issue(issue, det)
        if score > best_score:
            best_score = score
            best_det = det

    # Require at least a weak match
    if best_score < 20:
        return None
    return best_det


def _draw_error_box(
    img,
    bbox: tuple[int, int, int, int],
    label: str,
    color=(0, 0, 255),
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        text_thickness = 1
        (tw, th), _ = cv2.getTextSize(label, font, scale, text_thickness)

        tx1 = x1
        ty1 = max(0, y1 - th - 8)
        tx2 = x1 + tw + 6
        ty2 = y1

        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), font, scale, (255, 255, 255), text_thickness, cv2.LINE_AA)


def _issue_label(issue: Dict[str, Any]) -> str:
    text = str(issue.get("type", "")).strip()
    if not text:
        text = "error"
    return text[:40]

def annotate_image(
    image_path: str | Path,
    detections: List[Dict[str, Any]],
    issues: List[Dict[str, Any]],
    output_path: str | Path,
    status: str = "unknown",
) -> Path:
    """
    Error-only annotator.

    Behavior:
    - If status is not "error" or issues is empty, save the image unchanged.
    - Draw red boxes only on parts associated with errors.
    - Do not draw boxes for all detected components.
    """
    image_path = Path(image_path)
    output_path = Path(output_path)

    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    # No error => no annotation
    if status != "error" or not issues:
        cv2.imwrite(str(output_path), img)
        return output_path

    drawn_boxes: List[tuple[int, int, int, int]] = []

    for issue in issues:
        # 1. Use issue bbox directly if provided
        bbox = _safe_bbox(issue.get("bbox"))
        if bbox is None:
            # 2. Otherwise match to one detection
            det = _find_matching_detection(issue, detections)
            if det is not None:
                bbox = _safe_bbox(det.get("bbox"))

        if bbox is None:
            continue

        # Avoid drawing exact duplicates
        if bbox in drawn_boxes:
            continue
        drawn_boxes.append(bbox)

        label = _issue_label(issue)
        _draw_error_box(img, bbox, label)

    cv2.imwrite(str(output_path), img)
    return output_path
