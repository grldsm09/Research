from __future__ import annotations
from pathlib import Path
from typing import Dict, List

from config import (
    CAPTURED_IMAGE_PATH,
    PREPROCESSED_DETECT_PATH,
    PREPROCESSED_OCR_PATH,
    ANNOTATED_IMAGE_PATH,
    OCR_EXPAND_PX,
)
from preprocess import preprocess_for_detection, preprocess_for_ocr
from component_classifier import (
    detect_components,
    extract_labels_ocr,
    summarise_detections,
)
from annotator import annotate_image
from api_client import generate_feedback_from_detections


def _normalize_text(s: str) -> str:
    return "".join(ch.lower() for ch in (s or "") if ch.isalnum())


def _match_issues_to_detections(issues: List[Dict], detections: List[Dict]) -> List[Dict]:
    """
    Match each issue to a detection bbox using several strategies.
    """

    component_keywords = {
        "resistor": ["resistor", "r"],
        "capacitor": ["capacitor", "c"],
        "inductor": ["inductor", "l"],
        "battery": ["battery", "bat", "dcsource", "source", "voltage_source"],
        "ac_source": ["acsource", "source", "v"],
        "dc_source": ["dcsource", "battery", "bat", "source", "voltage_source"],
        "diode": ["diode", "d"],
        "led": ["led"],
        "ground": ["ground", "gnd"],
        "transistor": ["transistor", "q"],
        "switch": ["switch", "sw"],
    }

    def _find_bbox(issue: Dict) -> List[int]:
        target = _normalize_text(issue.get("component", ""))
        message = _normalize_text(issue.get("message", ""))
        itype = _normalize_text(issue.get("type", ""))
        combined = f"{target} {message} {itype}"

        # 1. exact match
        for det in detections:
            det_label = _normalize_text(det.get("label", ""))
            short_label = _normalize_text(det.get("short_label", ""))
            full_label = _normalize_text(det.get("full_label", ""))
            if target and target in {det_label, short_label, full_label}:
                return det.get("bbox", [])

        # 2. partial substring match
        for det in detections:
            det_label = _normalize_text(det.get("label", ""))
            short_label = _normalize_text(det.get("short_label", ""))
            full_label = _normalize_text(det.get("full_label", ""))
            for lbl in [det_label, short_label, full_label]:
                if lbl and target and (target in lbl or lbl in target):
                    return det.get("bbox", [])

        # 3. keyword match from message/type
        for _, aliases in component_keywords.items():
            if any(alias in combined for alias in aliases):
                for det in detections:
                    det_label = _normalize_text(det.get("label", ""))
                    short_label = _normalize_text(det.get("short_label", ""))
                    full_label = _normalize_text(det.get("full_label", ""))
                    if any(
                        alias in det_label or alias in short_label or alias in full_label
                        for alias in aliases
                    ):
                        return det.get("bbox", [])

        # 4. OCR text match
        for det in detections:
            for lbl in det.get("labels", []) or []:
                txt = _normalize_text(lbl.get("text", ""))
                if target and (txt == target or target in txt or txt in target):
                    return det.get("bbox", [])

        return []


    matched = []
    for issue in issues:
        matched_issue = dict(issue)
        existing = issue.get("bbox", [])
        if existing and len(existing) == 4:
            matched.append(matched_issue)
            continue

        matched_issue["bbox"] = _find_bbox(issue)
        matched.append(matched_issue)

    return matched


def run_analysis_pipeline(captured_image_path: Path = CAPTURED_IMAGE_PATH) -> Dict:
    # Preprocessing
    detect_img = preprocess_for_detection(captured_image_path, PREPROCESSED_DETECT_PATH)
    ocr_img = preprocess_for_ocr(captured_image_path, PREPROCESSED_OCR_PATH)

    # Detection
    detections = detect_components(detect_img)
    detections = extract_labels_ocr(ocr_img, detections, OCR_EXPAND_PX)

    print("\n=== DETECTIONS ===")
    for d in detections:
        print({
            "raw_label": d.get("raw_label"),
            "label": d.get("label"),
            "short_label": d.get("short_label"),
            "bbox": d.get("bbox"),
            "confidence": round(d.get("confidence", 0), 3),
            "ocr": [x.get("text") for x in d.get("labels", []) or []],
        })

    # AI / feedback
    feedback_result = generate_feedback_from_detections(
        image_path=detect_img,
        detections=detections,
    )

    print("\n=== RAW ISSUES FROM FEEDBACK ===")
    for iss in feedback_result.get("issues", []):
        print(iss)

    # Match issues to bbox
    issues = _match_issues_to_detections(
        feedback_result.get("issues", []),
        detections,
    )

    print("\n=== MATCHED ISSUES (with bbox) ===")
    for iss in issues:
        print(f"component={iss.get('component')}  bbox={iss.get('bbox')}  type={iss.get('type')}")

    # Error-only annotation
    annotated = annotate_image(
        image_path=detect_img,
        detections=detections,
        issues=issues,
        output_path=ANNOTATED_IMAGE_PATH,
        status=feedback_result.get("status", "unknown"),
    )

    summary = summarise_detections(detections)

    return {
        "captured_path": captured_image_path,
        "detect_image_path": detect_img,
        "ocr_image_path": ocr_img,
        "annotated_path": annotated,
        "detections": detections,
        "summary": summary,
        "issues": issues,
        "feedback_text": feedback_result.get("feedback_text", ""),
        "circuit_type": feedback_result.get("circuit_type", "Unknown Circuit"),
        "status": feedback_result.get("status", "unknown"),
    }
