from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any
import base64
import json
import logging
import re

import cv2
import anthropic

from config import (
    CLAUDE_API_KEY,
    CLAUDE_MODEL,
    MOCK_MODE,
)
from rag import retrieve_context

logger = logging.getLogger(__name__)



def _load_bgr(image_path: Path):
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    h, w = img.shape[:2]
    if w > h:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    return img


def _bgr_to_b64jpg(bgr, quality: int = 90) -> str:
    ok, buf = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _detections_to_query(detections: List[Dict[str, Any]]) -> str:
    labels = []
    values = []

    for d in detections:
        label = str(d.get("label", "")).strip().lower()
        if label:
            labels.append(label)

        for x in d.get("labels", []) or []:
            txt = str(x.get("text", "")).strip().lower()
            if txt:
                values.append(txt)

    base = (
        "basic electronic schematic circuit hand drawn circuit "
        "series circuit parallel circuit battery resistor led capacitor diode "
        "switch open circuit wrong connection missing connection disconnected wire "
        "component placement circuit analysis wiring error symbol recognition"
    )

    query = " ".join(sorted(set(labels + values)) + [base])
    return " ".join(query.split())



def _component_list_text(detections: List[Dict[str, Any]]) -> str:
    if not detections:
        return "No components detected."

    items = []
    for i, d in enumerate(detections):
        label = str(d.get("label", "unknown")).strip()
        short = str(d.get("short_label", "")).strip()
        full_label = str(d.get("full_label", label)).strip()
        ocr_labels = d.get("labels", []) or []

        txts = []
        for x in ocr_labels:
            txt = str(x.get("text", "")).strip()
            if txt:
                txts.append(txt)

        display = f"[{i}] {label} (short: {short}, full: {full_label})"
        if txts:
            display += f" OCR: {', '.join(txts)}"
        items.append(display)

    return "\n".join(items)


def _extract_json_object(text: str) -> str:
    if not text:
        return ""

    clean = text.strip()

    if clean.startswith("```json"):
        clean = clean[7:].strip()
    elif clean.startswith("```"):
        clean = clean[3:].strip()

    if clean.endswith("```"):
        clean = clean[:-3].strip()

    try:
        json.loads(clean)
        return clean
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if match:
        return match.group(0).strip()

    return clean



def _parse_claude_json(text: str) -> Dict[str, Any]:
    if not text:
        return {
            "circuit_type": "Unknown Circuit",
            "status": "unknown",
            "issues": [],
        }

    clean = _extract_json_object(text)

    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        logger.warning("Claude returned invalid JSON: %s", clean)
        return {
            "circuit_type": "Unknown Circuit",
            "status": "unknown",
            "issues": [],
        }

    circuit_type = str(parsed.get("circuit_type", "Unknown Circuit")).strip()
    status = str(parsed.get("status", "unknown")).strip().lower()
    raw_issues = parsed.get("issues", [])

    if status not in {"ok", "error", "unknown"}:
        status = "unknown"

    issues = []
    if isinstance(raw_issues, list):
        for issue in raw_issues:
            if not isinstance(issue, dict):
                continue

            issues.append({
                "type": str(issue.get("type", "Unknown")).strip(),
                "component": str(issue.get("component", "unknown")).strip(),
                "message": str(issue.get("message", "")).strip(),
                "fix": str(issue.get("fix", "")).strip(),
            })

    return {
        "circuit_type": circuit_type or "Unknown Circuit",
        "status": status,
        "issues": issues,
    }


def _filter_invalid_issues(
    issues: List[Dict[str, Any]],
    detections: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    labels = [str(d.get("label", "")).strip().lower() for d in detections]

    has_battery = any(x in {"battery", "dc_source", "source", "voltage_source"} for x in labels)
    has_ground = any(x in {"ground", "gnd"} for x in labels)
    has_resistor = any("resistor" in x for x in labels)
    has_source_load = has_battery and has_resistor

    filtered = []
    for issue in issues:
        issue_type = str(issue.get("type", "")).strip().lower()
        message = str(issue.get("message", "")).strip().lower()

        if (
            issue_type in {"missing ground reference", "ground missing", "no ground"}
            and has_source_load
            and not has_ground
        ):
            continue

        if "ground reference" in message and has_source_load and not has_ground:
            continue

        filtered.append(issue)

    return filtered


def _build_prompt(components_text: str, context: str) -> str:
    return f"""
You are an electrical schematic inspection assistant.

Analyze the provided preprocessed image of a hand-drawn or printed electronic circuit.

Supporting local detections:
{components_text}

Reference context:
{context}

Your task:
1. Identify the circuit type.
2. Identify the error.
3. Use the image as the main evidence.
4. Treat local detections only as supporting hints, not guaranteed truth.
5. Do not invent components, labels, or errors that are not visually supported.
6. If the image is too unclear or incomplete, return status "unknown".
7. Return JSON only.

Return exactly this JSON format:

{{
  "circuit_type": "string",
  "status": "ok|error|unknown",
  "issues": [
    {{
      "type": "string",
      "component": "string",
      "message": "string",
      "fix": "string"
    }}
  ]
}}

Rules:
- Output JSON only.
- No markdown.
- No explanation outside JSON.
- If there is no clearly visible error, use status "ok".
- If visibility is insufficient, use status "unknown".
- "component" should match one detected label if possible, otherwise use "unknown".
- Keep the result conservative and evidence-based.
""".strip()


def _call_claude_raw(image_path: Path, detections: List[Dict[str, Any]]) -> str:
    print("=== CLAUDE DEBUG START ===")
    print("Image path:", image_path)
    print("Image exists:", image_path.exists())
    print("MOCK_MODE:", MOCK_MODE)
    print("API key loaded:", bool(CLAUDE_API_KEY))
    print("CLAUDE_MODEL:", CLAUDE_MODEL)
    print("Detections count:", len(detections))

    if not image_path.exists():
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    img = _load_bgr(image_path)
    print("Image loaded successfully. Shape:", img.shape)

    image_b64 = _bgr_to_b64jpg(img)
    print("Image converted to base64. Length:", len(image_b64))

    query = _detections_to_query(detections)
    try:
        context = retrieve_context(query) if callable(retrieve_context) else ""
    except Exception as exc:
        logger.warning("RAG retrieval failed: %s", exc)
        context = ""

    components_text = _component_list_text(detections)
    prompt = _build_prompt(components_text, context)

    client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)

    print("Sending request to Claude...")
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=800,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image_b64,
                        },
                    },
                    {
                        "type": "text",
                        "text": prompt,
                    },
                ],
            }
        ],
    )
    print("Claude response received.")

    parts = []
    for block in response.content:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)

    final_text = "\n".join(parts).strip()

    print("=== RAW CLAUDE RESPONSE ===")
    print(final_text)
    print("=== CLAUDE DEBUG END ===")

    return final_text
def call_claude_for_analysis(
    image_path: Path,
    detections: List[Dict[str, Any]]
) -> Dict[str, Any]:
    print("=== call_claude_for_analysis ===")
    print("MOCK_MODE:", MOCK_MODE)
    print("CLAUDE_API_KEY loaded:", bool(CLAUDE_API_KEY))
    print("CLAUDE_MODEL:", CLAUDE_MODEL)

    if MOCK_MODE:
        print("MOCK_MODE is True. Skipping Claude API.")
        return {
            "circuit_type": "Unknown Circuit",
            "status": "unknown",
            "issues": [],
        }

    if not CLAUDE_API_KEY:
        print("Claude API key is missing or empty.")
        return {
            "circuit_type": "Unknown Circuit",
            "status": "unknown",
            "issues": [],
        }

    try:
        raw_text = _call_claude_raw(image_path, detections)
        result = _parse_claude_json(raw_text)

        print("=== PARSED CLAUDE RESULT ===")
        print(result)

        return result

    except Exception as exc:
        logger.exception("Claude API call failed: %s", exc)
        print("Claude API call failed:", repr(exc))
        return {
            "circuit_type": "Unknown Circuit",
            "status": "unknown",
            "issues": [],
        }

def build_feedback_text(
    detections: List[Dict[str, Any]],
    circuit_type: str,
    status: str,
    issues: List[Dict[str, Any]],
) -> str:
    if not detections:
        return "No components detected."

    circuit_type = (circuit_type or "Unknown Circuit").strip()

    if status == "ok":
        return (
            f"Circuit Type: {circuit_type}\n"
            "Result: No clear visible error detected."
        )

    if status == "error" and issues:
        lines = [
            f"Circuit Type: {circuit_type}",
            "Result: Possible circuit issue(s) detected.",
            "",
        ]
        for i, issue in enumerate(issues, 1):
            lines.append(f"{i}. Error Found: {issue.get('type', 'Unknown')}")
            lines.append(f"   Wrong Component: {issue.get('component', 'unknown')}")
            lines.append(f"   Reason: {issue.get('message', '')}")
            lines.append(f"   Solution: {issue.get('fix', '')}")
            lines.append("")
        return "\n".join(lines)

    components_text = _component_list_text(detections)
    return (
        f"Circuit Type: {circuit_type}\n"
        "Result: Unable to confirm the circuit clearly.\n\n"
        f"Components found:\n{components_text}"
    )

def generate_feedback_from_detections(
    image_path: Path,
    detections: List[Dict[str, Any]]
) -> Dict[str, Any]:
    analysis = call_claude_for_analysis(image_path, detections)

    circuit_type = analysis.get("circuit_type", "Unknown Circuit")
    status = analysis.get("status", "unknown")
    issues = analysis.get("issues", [])

    issues = _filter_invalid_issues(issues, detections)

    if status == "error" and not issues:
        status = "unknown"

    feedback_text = build_feedback_text(
        detections=detections,
        circuit_type=circuit_type,
        status=status,
        issues=issues,
    )

    return {
        "circuit_type": circuit_type,
        "status": status,
        "issues": issues,
        "feedback_text": feedback_text,
    }
