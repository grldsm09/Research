from pathlib import Path
import cv2
import numpy as np
from util import ensure_parent


def _rotate_to_portrait(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w > h:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def _find_paper_roi(img: np.ndarray) -> np.ndarray:
    """
    Detect and crop the main paper/document region.
    Falls back to original image if nothing good is found.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY)

    kernel = np.ones((7, 7), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return img

    h, w = img.shape[:2]
    img_area = h * w
    best_rect = None
    best_area = 0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cw * ch
        if area < img_area * 0.20:
            continue
        if area > best_area:
            best_area = area
            best_rect = (x, y, cw, ch)

    if best_rect is None:
        return img

    x, y, cw, ch = best_rect
    pad = 8
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + cw + pad)
    y2 = min(h, y + ch + pad)

    return img[y1:y2, x1:x2]


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """
    Enhanced illumination correction that flattens uneven lighting further without overexposing dark areas.
    """
    # Apply CLAHE for better contrast normalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)

    # Optionally apply a slight Gaussian blur to smooth out uneven lighting
    norm = cv2.GaussianBlur(norm, (5, 5), 0)

    return norm


def _remove_small_components(inv_img: np.ndarray, min_area: int = 20) -> np.ndarray:
    """
    Remove tiny blobs while keeping long thin strokes.
    Input must be white foreground on black background.
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv_img, connectivity=8)
    clean = np.zeros_like(inv_img)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        aspect = max(cw, ch) / (min(cw, ch) + 1)

        if area >= min_area or (area >= 6 and aspect >= 3.0):
            clean[labels == i] = 255

    return clean


def _crop_to_circuit_region(mask_inv: np.ndarray, original_gray: np.ndarray, pad: int = 20) -> np.ndarray:
    coords = cv2.findNonZero(mask_inv)
    if coords is None:
        return original_gray

    x, y, w, h = cv2.boundingRect(coords)
    H, W = original_gray.shape[:2]

    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)

    return original_gray[y1:y2, x1:x2]



def _prepare_gray(gray: np.ndarray) -> np.ndarray:
    """
    Safer preprocessing for AI/detection:
    grayscale + mild illumination correction + denoise.
    """
    corrected = _normalize_illumination(gray)
    corrected = cv2.medianBlur(corrected, 3)
    corrected = cv2.GaussianBlur(corrected, (3, 3), 0)
    return corrected


def _make_white_background(gray: np.ndarray) -> np.ndarray:
    """
    Convert cleaned grayscale image into stronger black-on-white output.
    Best for display/annotation.
    """
    corrected = _prepare_gray(gray)

    binary = cv2.adaptiveThreshold(
        corrected,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,   # Smaller block size for finer thresholding
        3     # Lower constant for more controlled thresholding
    )

    inv = 255 - binary

    # Remove small components (noise) that aren't part of the schematic
    inv = _remove_small_components(inv, min_area=80)

    # Dilation to ensure continuous lines and no breaks in them
    kernel = np.ones((3, 3), np.uint8)  # Larger kernel size to strengthen line continuity
    inv = cv2.dilate(inv, kernel, iterations=1)  # Increase iterations to ensure better gap closure

    return 255 - inv

def _prepare_binary_for_ocr(gray: np.ndarray) -> np.ndarray:
    """
    Lighter binarization for OCR only, with optimized parameters.
    """
    corrected = _prepare_gray(gray)

    # Experiment with different thresholds and kernel sizes
    binary = cv2.adaptiveThreshold(
        corrected,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,  # Switching to mean can give better results in some cases
        cv2.THRESH_BINARY,
        15,   # Smaller block size for finer thresholding
        7     # Modify constant to get better binarization
    )

    inv = 255 - binary
    inv = _remove_small_components(inv, min_area=80)

    # Dilation to close small gaps between lines
    kernel = np.ones((5, 5), np.uint8)  # Larger kernel size
    inv = cv2.dilate(inv, kernel, iterations=2)  # More iterations

    return 255 - inv



def preprocess_for_detection(input_path: Path, output_path: Path) -> Path:
    """
    Preprocessed image used for:
    - AI API input
    - display-friendly cleaned image
    """
    ensure_parent(output_path)

    img = cv2.imread(str(input_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {input_path}")

    img = _rotate_to_portrait(img)
    img = _find_paper_roi(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clean_gray = _make_white_background(gray)

    crop_binary = cv2.adaptiveThreshold(
        clean_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,   # Fine-tune this value for better results
        5     # Modify constant for better binarization
    )
    crop_inv = 255 - crop_binary
    crop_inv = _remove_small_components(crop_inv, min_area=80)

    cropped_gray = _crop_to_circuit_region(crop_inv, clean_gray, pad=20)

    out_bgr = cv2.cvtColor(cropped_gray, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(output_path), out_bgr)
    return output_path


def preprocess_for_ocr(input_path: Path, output_path: Path) -> Path:
    """
    OCR preprocessing with lighter black/white conversion.
    """
    ensure_parent(output_path)

    img = cv2.imread(str(input_path))
    if img is None:
        raise RuntimeError(f"Cannot read image: {input_path}")

    img = _rotate_to_portrait(img)
    img = _find_paper_roi(img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = _prepare_binary_for_ocr(gray)

    inv = 255 - binary
    cropped_gray = _crop_to_circuit_region(inv, binary, pad=28)

    out_bgr = cv2.cvtColor(cropped_gray, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(output_path), out_bgr)
    return output_path


def preprocess_image(input_path: Path, output_path: Path) -> Path:
    return preprocess_for_detection(input_path, output_path)


def preprocess_image_advanced(input_path: Path, output_path: Path) -> Path:
    return preprocess_for_detection(input_path, output_path)
