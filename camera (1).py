from pathlib import Path
import time
from config import CAPTURE_WIDTH, CAPTURE_HEIGHT
from util import ensure_parent

# Target shutter (microseconds). Lower = sharper, but needs more light.
# 8000us = 1/125s, good for sharp paper scanning.
TARGET_EXPOSURE_US = 8000
MAX_AF_WAIT_S = 2.5

def _wait_for_af_lock(picam2, timeout_s: float = MAX_AF_WAIT_S) -> None:
    """
    Wait until autofocus reports a locked/focused state.
    This is more reliable than sleeping a fixed time.
    """
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            md = picam2.capture_metadata()
            # AfState values vary by build, but 2 is commonly "Focused/Locked".
            # We'll accept 2 or 3 as "good".
            af_state = md.get("AfState", None)
            if af_state in (2, 3):
                return
        except Exception:
            pass
        time.sleep(0.05)

def capture_image(save_path: Path) -> Path:
    ensure_parent(save_path)

    picam2 = None
    started = False

    try:
        from picamera2 import Picamera2

        picam2 = Picamera2()

        # Still capture config
        cfg = picam2.create_still_configuration(
            main={"size": (CAPTURE_WIDTH, CAPTURE_HEIGHT), "format": "RGB888"},
            buffer_count=2
        )
        picam2.configure(cfg)

        # --- Start camera ---
        picam2.start()
        started = True

        # Let AE/AWB settle first (important for stable exposure)
        time.sleep(0.6)

        # --- Autofocus (Camera Module 3) ---
        # AfMode: 2=Auto (single), 1=Continuous
        # Use Auto + Trigger, then wait for lock
        try:
            picam2.set_controls({
                "AfMode": 2,        # Auto
                "AfRange": 1,       # Normal
                "AfSpeed": 1        # Fast
            })
            time.sleep(0.1)
            picam2.set_controls({"AfTrigger": 1})  # START AF scan
            _wait_for_af_lock(picam2, MAX_AF_WAIT_S)
        except Exception:
            # If AF not supported, ignore (but on Module 3 it should work)
            pass

        # Read current exposure metadata
        try:
            md = picam2.capture_metadata()
            cur_exp = int(md.get("ExposureTime", TARGET_EXPOSURE_US))
            cur_gain = float(md.get("AnalogueGain", 1.0))
        except Exception:
            cur_exp = TARGET_EXPOSURE_US
            cur_gain = 1.0

        # --- Prevent motion blur ---
        # If exposure is too slow, cap it and compensate with gain.
        # NOTE: This makes the image noisier if lighting is poor, but MUCH sharper.
        exp = min(cur_exp, TARGET_EXPOSURE_US)
        gain = cur_gain
        if cur_exp > exp and exp > 0:
            # Scale gain to keep brightness similar when we reduce exposure time
            gain = cur_gain * (cur_exp / exp)
            gain = max(1.0, min(16.0, gain))  # clamp to reasonable range

        # Apply scan-friendly controls and LOCK AE/AWB to keep consistency
        # (If any control is unsupported, it will throw; we catch below.)
        try:
            picam2.set_controls({
                "AeEnable": False,          # lock exposure
                "AwbEnable": False,         # lock white balance
                "ExposureTime": int(exp),   # faster shutter -> sharper
                "AnalogueGain": float(gain),
                "Sharpness": 2.0,
                "Contrast": 1.15,
                "Saturation": 0.9,
            })
        except Exception:
            pass

        # Small pause after locking controls
        time.sleep(0.15)

        # Capture
        picam2.capture_file(str(save_path))
        return save_path

    except Exception as e:
        raise RuntimeError(
            "Camera capture failed.\n\n"
            "Fix checklist:\n"
            "1) Install: sudo apt install -y libcamera-apps python3-libcamera python3-picamera2\n"
            "2) Test: libcamera-hello\n"
            "3) Ensure camera is Pi Camera Module 3 for autofocus\n"
            "4) Increase lighting / use diffuser (blur is often slow shutter)\n\n"
            f"Details: {e}"
        )

    finally:
        # ALWAYS release camera so Scan Again works
        try:
            if picam2 is not None and started:
                picam2.stop()
        except Exception:
            pass

        try:
            if picam2 is not None:
                picam2.close()
        except Exception:
            pass

        # Let libcamera fully release the device
        time.sleep(0.5)