#!/usr/bin/env python3
import os
import time
import subprocess
from pathlib import Path
from gpiozero import Button

BUTTON_GPIO = 17
OUTPUT_NAME = "DSI-1"
STATE_FILE = Path("/home/raspigroup9/.lcd_state")
LOG_FILE = Path("/home/raspigroup9/lcd_button_log.txt")

def log(msg):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(f"[{stamp}] {msg}\n")

def run_cmd(cmd):
    env = os.environ.copy()
    env["XDG_RUNTIME_DIR"] = "/run/user/1000"
    env["WAYLAND_DISPLAY"] = "wayland-0"
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
    log(f"CMD: {cmd}")
    log(f"RET: {result.returncode}")
    if result.stdout.strip():
        log(f"OUT: {result.stdout.strip()}")
    if result.stderr.strip():
        log(f"ERR: {result.stderr.strip()}")
    return result.returncode == 0

def save_state(state):
    STATE_FILE.write_text(state.strip().lower())

def load_state():
    if STATE_FILE.exists():
        s = STATE_FILE.read_text().strip().lower()
        if s in ("on", "off"):
            return s
    return "off"

def set_display_on():
    ok1 = run_cmd(f"wlr-randr --output {OUTPUT_NAME} --on")
    time.sleep(0.3)
    ok2 = run_cmd(f"wlr-randr --output {OUTPUT_NAME} --on --auto")
    if ok1 or ok2:
        save_state("on")
        log("LCD ON")
    else:
        log("FAILED TO TURN LCD ON")

def set_display_off():
    ok = run_cmd(f"wlr-randr --output {OUTPUT_NAME} --off")
    if ok:
        save_state("off")
        log("LCD OFF")
    else:
        log("FAILED TO TURN LCD OFF")

def toggle_display():
    state = load_state()
    log(f"Toggle requested. Current state: {state}")
    if state == "off":
        set_display_on()
    else:
        set_display_off()

def main():
    log("Starting lcd_toggle_button.py")
    time.sleep(3)

    button = Button(BUTTON_GPIO, pull_up=True, bounce_time=0.25)

    state = load_state()
    log(f"Saved state on startup: {state}")
    if state == "off":
        set_display_off()
    else:
        set_display_on()

    last_press = 0

    while True:
        button.wait_for_press()
        now = time.time()

        if now - last_press > 0.5:
            log("Button press detected")
            toggle_display()
            last_press = now

        button.wait_for_release()
        time.sleep(0.1)

if __name__ == "__main__":
    main()
