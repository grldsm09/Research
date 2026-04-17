from pathlib import Path
from datetime import datetime

def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")