from __future__ import annotations

import tkinter as tk
from pathlib import Path
from typing import Callable, Optional
from PIL import Image, ImageTk

from config import LCD_W, LCD_H
from util import timestamp

# -- palette -------------------------------------------------
C_BG      = "#0d1117"
C_CARD    = "#161b22"
C_BORDER  = "#30363d"
C_BLUE    = "#1f6feb"
C_BLUE_LT = "#388bfd"
C_TEXT    = "#e6edf3"
C_MUTED   = "#7d8590"
C_WHITE   = "#ffffff"
C_RED     = "#f85149"


def fit_image(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    scale = min(max_w / w, max_h / h)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    return img.resize((nw, nh), Image.LANCZOS)


class ResultsWindow(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Tk,
        annotated_path: Path,
        feedback_text: str,
        on_close: Optional[Callable] = None,
    ):
        super().__init__(parent)
        self.parent = parent
        self.annotated_path = annotated_path
        self.feedback_text = feedback_text
        self._on_close = on_close

        self.overrideredirect(True)
        self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")
        self.attributes("-topmost", True)
        self.configure(bg=C_BG)
        self.bind("<Escape>", lambda e: self.destroy())

        self._page = "image"

        self._original_img: Optional[Image.Image] = None
        self._display_img: Optional[Image.Image] = None
        self._img_tk = None
        self._img_canvas: Optional[tk.Canvas] = None
        self._zoom_scale = 1.0
        self._base_fit_w = 1
        self._base_fit_h = 1

        self._build()
        self._show_image_page()

    # -- skeleton ---------------------------------------------
    def _build(self):
        # HEADER
        hdr = tk.Frame(self, bg=C_BLUE)
        hdr.pack(fill="x")

        hin = tk.Frame(hdr, bg=C_BLUE, padx=12, pady=10)
        hin.pack(fill="x")

        tk.Label(
            hin,
            text="ANALYSIS RESULTS",
            bg=C_BLUE,
            fg=C_WHITE,
            font=("Courier New", 15, "bold"),
        ).pack(anchor="w")

        tk.Label(
            hin,
            text=f"Generated: {timestamp()}",
            bg=C_BLUE,
            fg="#a5c8ff",
            font=("Courier New", 9),
        ).pack(anchor="w", pady=(2, 0))

        tk.Frame(self, bg=C_BLUE_LT, height=2).pack(fill="x")

        # PAGE INDICATOR
        ind_bar = tk.Frame(self, bg=C_CARD, pady=5)
        ind_bar.pack(fill="x")

        self._dot1 = tk.Label(
            ind_bar,
            text="[*]",
            bg=C_CARD,
            fg=C_BLUE_LT,
            font=("Courier New", 9, "bold"),
        )
        self._dot2 = tk.Label(
            ind_bar,
            text="[ ]",
            bg=C_CARD,
            fg=C_MUTED,
            font=("Courier New", 9),
        )
        self._dot1.pack(side="left", padx=(12, 2))
        self._dot2.pack(side="left")

        self._indicator_var = tk.StringVar(value="")
        tk.Label(
            ind_bar,
            textvariable=self._indicator_var,
            bg=C_CARD,
            fg=C_MUTED,
            font=("Courier New", 8),
        ).pack(side="right", padx=12)

        # CONTENT
        body = tk.Frame(self, bg=C_BG, padx=12, pady=8)
        body.pack(fill="both", expand=True)

        outer = tk.Frame(body, bg=C_BORDER)
        outer.pack(fill="both", expand=True)

        self._card = tk.Frame(outer, bg=C_CARD, padx=10, pady=10)
        self._card.pack(fill="both", expand=True, padx=1, pady=1)

        self._content = tk.Frame(self._card, bg=C_CARD)
        self._content.pack(fill="both", expand=True)

        # NAVIGATION BAR
        nav = tk.Frame(self, bg=C_BG, padx=12, pady=8)
        nav.pack(fill="x")

        tk.Frame(nav, bg=C_BORDER, height=1).pack(fill="x", pady=(0, 8))

        btn_row = tk.Frame(nav, bg=C_BG)
        btn_row.pack(fill="x")

        self._btn_back = tk.Button(
            btn_row,
            text="<< Back",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 11, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self._on_back,
        )
        self._btn_back.pack(side="left")
        self._btn_back.bind("<Enter>", lambda e: self._btn_back.configure(bg=C_BORDER))
        self._btn_back.bind("<Leave>", lambda e: self._btn_back.configure(bg=C_CARD))

        self._btn_again = tk.Button(
            btn_row,
            text="Scan Again",
            bg=C_CARD,
            fg=C_MUTED,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 10),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self._scan_again,
        )
        self._btn_again.pack(side="right")
        self._btn_again.bind("<Enter>", lambda e: self._btn_again.configure(bg=C_BORDER))
        self._btn_again.bind("<Leave>", lambda e: self._btn_again.configure(bg=C_CARD))

        self._btn_next = tk.Button(
            btn_row,
            text="Next >>",
            bg=C_BLUE,
            fg=C_WHITE,
            activebackground=C_BLUE_LT,
            activeforeground=C_WHITE,
            font=("Courier New", 11, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self._on_next,
        )
        self._btn_next.pack(side="right", padx=(0, 8))
        self._btn_next.bind("<Enter>", lambda e: self._btn_next.configure(bg=C_BLUE_LT))
        self._btn_next.bind("<Leave>", lambda e: self._btn_next.configure(bg=C_BLUE))


        self._btn_again = tk.Button(
            btn_row,
            text="Scan Again",
            bg=C_CARD,
            fg=C_MUTED,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 10),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self._scan_again,
        )
        self._btn_again.pack(side="right")
        self._btn_again.bind("<Enter>", lambda e: self._btn_again.configure(bg=C_BORDER))
        self._btn_again.bind("<Leave>", lambda e: self._btn_again.configure(bg=C_CARD))

        self._btn_next = tk.Button(
            btn_row,
            text="Next >>",
            bg=C_BLUE,
            fg=C_WHITE,
            activebackground=C_BLUE_LT,
            activeforeground=C_WHITE,
            font=("Courier New", 11, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=14,
            pady=10,
            command=self._on_next,
        )
        self._btn_next.pack(side="right", padx=(0, 8))
        self._btn_next.bind("<Enter>", lambda e: self._btn_next.configure(bg=C_BLUE_LT))
        self._btn_next.bind("<Leave>", lambda e: self._btn_next.configure(bg=C_BLUE))

