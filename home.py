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

    # -- helpers ----------------------------------------------
    def _clear_content(self):
        for w in self._content.winfo_children():
            w.destroy()

    def _update_indicators(self):
        if self._page == "image":
            self._dot1.configure(text="[*]", fg=C_BLUE_LT)
            self._dot2.configure(text="[ ]", fg=C_MUTED)
            self._indicator_var.set("1 / 2  -  Annotated Image")
        else:
            self._dot1.configure(text="[ ]", fg=C_MUTED)
            self._dot2.configure(text="[*]", fg=C_BLUE_LT)
            self._indicator_var.set("2 / 2  -  RAG Feedback")

    # -- image helpers ----------------------------------------
    def _load_and_prepare_original_image(self):
        img = Image.open(self.annotated_path).convert("RGBA")

        # portrait fix
        w, h = img.size
        if w > h:
            img = img.rotate(90, expand=True)

        self._original_img = img

    def _render_zoomed_image(self):
        if self._original_img is None or self._img_canvas is None:
            return

        self.update_idletasks()
        avail_w = self._img_canvas.winfo_width() or (LCD_W - 40)
        avail_h = self._img_canvas.winfo_height() or (LCD_H - 180)

        base_img = fit_image(self._original_img, avail_w, avail_h)
        self._base_fit_w, self._base_fit_h = base_img.size

        new_w = max(1, int(self._base_fit_w * self._zoom_scale))
        new_h = max(1, int(self._base_fit_h * self._zoom_scale))
        self._display_img = base_img.resize((new_w, new_h), Image.LANCZOS)

        self._img_tk = ImageTk.PhotoImage(self._display_img)

        self._img_canvas.delete("all")
        self._img_canvas.create_image(0, 0, anchor="nw", image=self._img_tk)
        self._img_canvas.config(scrollregion=(0, 0, new_w, new_h))


    def _zoom_image(self, factor: float):
        self._zoom_scale *= factor
        if self._zoom_scale < 0.3:
            self._zoom_scale = 0.3
        if self._zoom_scale > 4.0:
            self._zoom_scale = 4.0
        self._render_zoomed_image()

    def _reset_zoom(self):
        self._zoom_scale = 1.0
        self._render_zoomed_image()

    def _on_image_mousewheel(self, event):
        if event.delta > 0:
            self._zoom_image(1.1)
        else:
            self._zoom_image(0.9)

    def _start_canvas_pan(self, event):
        if self._img_canvas is not None:
            self._img_canvas.scan_mark(event.x, event.y)

    def _do_canvas_pan(self, event):
        if self._img_canvas is not None:
            self._img_canvas.scan_dragto(event.x, event.y, gain=1)

    def _bind_mousewheel_to_text(self, widget: tk.Text):
        def _on_mousewheel(event):
            step = event.delta // 120 if event.delta else 0
            if step == 0:
                step = 1 if event.delta < 0 else -1
            widget.yview_scroll(-1 * step, "units")
            return "break"

        def _on_linux_up(event):
            widget.yview_scroll(-1, "units")
            return "break"

        def _on_linux_down(event):
            widget.yview_scroll(1, "units")
            return "break"


        widget.bind("<MouseWheel>", _on_mousewheel)
        widget.bind("<Button-4>", _on_linux_up)
        widget.bind("<Button-5>", _on_linux_down)

    def _bind_touch_scroll_to_text(self, widget: tk.Text):
        def _touch_start(event):
            widget.scan_mark(event.x, event.y)
            return "break"

        def _touch_move(event):
            widget.scan_dragto(event.x, event.y, gain=1)
            return "break"

        widget.bind("<Button-1>", _touch_start)
        widget.bind("<B1-Motion>", _touch_move)

    # -- PAGE 1 : annotated image ------------------------------
    def _show_image_page(self):
        self._page = "image"
        self._clear_content()
        self._update_indicators()

        top = tk.Frame(self._content, bg=C_CARD)
        top.pack(fill="x", pady=(0, 6))

        tk.Label(
            top,
            text="Annotated Diagram",
            bg=C_CARD,
            fg=C_TEXT,
            font=("Courier New", 11, "bold"),
        ).pack(side="left")

        zoom_bar = tk.Frame(top, bg=C_CARD)
        zoom_bar.pack(side="right")

        btn_zoom_out = tk.Button(
            zoom_bar,
            text="-",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 11, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=10,
            pady=4,
            command=lambda: self._zoom_image(0.9),
        )
        btn_zoom_out.pack(side="left", padx=(0, 4))

        btn_zoom_reset = tk.Button(
            zoom_bar,
            text="Reset",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 9, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=10,
            pady=4,
            command=self._reset_zoom,
        )
        btn_zoom_reset.pack(side="left", padx=(0, 4))


        btn_zoom_in = tk.Button(
            zoom_bar,
            text="+",
            bg=C_CARD,
            fg=C_TEXT,
            activebackground=C_BORDER,
            activeforeground=C_WHITE,
            font=("Courier New", 11, "bold"),
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=10,
            pady=4,
            command=lambda: self._zoom_image(1.1),
        )
        btn_zoom_in.pack(side="left")

        canvas_wrap = tk.Frame(self._content, bg="#0a0e14")
        canvas_wrap.pack(fill="both", expand=True)

        holder = tk.Canvas(
            canvas_wrap,
            bg="#0a0e14",
            highlightthickness=0,
            relief="flat",
            xscrollincrement=1,
            yscrollincrement=1,
        )
        holder.pack(fill="both", expand=True)
        self._img_canvas = holder

        try:
            self._load_and_prepare_original_image()
            self._zoom_scale = 1.0
            self._render_zoomed_image()

            holder.bind("<MouseWheel>", self._on_image_mousewheel)
            holder.bind("<Button-4>", lambda e: self._zoom_image(1.1))
            holder.bind("<Button-5>", lambda e: self._zoom_image(0.9))

            holder.bind("<Button-1>", self._start_canvas_pan)
            holder.bind("<B1-Motion>", self._do_canvas_pan)
            holder.bind("<Configure>", lambda e: self._render_zoomed_image())

        except Exception as exc:
            holder.delete("all")
            holder.create_text(
                20,
                20,
                anchor="nw",
                text=f"[Image error]\n{exc}",
                fill=C_RED,
                font=("Courier New", 9),
            )

        self._btn_back.pack_forget()
        self._btn_next.configure(state="normal", fg=C_WHITE, bg=C_BLUE)

    # -- PAGE 2 : feedback text -------------------------------
    def _show_feedback_page(self):
        self._page = "feedback"
        self._clear_content()
        self._update_indicators()

        tk.Label(
            self._content,
            text="RAG-Based Corrective Feedback",
            bg=C_CARD,
            fg=C_TEXT,
            font=("Courier New", 11, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        frame = tk.Frame(self._content, bg=C_CARD)
        frame.pack(fill="both", expand=True)

        txt = tk.Text(
            frame,
            wrap="word",
            font=("Courier New", 10),
            bg="#0d1117",
            fg=C_TEXT,
            insertbackground=C_TEXT,
            selectbackground=C_BLUE,
            relief="flat",
            bd=0,
            padx=10,
            pady=10,
        )

        scr = tk.Scrollbar(
            frame,
            orient="vertical",
            command=txt.yview,
            bg=C_CARD,
            troughcolor=C_CARD,
            activebackground=C_BLUE_LT,
        )

        txt.configure(yscrollcommand=scr.set)
        txt.pack(side="left", fill="both", expand=True)
        scr.pack(side="right", fill="y")

        txt.insert("end", self.feedback_text)
        txt.configure(state="disabled")

        self._bind_mousewheel_to_text(txt)
        self._bind_touch_scroll_to_text(txt)

        self._btn_back.pack(side="left")
        self._btn_next.configure(state="disabled", fg="#4b5563", bg=C_CARD)


    # -- navigation -------------------------------------------
    def _on_next(self):
        if self._page == "image":
            self._show_feedback_page()

    def _on_back(self):
        if self._page == "feedback":
            self._show_image_page()

    def _scan_again(self):
        self.destroy()
        if callable(self._on_close):
            self._on_close()
