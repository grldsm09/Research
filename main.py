import tkinter as tk
from dotenv import load_dotenv

load_dotenv()

from ui.home import App

SPLASH_TIME = 3000  # 2 seconds


class SplashScreen(tk.Tk):
    def __init__(self):
        super().__init__()

        self.overrideredirect(True)
        self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")
        self.configure(bg="#0d1117")

        frame = tk.Frame(self, bg="#0d1117")
        frame.pack(expand=True, fill="both")

        tk.Label(
            frame,
            text="HELLO, WELCOME",
            font=("Arial", 24, "bold"),
            fg="white",
            bg="#0d1117"
        ).pack(expand=True)

        tk.Label(
            frame,
            text="Initializing system...",
            font=("Arial", 14),
            fg="#9aa4b2",
            bg="#0d1117"
        ).pack(pady=(0, 50))

        self.after(SPLASH_TIME, self.open_main)

    def open_main(self):
        self.destroy()
        app = App()
        app.mainloop()


if __name__ == "__main__":
    SplashScreen().mainloop()
