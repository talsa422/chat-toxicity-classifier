"""Desktop chat-style test interface for the toxicity classifier.

Pure Tkinter (ships with Python) - no server, no browser needed.
Run with: python app.py
"""

import os
import sys
import tkinter as tk
from collections import Counter
from tkinter import scrolledtext

import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_loader import LABEL_NAMES  # noqa: E402
from lexicon import lexicon_severity  # noqa: E402
from preprocess import clean_text  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

LABEL_COLORS = {
    "non-toxic": "#2ecc71",
    "moderately-toxic": "#f1c40f",
    "highly-toxic": "#e74c3c",
}


class ToxicityChatApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Oyun Sohbeti Toksiklik Sınıflandırıcı")
        self.root.geometry("520x600")
        self.root.configure(bg="#1e1e1e")

        self.counts = Counter()

        try:
            self.vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
            self.model = joblib.load(os.path.join(MODELS_DIR, "classifier.joblib"))
        except FileNotFoundError:
            self.vectorizer = None
            self.model = None

        self.chat_log = scrolledtext.ScrolledText(
            root,
            state="disabled",
            wrap="word",
            bg="#2b2b2b",
            fg="#e0e0e0",
            font=("Segoe UI", 10),
            padx=8,
            pady=8,
            borderwidth=0,
        )
        self.chat_log.pack(fill="both", expand=True, padx=10, pady=(10, 5))
        for label, color in LABEL_COLORS.items():
            self.chat_log.tag_config(label, foreground=color, font=("Segoe UI", 10, "bold"))

        if self.model is None:
            self._append("Model bulunamadı. Önce `python src/train.py` çalıştır.", "highly-toxic")

        input_frame = tk.Frame(root, bg="#1e1e1e")
        input_frame.pack(fill="x", padx=10, pady=(0, 5))

        self.entry = tk.Entry(input_frame, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True, ipady=5)
        self.entry.bind("<Return>", lambda event: self.send_message())
        self.entry.focus()

        send_btn = tk.Button(input_frame, text="Gönder", command=self.send_message)
        send_btn.pack(side="left", padx=(6, 0))

        stats_frame = tk.Frame(root, bg="#1e1e1e")
        stats_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.stats_label = tk.Label(
            stats_frame,
            text=self._stats_text(),
            bg="#1e1e1e",
            fg="#aaaaaa",
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
        )
        self.stats_label.pack(side="left", fill="x", expand=True)

        clear_btn = tk.Button(stats_frame, text="Sohbeti temizle", command=self.clear_chat)
        clear_btn.pack(side="right")

    def _stats_text(self):
        return "  ".join(f"{label}: {self.counts.get(label, 0)}" for label in LABEL_COLORS)

    def _append(self, text, label):
        self.chat_log.configure(state="normal")
        self.chat_log.insert("end", f"[{label}] ", label)
        self.chat_log.insert("end", f"{text}\n")
        self.chat_log.configure(state="disabled")
        self.chat_log.see("end")

    def send_message(self):
        message = self.entry.get().strip()
        if not message or self.model is None:
            return
        self.entry.delete(0, "end")

        vector = self.vectorizer.transform([clean_text(message)])
        prediction = self.model.predict(vector)[0]
        lexicon_match = lexicon_severity(message)
        severity = max(prediction, lexicon_match) if lexicon_match is not None else prediction
        label = LABEL_NAMES[severity]
        self.counts[label] += 1

        self._append(message, label)
        self.stats_label.config(text=self._stats_text())

    def clear_chat(self):
        self.chat_log.configure(state="normal")
        self.chat_log.delete("1.0", "end")
        self.chat_log.configure(state="disabled")
        self.counts.clear()
        self.stats_label.config(text=self._stats_text())


if __name__ == "__main__":
    root = tk.Tk()
    ToxicityChatApp(root)
    root.mainloop()
