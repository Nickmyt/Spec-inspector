"""Minimal desktop UI (tkinter, ships with Python on Windows and macOS)."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .detect import SystemSpecs, detect
from .guides import TIER_TITLES, build_guide, build_report
from .recommend import USE_CASES, load_catalog, recommend

CONTEXTS = ("4096", "8192", "16384", "32768")
TAB_NAMES = {"recommended": "Recommended", "light": "Light", "stretch": "Stretch"}


def _mono() -> tuple[str, int]:
    import platform
    return {"Windows": ("Consolas", 10), "Darwin": ("Menlo", 12)}.get(platform.system(), ("DejaVu Sans Mono", 10))


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.specs: SystemSpecs | None = None
        self.catalog = load_catalog()
        self.guides = {}
        root.title("Spec-inspector")
        root.geometry("860x680")
        root.minsize(640, 480)

        pad = {"padx": 12, "pady": 6}
        bar = ttk.Frame(root)
        bar.pack(fill="x", **pad)
        ttk.Label(bar, text="Use case").pack(side="left")
        self.use_case = tk.StringVar(value="general")
        uc = ttk.Combobox(bar, textvariable=self.use_case, values=USE_CASES, state="readonly", width=10)
        uc.pack(side="left", padx=(4, 14))
        ttk.Label(bar, text="Context").pack(side="left")
        self.ctx = tk.StringVar(value="8192")
        cx = ttk.Combobox(bar, textvariable=self.ctx, values=CONTEXTS, state="readonly", width=7)
        cx.pack(side="left", padx=(4, 14))
        for w in (uc, cx):
            w.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
        self.save_btn = ttk.Button(bar, text="Save report…", command=self.save, state="disabled")
        self.save_btn.pack(side="right")
        self.scan_btn = ttk.Button(bar, text="Rescan", command=self.scan)
        self.scan_btn.pack(side="right", padx=6)

        mono = _mono()
        frame = ttk.LabelFrame(root, text="Your system")
        frame.pack(fill="x", **pad)
        self.specs_box = tk.Text(frame, height=7, font=mono, relief="flat", wrap="none", borderwidth=6)
        self.specs_box.pack(fill="x")

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, **pad)
        self.tab_text = {}
        for tier, label in TAB_NAMES.items():
            f = ttk.Frame(self.tabs)
            self.tabs.add(f, text=label)
            row = ttk.Frame(f)
            row.pack(fill="x", pady=(6, 0))
            ttk.Button(row, text="Copy config", command=lambda t=tier: self.copy_config(t)).pack(side="right", padx=6)
            txt = tk.Text(f, wrap="word", font=mono, relief="flat", borderwidth=8)
            sb = ttk.Scrollbar(f, command=txt.yview)
            txt.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            txt.pack(fill="both", expand=True)
            self.tab_text[tier] = txt

        self.status = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.status, foreground="gray").pack(fill="x", padx=12, pady=(0, 8))
        self.scan()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _set(widget: tk.Text, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def scan(self) -> None:
        self.scan_btn.configure(state="disabled")
        self.status.set("Scanning hardware…")
        self._set(self.specs_box, "Scanning…")

        def work():
            try:
                specs = detect()
                self.root.after(0, lambda: self._scanned(specs))
            except Exception as e:  # pragma: no cover - defensive
                self.root.after(0, lambda: self._failed(e))

        threading.Thread(target=work, daemon=True).start()

    def _scanned(self, specs: SystemSpecs) -> None:
        self.specs = specs
        self._set(self.specs_box, specs.summary())
        self.scan_btn.configure(state="normal")
        self.save_btn.configure(state="normal")
        self.refresh()

    def _failed(self, err: Exception) -> None:
        self.scan_btn.configure(state="normal")
        self.status.set(f"Scan failed: {err}")

    def refresh(self) -> None:
        if not self.specs:
            return
        uc, ctx = self.use_case.get(), int(self.ctx.get())
        self.recs = recommend(self.specs, uc, ctx, self.catalog)
        self.guides = {}
        for r in self.recs:
            g = build_guide(r, self.specs, uc, ctx)
            self.guides[r.tier] = g
            self._set(self.tab_text[r.tier], g.text() if g else f"{TIER_TITLES[r.tier]}\n\n{r.why}")
            idx = list(TAB_NAMES).index(r.tier)
            self.tabs.tab(idx, text=f"{TAB_NAMES[r.tier]}: {r.fit.model.name}" if r.fit else TAB_NAMES[r.tier])
        self.status.set("Speeds and memory use are estimates, not benchmarks.")

    def copy_config(self, tier: str) -> None:
        g = self.guides.get(tier)
        if not g:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(g.config)
        self.status.set(f"Copied the {g.config_title} for {TAB_NAMES[tier]} to the clipboard.")

    def save(self) -> None:
        if not self.specs:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".md", initialfile="spec-inspector-report.md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt")])
        if not path:
            return
        report = build_report(self.specs, self.recs, self.use_case.get(), int(self.ctx.get()))
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(report)
            self.status.set(f"Saved {path}")
        except OSError as e:
            messagebox.showerror("Could not save", str(e))


def run() -> None:
    try:  # crisp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        pass
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use("vista" if "vista" in ttk.Style(root).theme_names() else
                                  "aqua" if "aqua" in ttk.Style(root).theme_names() else "clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()
