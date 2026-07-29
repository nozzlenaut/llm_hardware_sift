from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import threading
import tkinter as tk
import traceback
import webbrowser
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .backend import BackendChoice, available_backends, backend_label, recommend_backend
from .hardware import detect_hardware
from .llama_bench import (
    LlamaBenchError,
    configured_backend_details,
    configured_llama_bench,
    list_devices,
    setup_llama_cpp,
    validate_backend,
)
from .model_ladder import (
    DEFAULT_LADDER_FILE,
    DEFAULT_MODEL_DIR,
    LadderModel,
    ModelLadder,
    load_ladder,
)
from .models import HardwareInfo
from .recovery import find_resume_model_id
from .submission import (
    create_submission_folder,
    github_submission_url,
    suite_record_paths,
    validate_normalized_record,
)
from .suite import RUNNER_VERSION, SuiteControl, SuiteEvent, SuiteOutcome, run_suite

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"
COLORS = {
    "window": "#0b1220",
    "panel": "#111b2e",
    "panel_2": "#162238",
    "border": "#263650",
    "text": "#f2f5fb",
    "muted": "#a8b5c9",
    "accent": "#5bc0eb",
    "accent_dark": "#277da1",
    "success": "#45d483",
    "warning": "#f7b955",
    "danger": "#ff6b6b",
}


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.2f} {unit}" if unit == "GiB" else f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{value} B"


def format_duration(value: float) -> str:
    seconds = max(0, int(round(value)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {remaining_seconds:02d}s"
    hours, remaining_minutes = divmod(minutes, 60)
    return f"{hours}h {remaining_minutes:02d}m"


def model_description(model: LadderModel) -> str:
    if model.optional:
        return "Optional homelab capacity tier; one large model at a time"
    size = model.parameters_billion
    if size < 1:
        return "Quick baseline and backend sanity check"
    if size < 3:
        return "Small local assistant tier"
    if size < 6:
        return "Light general-purpose model tier"
    if size < 10:
        return "Common desktop and handheld tier"
    if size < 20:
        return "Larger reasoning and coding tier"
    return "Capacity-boundary test; failure is useful data"


def open_path(path: Path) -> None:
    path = path.resolve()
    if platform.system() == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class QueueWriter:
    def __init__(self, messages: queue.Queue[tuple[object, ...]]) -> None:
        self.messages = messages
        self._buffer = ""

    def write(self, value: str) -> int:
        self._buffer += value
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self.messages.put(("log", line.rstrip()))
        return len(value)

    def flush(self) -> None:
        if self._buffer.strip():
            self.messages.put(("log", self._buffer.rstrip()))
        self._buffer = ""


class HardwareSiftApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"LLM Hardware Sift — {RUNNER_VERSION}")
        self.geometry("1180x820")
        self.minsize(980, 680)
        self.configure(bg=COLORS["window"])
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.messages: queue.Queue[tuple[object, ...]] = queue.Queue()
        self.hardware = None
        self.ladder: ModelLadder = load_ladder(DEFAULT_LADDER_FILE)
        self.control: SuiteControl | None = None
        self.worker: threading.Thread | None = None
        self.latest_outcome: SuiteOutcome | None = None
        self.latest_submission_folder: Path | None = None
        self.last_completed_model_id: str | None = None
        self.backend_ready = False
        self.suite_active = False
        self.closing_after_cancel = False

        self.backend_var = tk.StringVar()
        self.start_model_var = tk.StringVar()
        self.max_model_var = tk.StringVar()
        self.keep_models_var = tk.BooleanVar(value=False)
        self.output_dir_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.status_var = tk.StringVar(value="Checking this machine…")
        self.current_model_var = tk.StringVar(value="Waiting to start")
        self.overall_text_var = tk.StringVar(value="Overall progress")
        self.model_text_var = tk.StringVar(value="Current model")
        self.device_var = tk.StringVar(value="Detecting device…")
        self.cpu_var = tk.StringVar(value="Detecting processor…")
        self.gpu_var = tk.StringVar(value="Detecting accelerator…")
        self.memory_var = tk.StringVar(value="Detecting memory…")
        self.backend_status_var = tk.StringVar(
            value="Checking installed benchmark engine…"
        )
        self.backend_reason_var = tk.StringVar(value="")

        self._configure_styles()
        self._build_ui()
        self._populate_ladder()
        self._restore_interrupted_run()
        self.after(100, self._poll_messages)
        self._start_hardware_detection()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10))
        style.configure("App.TFrame", background=COLORS["window"])
        style.configure(
            "Panel.TFrame",
            background=COLORS["panel"],
            bordercolor=COLORS["border"],
            relief="solid",
            borderwidth=1,
        )
        style.configure(
            "Panel.TLabel", background=COLORS["panel"], foreground=COLORS["text"]
        )
        style.configure(
            "Muted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"]
        )
        style.configure(
            "Header.TLabel",
            background=COLORS["window"],
            foreground=COLORS["text"],
            font=("Segoe UI Semibold", 22),
        )
        style.configure(
            "Subheader.TLabel",
            background=COLORS["window"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 10),
        )
        style.configure(
            "CardTitle.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["text"],
            font=("Segoe UI Semibold", 11),
        )
        style.configure(
            "Primary.TButton",
            background=COLORS["accent_dark"],
            foreground="white",
            padding=(14, 9),
            font=("Segoe UI Semibold", 10),
            borderwidth=0,
        )
        style.map(
            "Primary.TButton",
            background=[("active", COLORS["accent"]), ("disabled", COLORS["border"])],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure(
            "Secondary.TButton",
            background=COLORS["panel_2"],
            foreground=COLORS["text"],
            padding=(11, 8),
            bordercolor=COLORS["border"],
        )
        style.map(
            "Secondary.TButton",
            background=[("active", COLORS["border"]), ("disabled", COLORS["panel"])],
            foreground=[("disabled", COLORS["muted"])],
        )
        style.configure(
            "Danger.TButton",
            background="#5b2833",
            foreground="white",
            padding=(11, 8),
        )
        style.map("Danger.TButton", background=[("active", "#813847")])
        style.configure(
            "Dark.TCombobox",
            fieldbackground=COLORS["panel_2"],
            background=COLORS["panel_2"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            bordercolor=COLORS["border"],
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", COLORS["panel_2"])],
            foreground=[("readonly", COLORS["text"])],
        )
        style.configure(
            "Dark.Treeview",
            background=COLORS["panel_2"],
            fieldbackground=COLORS["panel_2"],
            foreground=COLORS["text"],
            rowheight=31,
            borderwidth=0,
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=COLORS["panel"],
            foreground=COLORS["muted"],
            relief="flat",
            font=("Segoe UI Semibold", 9),
        )
        style.map("Dark.Treeview", background=[("selected", COLORS["accent_dark"])])
        style.configure(
            "Sift.Horizontal.TProgressbar",
            troughcolor=COLORS["panel_2"],
            background=COLORS["accent"],
            bordercolor=COLORS["panel_2"],
            lightcolor=COLORS["accent"],
            darkcolor=COLORS["accent"],
        )
        style.configure(
            "Dark.TCheckbutton",
            background=COLORS["panel"],
            foreground=COLORS["text"],
        )
        style.map("Dark.TCheckbutton", background=[("active", COLORS["panel"])])

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, style="App.TFrame", padding=(22, 18))
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=3)
        outer.rowconfigure(5, weight=2)

        header = ttk.Frame(outer, style="App.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="LLM Hardware Sift", style="Header.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            header,
            text="Same exact models. Same exact test. Hardware differences you can actually compare.",
            style="Subheader.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.status_label = tk.Label(
            header,
            textvariable=self.status_var,
            bg=COLORS["panel_2"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 9),
            padx=12,
            pady=7,
        )
        self.status_label.grid(row=0, column=1, rowspan=2, sticky="e")

        cards = ttk.Frame(outer, style="App.TFrame")
        cards.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        cards.columnconfigure(0, weight=3, uniform="cards")
        cards.columnconfigure(1, weight=2, uniform="cards")

        system = ttk.Frame(cards, style="Panel.TFrame", padding=14)
        system.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        system.columnconfigure(1, weight=1)
        ttk.Label(system, text="This machine", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )
        for row, (label, variable) in enumerate(
            (
                ("Device", self.device_var),
                ("Processor", self.cpu_var),
                ("Graphics", self.gpu_var),
                ("Memory", self.memory_var),
            ),
            start=1,
        ):
            ttk.Label(system, text=label, style="Muted.TLabel").grid(
                row=row, column=0, sticky="nw", padx=(0, 12), pady=2
            )
            ttk.Label(
                system,
                textvariable=variable,
                style="Panel.TLabel",
                wraplength=610,
            ).grid(row=row, column=1, sticky="w", pady=2)

        backend = ttk.Frame(cards, style="Panel.TFrame", padding=14)
        backend.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        backend.columnconfigure(0, weight=1)
        ttk.Label(backend, text="Benchmark backend", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        self.backend_combo = ttk.Combobox(
            backend,
            textvariable=self.backend_var,
            state="readonly",
            style="Dark.TCombobox",
        )
        self.backend_combo.grid(row=1, column=0, sticky="ew")
        self.backend_combo.bind("<<ComboboxSelected>>", self._backend_changed)
        ttk.Label(
            backend,
            textvariable=self.backend_status_var,
            style="Panel.TLabel",
            wraplength=390,
        ).grid(row=2, column=0, sticky="w", pady=(8, 2))
        ttk.Label(
            backend,
            textvariable=self.backend_reason_var,
            style="Muted.TLabel",
            wraplength=390,
        ).grid(row=3, column=0, sticky="w", pady=(0, 8))
        self.setup_button = ttk.Button(
            backend,
            text="Set up / repair backend",
            command=self._setup_only,
            style="Secondary.TButton",
        )
        self.setup_button.grid(row=4, column=0, sticky="w")

        options = ttk.Frame(outer, style="Panel.TFrame", padding=(14, 10))
        options.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        options.columnconfigure(5, weight=1)
        ttk.Label(options, text="Start at", style="Muted.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.start_combo = ttk.Combobox(
            options,
            textvariable=self.start_model_var,
            state="readonly",
            width=25,
            style="Dark.TCombobox",
        )
        self.start_combo.grid(row=0, column=1, sticky="w", padx=(0, 16))
        ttk.Label(options, text="Largest model", style="Muted.TLabel").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        self.max_combo = ttk.Combobox(
            options,
            textvariable=self.max_model_var,
            state="readonly",
            width=25,
            style="Dark.TCombobox",
        )
        self.max_combo.grid(row=0, column=3, sticky="w", padx=(0, 16))
        self.keep_models_check = ttk.Checkbutton(
            options,
            text="Keep downloaded models",
            variable=self.keep_models_var,
            style="Dark.TCheckbutton",
        )
        self.keep_models_check.grid(row=0, column=4, sticky="w")
        self.output_button = ttk.Button(
            options,
            text="Results folder…",
            command=self._choose_output_dir,
            style="Secondary.TButton",
        )
        self.output_button.grid(row=0, column=6, sticky="e")

        ladder_panel = ttk.Frame(outer, style="Panel.TFrame", padding=(12, 8))
        ladder_panel.grid(row=3, column=0, sticky="nsew", pady=(0, 8))
        ladder_panel.columnconfigure(0, weight=1)
        ladder_panel.rowconfigure(1, weight=1)
        ttk.Label(
            ladder_panel,
            text="Standard model ladder + optional homelab extension",
            style="CardTitle.TLabel",
        ).grid(row=0, column=0, sticky="w", padx=2, pady=(0, 6))
        self.ladder_tree = ttk.Treeview(
            ladder_panel,
            columns=("tier", "model", "description", "quant", "download", "result"),
            show="headings",
            style="Dark.Treeview",
            height=7,
        )
        headings = {
            "tier": "#",
            "model": "Exact model",
            "description": "What this tier tells you",
            "quant": "Quant",
            "download": "Download",
            "result": "Status / result",
        }
        widths = {
            "tier": 35,
            "model": 180,
            "description": 310,
            "quant": 75,
            "download": 90,
            "result": 190,
        }
        for name, heading in headings.items():
            self.ladder_tree.heading(name, text=heading, anchor="w")
            self.ladder_tree.column(
                name,
                width=widths[name],
                minwidth=widths[name],
                stretch=name in {"description", "result"},
                anchor="w",
            )
        self.ladder_tree.tag_configure("complete", foreground=COLORS["success"])
        self.ladder_tree.tag_configure("failed", foreground=COLORS["danger"])
        self.ladder_tree.tag_configure("current", foreground=COLORS["accent"])
        self.ladder_tree.tag_configure("waiting", foreground=COLORS["text"])
        self.ladder_tree.grid(row=1, column=0, sticky="nsew")

        progress_panel = ttk.Frame(outer, style="Panel.TFrame", padding=12)
        progress_panel.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        progress_panel.columnconfigure(0, weight=1)
        progress_panel.columnconfigure(1, weight=1)

        left_progress = ttk.Frame(progress_panel, style="Panel.TFrame")
        left_progress.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        left_progress.columnconfigure(0, weight=1)
        ttk.Label(
            left_progress, textvariable=self.overall_text_var, style="Panel.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.overall_progress = ttk.Progressbar(
            left_progress,
            maximum=100,
            style="Sift.Horizontal.TProgressbar",
        )
        self.overall_progress.grid(row=1, column=0, sticky="ew")

        right_progress = ttk.Frame(progress_panel, style="Panel.TFrame")
        right_progress.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        right_progress.columnconfigure(0, weight=1)
        ttk.Label(
            right_progress, textvariable=self.model_text_var, style="Panel.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))
        self.model_progress = ttk.Progressbar(
            right_progress,
            maximum=100,
            style="Sift.Horizontal.TProgressbar",
        )
        self.model_progress.grid(row=1, column=0, sticky="ew")

        lower = ttk.Frame(outer, style="Panel.TFrame", padding=12)
        lower.grid(row=5, column=0, sticky="nsew")
        lower.columnconfigure(0, weight=1)
        lower.rowconfigure(1, weight=1)
        ttk.Label(
            lower, textvariable=self.current_model_var, style="CardTitle.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.log = scrolledtext.ScrolledText(
            lower,
            height=8,
            wrap="word",
            bg="#08101c",
            fg="#d7e1ef",
            insertbackground="white",
            selectbackground=COLORS["accent_dark"],
            relief="flat",
            borderwidth=0,
            font=("Cascadia Mono", 9),
            state="disabled",
        )
        self.log.grid(row=1, column=0, sticky="nsew", pady=(0, 10))

        controls = ttk.Frame(lower, style="Panel.TFrame")
        controls.grid(row=2, column=0, sticky="ew")
        self.start_button = ttk.Button(
            controls,
            text="Start benchmark",
            command=self._start_benchmark,
            style="Primary.TButton",
        )
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(
            controls,
            text="Stop after this model",
            command=self._stop_after_current,
            style="Secondary.TButton",
            state="disabled",
        )
        self.stop_button.pack(side="left", padx=(8, 0))
        self.cancel_button = ttk.Button(
            controls,
            text="Cancel now",
            command=self._cancel_now,
            style="Danger.TButton",
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.submit_button = ttk.Button(
            controls,
            text="Review & submit…",
            command=self._review_submission,
            style="Secondary.TButton",
            state="disabled",
        )
        self.submit_button.pack(side="right")
        self.open_results_button = ttk.Button(
            controls,
            text="Open results",
            command=self._open_results,
            style="Secondary.TButton",
        )
        self.open_results_button.pack(side="right", padx=(0, 8))

    def _populate_ladder(self) -> None:
        models = self.ladder.ordered_models()
        labels = [self._model_label(model) for model in models]
        self.start_combo["values"] = labels
        self.max_combo["values"] = labels
        self.start_model_var.set(labels[0])
        self.max_model_var.set(self._model_label(self.ladder.default_models()[-1]))
        for model in models:
            self.ladder_tree.insert(
                "",
                "end",
                iid=model.model_id,
                values=(
                    model.order,
                    model.display_name,
                    model_description(model),
                    model.quantization,
                    format_bytes(model.size_bytes),
                    "Waiting",
                ),
                tags=("waiting",),
            )

    def _model_label(self, model: LadderModel) -> str:
        prefix = "Homelab · " if model.optional else ""
        return f"{prefix}{model.parameters_billion:g}B — {model.display_name}"

    def _set_start_model(self, model_id: str) -> None:
        model = next(
            (
                item
                for item in self.ladder.ordered_models()
                if item.model_id == model_id
            ),
            None,
        )
        if model:
            self.start_model_var.set(self._model_label(model))

    def _restore_interrupted_run(self) -> None:
        suites_dir = DEFAULT_OUTPUT_DIR / "suites"
        suite_files = sorted(
            suites_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not suite_files:
            return
        model_id = find_resume_model_id(
            self.ladder,
            suite_files[0],
            DEFAULT_MODEL_DIR,
        )
        if not model_id:
            return
        self._set_start_model(model_id)
        model = next(item for item in self.ladder.models if item.model_id == model_id)
        self.current_model_var.set(
            f"Interrupted run found — ready to resume at {model.display_name}"
        )
        self._append_log(
            f"Recovery: start model set to {model.display_name}. "
            "Completed result files were left untouched."
        )

    def _start_hardware_detection(self) -> None:
        def work() -> None:
            try:
                hardware = detect_hardware()
                recommendation = recommend_backend(hardware)
                details = configured_backend_details()
                executable = configured_llama_bench()
                device_output = None
                if executable:
                    try:
                        device_output = list_devices(executable)
                    except LlamaBenchError:
                        executable = None
                self.messages.put(
                    (
                        "hardware",
                        hardware,
                        recommendation,
                        details,
                        executable,
                        device_output,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep the GUI alive at its thread boundary
                self.messages.put(
                    (
                        "error",
                        "Hardware detection failed",
                        str(exc),
                        traceback.format_exc(),
                    )
                )

        threading.Thread(target=work, name="hardware-detection", daemon=True).start()

    def _backend_changed(self, _event: object | None = None) -> None:
        selected = self._selected_backend_id()
        details = configured_backend_details() or {}
        self.backend_ready = bool(
            configured_llama_bench() and details.get("backend") == selected
        )
        if self.backend_ready:
            self.backend_status_var.set(f"Ready: {backend_label(selected)}")
        else:
            self.backend_status_var.set(
                "Not installed yet; setup will run automatically."
            )

    def _selected_backend_id(self) -> str:
        selected_label = self.backend_var.get()
        for backend_id in available_backends():
            if backend_label(backend_id) == selected_label:
                return backend_id
        return available_backends()[0]

    def _selected_models(self) -> list[LadderModel]:
        models = self.ladder.ordered_models()
        labels = {self._model_label(model): model for model in models}
        start = labels[self.start_model_var.get()]
        maximum = labels[self.max_model_var.get()]
        if start.order > maximum.order:
            raise ValueError("The start model cannot come after the largest model.")
        return [
            model for model in models if start.order <= model.order <= maximum.order
        ]

    def _choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(
            title="Choose where local benchmark results should be saved",
            initialdir=self.output_dir_var.get(),
        )
        if selected:
            self.output_dir_var.set(selected)
            self._append_log(f"Results will be saved under: {selected}")

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        readonly = "disabled" if busy else "readonly"
        self.start_button.configure(state=state)
        self.setup_button.configure(state=state)
        self.output_button.configure(state=state)
        self.backend_combo.configure(state=readonly)
        self.start_combo.configure(state=readonly)
        self.max_combo.configure(state=readonly)
        self.keep_models_check.configure(state=state)
        if not busy:
            self.stop_button.configure(state="disabled")
            self.cancel_button.configure(state="disabled")
            if self.latest_outcome:
                self.submit_button.configure(state="normal")

    def _setup_only(self) -> None:
        self._launch_worker(run_after_setup=False)

    def _start_benchmark(self) -> None:
        try:
            selected_models = self._selected_models()
        except ValueError as exc:
            messagebox.showerror("Model selection", str(exc), parent=self)
            return
        homelab_models = [model for model in selected_models if model.optional]
        if homelab_models:
            model = homelab_models[-1]
            proceed = messagebox.askyesno(
                "Optional homelab extension",
                (
                    f"{model.display_name} is a {format_bytes(model.size_bytes)} "
                    "download and typically needs at least 64 GB of usable memory.\n\n"
                    "It switches to Qwen2.5 because the comparable Qwen3 dense "
                    "family ends at 32B. Its result is a separate capacity tier, "
                    "not a continuation of the Qwen3 performance curve.\n\n"
                    "This tests one model at a time; it does not measure "
                    "simultaneous-model concurrency.\n\nContinue?"
                ),
                parent=self,
            )
            if not proceed:
                return
        self._launch_worker(run_after_setup=True)

    def _launch_worker(self, run_after_setup: bool) -> None:
        if self.worker and self.worker.is_alive():
            return
        backend_id = self._selected_backend_id()
        selected_models = self._selected_models() if run_after_setup else []
        output_dir = Path(self.output_dir_var.get()).expanduser().resolve()
        keep_models = self.keep_models_var.get()
        self.control = SuiteControl()
        self.suite_active = False
        self.last_completed_model_id = None
        self._set_busy(True)
        if run_after_setup:
            self.submit_button.configure(state="disabled")
        self._set_status("Preparing benchmark…", "working")
        self.current_model_var.set("Preparing benchmark engine")
        if run_after_setup:
            self._reset_ladder_results()

        def work() -> None:
            writer = QueueWriter(self.messages)
            try:
                with redirect_stdout(writer), redirect_stderr(writer):
                    details = configured_backend_details() or {}
                    executable = configured_llama_bench()
                    if not executable or details.get("backend") != backend_id:
                        self.messages.put(
                            (
                                "state",
                                f"Installing {backend_label(backend_id)}…",
                                "working",
                            )
                        )
                        executable = setup_llama_cpp(backend_id)
                    device_output = validate_backend(executable, backend_id)
                    self.messages.put(
                        ("backend_ready", executable, backend_id, device_output)
                    )
                    if run_after_setup:
                        outcome = run_suite(
                            executable=executable,
                            ladder=self.ladder,
                            models=selected_models,
                            model_dir=DEFAULT_MODEL_DIR,
                            output_dir=output_dir,
                            keep_models=keep_models,
                            backend=backend_id,
                            control=self.control,
                            event_callback=lambda event: self.messages.put(
                                ("suite_event", event)
                            ),
                        )
                        self.messages.put(("suite_done", outcome))
                    else:
                        self.messages.put(("setup_done", executable))
            except Exception as exc:  # noqa: BLE001 - surface worker failures in the GUI
                self.messages.put(
                    (
                        "error",
                        "Benchmark setup or run failed",
                        str(exc),
                        traceback.format_exc(),
                    )
                )
            finally:
                writer.flush()
                self.messages.put(("worker_finished",))

        self.worker = threading.Thread(
            target=work, name="benchmark-worker", daemon=True
        )
        self.worker.start()

    def _poll_messages(self) -> None:
        try:
            while True:
                message = self.messages.get_nowait()
                kind = str(message[0])
                if kind == "log":
                    self._append_log(str(message[1]))
                elif kind == "hardware":
                    self._handle_hardware(*message[1:])
                elif kind == "state":
                    self._set_status(str(message[1]), str(message[2]))
                elif kind == "backend_ready":
                    self.backend_ready = True
                    backend_id = str(message[2])
                    self.backend_status_var.set(f"Ready: {backend_label(backend_id)}")
                    self._append_log(str(message[3]))
                elif kind == "suite_event":
                    self._handle_suite_event(message[1])  # type: ignore[arg-type]
                elif kind == "suite_done":
                    self.latest_outcome = message[1]  # type: ignore[assignment]
                    self.submit_button.configure(state="normal")
                elif kind == "setup_done":
                    self._set_status("Backend ready", "success")
                    self.current_model_var.set("Ready to benchmark")
                elif kind == "error":
                    self._handle_error(
                        str(message[1]), str(message[2]), str(message[3])
                    )
                elif kind == "worker_finished":
                    self._set_busy(False)
                    self.suite_active = False
                    if self.closing_after_cancel:
                        self.destroy()
                        return
        except queue.Empty:
            pass
        self.after(100, self._poll_messages)

    def _handle_hardware(
        self,
        hardware: HardwareInfo,
        recommendation: BackendChoice,
        details: dict[str, str] | None,
        executable: Path | None,
        device_output: str | None,
    ) -> None:
        self.hardware = hardware
        self.device_var.set(hardware.device_model or "Unknown device model")
        self.cpu_var.set(hardware.cpu)
        self.gpu_var.set(", ".join(hardware.gpu))
        installed = hardware.installed_ram_gb or hardware.ram_gb
        usable = hardware.usable_ram_gb or hardware.ram_gb
        memory_type = hardware.memory_type or "system"
        self.memory_var.set(
            f"{installed:.2f} GB installed · {usable:.2f} GB usable · {memory_type}"
        )

        backend_ids = available_backends()
        self.backend_combo["values"] = [backend_label(item) for item in backend_ids]
        recommended_id = recommendation.backend_id
        configured_id = details.get("backend") if details else None
        selected = configured_id if configured_id in backend_ids else recommended_id
        self.backend_var.set(backend_label(selected))
        self.backend_reason_var.set(recommendation.reason)
        self.backend_ready = bool(executable and configured_id == selected)
        if self.backend_ready:
            self.backend_status_var.set(f"Ready: {backend_label(selected)}")
            if device_output:
                self._append_log(str(device_output))
            self._set_status("Ready to benchmark", "ready")
        else:
            self.backend_status_var.set(
                "Not installed yet; setup will run automatically."
            )
            self._set_status("Ready for automatic setup", "ready")

    def _handle_suite_event(self, event: SuiteEvent) -> None:
        if event.kind == "log":
            self._append_log(event.message)
            return
        if event.overall_progress is not None:
            self.overall_progress["value"] = event.overall_progress
        if event.model_progress is not None and event.kind != "benchmark_started":
            if str(self.model_progress["mode"]) != "determinate":
                self.model_progress.stop()
                self.model_progress.configure(mode="determinate")
            self.model_progress["value"] = event.model_progress

        if event.kind == "suite_started":
            self.suite_active = True
            self.stop_button.configure(state="normal")
            self.cancel_button.configure(state="normal")
            self._set_status("Benchmark running", "working")
            self.overall_text_var.set(
                f"Overall progress · 0 of {event.payload.get('total_models', 0)} models"
            )
        elif event.kind == "model_started":
            index = event.payload.get("index")
            total = event.payload.get("total")
            self.current_model_var.set(f"Current: {event.message}")
            self.model_text_var.set(f"Current model · {event.message}")
            self.overall_text_var.set(f"Overall progress · model {index} of {total}")
            if event.model_id:
                self._set_tree_result(
                    event.model_id, "Downloading / verifying…", "current"
                )
        elif event.kind == "download_progress":
            downloaded = int(event.payload.get("downloaded") or 0)
            expected = int(event.payload.get("expected") or 0)
            percentage = min(100.0, downloaded / expected * 100) if expected else 0.0
            details = (
                f"{percentage:.1f}% · {format_bytes(downloaded)} / "
                f"{format_bytes(expected)}"
            )
            speed = event.payload.get("bytes_per_second")
            eta = event.payload.get("eta_seconds")
            if isinstance(speed, (int, float)) and speed > 0:
                details += f" · {format_bytes(int(speed))}/s"
            if isinstance(eta, (int, float)) and eta >= 0:
                details += f" · {format_duration(float(eta))} left"
            self.model_text_var.set(f"Current model · downloading {details}")
            if event.model_id:
                self._set_tree_result(
                    event.model_id,
                    f"Downloading {percentage:.1f}% · {format_bytes(downloaded)}",
                    "current",
                )
        elif event.kind == "benchmark_started":
            self.model_text_var.set(
                "Current model · benchmarking (four standardized tests)"
            )
            self.model_progress.configure(mode="indeterminate")
            self.model_progress.start(9)
            if event.model_id:
                self._set_tree_result(event.model_id, "Benchmarking…", "current")
        elif event.kind == "model_completed":
            self.model_progress.stop()
            self.model_progress.configure(mode="determinate")
            self.model_progress["value"] = 100
            generation = float(event.payload.get("generation_tps") or 0)
            prompt = float(event.payload.get("prompt_tps") or 0)
            if event.model_id:
                self.last_completed_model_id = event.model_id
                self._set_tree_result(
                    event.model_id,
                    f"{generation:.2f} gen · {prompt:.2f} prompt tok/s",
                    "complete",
                )
        elif event.kind == "model_failed":
            self.model_progress.stop()
            self.model_progress.configure(mode="determinate")
            self.model_progress["value"] = 100
            reason = str(event.payload.get("reason") or "failed").replace("_", " ")
            if event.model_id:
                self._set_tree_result(event.model_id, f"Stopped: {reason}", "failed")
            self._set_status(f"Stopped safely: {reason}", "warning")
        elif event.kind == "model_cancelled":
            self.model_progress.stop()
            self.model_progress.configure(mode="determinate")
            if event.model_id:
                self._set_tree_result(
                    event.model_id, "Cancelled; resumable files kept", "failed"
                )
                self._set_start_model(event.model_id)
        elif event.kind == "suite_finished":
            self.model_progress.stop()
            self.model_progress.configure(mode="determinate")
            status = str(event.payload.get("status"))
            completed = int(event.payload.get("completed") or 0)
            if status == "completed":
                self.overall_progress["value"] = 100
                self._set_status(f"Complete · {completed} models", "success")
                self.current_model_var.set("Benchmark complete — results saved locally")
            elif status == "failed":
                reason = str(event.payload.get("stop_reason") or "benchmark failure")
                friendly = reason.replace("_", " ")
                self._set_status(f"Stopped safely: {friendly}", "warning")
                self.current_model_var.set(
                    f"Benchmark stopped at the machine's boundary: {friendly}"
                )
            elif status == "stopped":
                self._set_status("Stopped after current model", "ready")
                self.current_model_var.set(
                    "Stopped cleanly — completed results were saved"
                )
                if self.last_completed_model_id:
                    completed_model = next(
                        model
                        for model in self.ladder.models
                        if model.model_id == self.last_completed_model_id
                    )
                    next_model = next(
                        (
                            model
                            for model in self.ladder.ordered_models()
                            if model.order > completed_model.order
                        ),
                        None,
                    )
                    if next_model:
                        self._set_start_model(next_model.model_id)
            else:
                self._set_status("Cancelled — partial download kept", "warning")
                self.current_model_var.set("Cancelled safely; run again to resume")
            self._append_log(f"Suite record: {event.payload.get('suite_file')}")

    def _set_tree_result(self, model_id: str, result: str, tag: str) -> None:
        values = list(self.ladder_tree.item(model_id, "values"))
        values[-1] = result
        self.ladder_tree.item(model_id, values=values, tags=(tag,))
        self.ladder_tree.see(model_id)

    def _reset_ladder_results(self) -> None:
        for model in self.ladder.ordered_models():
            values = list(self.ladder_tree.item(model.model_id, "values"))
            values[-1] = "Waiting"
            self.ladder_tree.item(model.model_id, values=values, tags=("waiting",))
        self.overall_progress["value"] = 0
        self.model_progress.stop()
        self.model_progress.configure(mode="determinate")
        self.model_progress["value"] = 0

    def _append_log(self, message: str) -> None:
        if not message:
            return
        self.log.configure(state="normal")
        self.log.insert("end", message.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_status(self, message: str, state: str) -> None:
        colors = {
            "working": (COLORS["accent_dark"], "white"),
            "success": ("#174d35", COLORS["success"]),
            "warning": ("#513b1d", COLORS["warning"]),
            "danger": ("#5b2833", COLORS["danger"]),
            "ready": (COLORS["panel_2"], COLORS["accent"]),
        }
        background, foreground = colors.get(state, (COLORS["panel_2"], COLORS["muted"]))
        self.status_var.set(message)
        self.status_label.configure(bg=background, fg=foreground)

    def _stop_after_current(self) -> None:
        if self.control:
            self.control.stop_after_current()
            self.stop_button.configure(state="disabled")
            self._set_status("Will stop after this model", "warning")
            self._append_log(
                "Stop requested. The current model will finish and save first."
            )

    def _cancel_now(self) -> None:
        if self.control:
            self.control.cancel_now()
            self.cancel_button.configure(state="disabled")
            self.stop_button.configure(state="disabled")
            self._set_status("Cancelling safely…", "warning")
            self._append_log(
                "Cancel requested. Partial downloads will be kept for resume."
            )

    def _open_results(self) -> None:
        directory = Path(self.output_dir_var.get()).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        try:
            open_path(directory)
        except OSError as exc:
            messagebox.showerror("Open results", str(exc), parent=self)

    def _latest_suite_file(self) -> Path | None:
        if self.latest_outcome:
            return self.latest_outcome.suite_file
        suites = Path(self.output_dir_var.get()).expanduser() / "suites"
        matches = sorted(
            suites.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True
        )
        return matches[0] if matches else None

    def _review_submission(self) -> None:
        suite_file = self._latest_suite_file()
        if not suite_file:
            messagebox.showinfo(
                "Nothing to submit",
                "Run at least one model first. Results stay local until then.",
                parent=self,
            )
            return
        try:
            records = suite_record_paths(suite_file)
            reviewed: list[tuple[Path, dict[str, object], list[str]]] = []
            for path in records:
                payload, warnings = validate_normalized_record(path)
                reviewed.append((path, payload, warnings))
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            messagebox.showerror("Review results", str(exc), parent=self)
            return
        if not reviewed:
            messagebox.showinfo(
                "Nothing to submit",
                "This run did not create a normalized result or failure record.",
                parent=self,
            )
            return

        dialog = tk.Toplevel(self)
        dialog.title("Privacy review and GitHub submission")
        dialog.geometry("860x650")
        dialog.minsize(720, 520)
        dialog.configure(bg=COLORS["window"])
        dialog.transient(self)
        dialog.grab_set()

        frame = ttk.Frame(dialog, style="App.TFrame", padding=18)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)
        ttk.Label(
            frame, text="Review before anything leaves this PC", style="Header.TLabel"
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            frame,
            text=(
                "Only normalized JSON is prepared. Raw logs are excluded. "
                "The app never uploads automatically."
            ),
            style="Subheader.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 12))

        warning_count = sum(len(item[2]) for item in reviewed)
        summary_color = COLORS["success"] if warning_count == 0 else COLORS["warning"]
        summary = tk.Label(
            frame,
            text=(
                f"{len(reviewed)} normalized file(s) · privacy scan found "
                f"{warning_count} warning(s)"
            ),
            bg=COLORS["panel"],
            fg=summary_color,
            padx=12,
            pady=9,
            anchor="w",
            font=("Segoe UI Semibold", 10),
        )
        summary.grid(row=2, column=0, sticky="ew")

        preview = scrolledtext.ScrolledText(
            frame,
            wrap="none",
            bg="#08101c",
            fg="#d7e1ef",
            insertbackground="white",
            relief="flat",
            font=("Cascadia Mono", 9),
        )
        preview.grid(row=3, column=0, sticky="nsew", pady=(8, 10))
        for path, payload, warnings in reviewed:
            preview.insert("end", f"===== {path.name} =====\n")
            if warnings:
                preview.insert(
                    "end", "\n".join(f"WARNING: {item}" for item in warnings) + "\n"
                )
            preview.insert("end", json.dumps(payload, indent=2) + "\n\n")
        preview.configure(state="disabled")

        attested = tk.BooleanVar(value=False)
        attestation = ttk.Checkbutton(
            frame,
            text=(
                "I reviewed these files and understand the hardware and benchmark data "
                "will be public."
            ),
            variable=attested,
            style="Dark.TCheckbutton",
        )
        attestation.grid(row=4, column=0, sticky="w", pady=(0, 10))

        buttons = ttk.Frame(frame, style="App.TFrame")
        buttons.grid(row=5, column=0, sticky="ew")
        github_button = ttk.Button(
            buttons,
            text="Open GitHub form",
            style="Primary.TButton",
            state="disabled",
        )
        github_button.pack(side="right")

        def prepare() -> None:
            if not attested.get():
                messagebox.showinfo(
                    "Privacy confirmation",
                    "Please review the files and check the confirmation box first.",
                    parent=dialog,
                )
                return
            if warning_count:
                proceed = messagebox.askyesno(
                    "Privacy warnings",
                    "The automatic scan found possible private data. Prepare the files anyway?",
                    parent=dialog,
                )
                if not proceed:
                    return
            try:
                destination = create_submission_folder(
                    [item[0] for item in reviewed],
                    Path(self.output_dir_var.get()).expanduser() / "submissions",
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                messagebox.showerror("Prepare submission", str(exc), parent=dialog)
                return
            self.latest_submission_folder = destination
            github_button.configure(state="normal")
            self._append_log(f"Prepared submission files: {destination}")
            try:
                open_path(destination)
            except OSError:
                pass
            messagebox.showinfo(
                "Files prepared",
                (
                    "The reviewed JSON files are in a clean folder. "
                    "Next, open GitHub and drag those JSON files into the form."
                ),
                parent=dialog,
            )

        def open_github() -> None:
            device = getattr(self.hardware, "device_model", "") if self.hardware else ""
            webbrowser.open(github_submission_url(str(device or "")))

        ttk.Button(
            buttons,
            text="Prepare reviewed files",
            command=prepare,
            style="Secondary.TButton",
        ).pack(side="right", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Close",
            command=dialog.destroy,
            style="Secondary.TButton",
        ).pack(side="left")
        github_button.configure(command=open_github)

    def _handle_error(self, title: str, message: str, details: str) -> None:
        self._set_status("Needs attention", "danger")
        self.current_model_var.set(message or title)
        self._append_log(details)
        if not self.closing_after_cancel:
            messagebox.showerror(title, message or "Unknown error", parent=self)

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            if not self.suite_active:
                if not messagebox.askyesno(
                    "Setup is still working",
                    (
                        "The benchmark engine is still being prepared. Close automatically "
                        "when that safe setup step finishes?"
                    ),
                    parent=self,
                ):
                    return
                self.closing_after_cancel = True
                self._set_status("Finishing setup before closing…", "warning")
                return
            if not messagebox.askyesno(
                "Cancel the active work?",
                (
                    "LLM Hardware Sift is still working. Cancel safely and close? "
                    "Partial model downloads will be kept."
                ),
                parent=self,
            ):
                return
            self.closing_after_cancel = True
            if self.control:
                self.control.cancel_now()
            self._set_status("Cancelling safely before closing…", "warning")
            return
        self.destroy()


def main() -> None:
    app = HardwareSiftApp()
    app.mainloop()


if __name__ == "__main__":
    main()
