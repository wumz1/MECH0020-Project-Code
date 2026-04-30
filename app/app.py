"""
Tkinter user interface for the real-time synthetic ball tracking application.
"""

from __future__ import annotations

import copy
import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import engine


class AdvancedSettingsDialog(tk.Toplevel):
    """JSON editor for advanced app presets.

    The main controls expose the common settings; this dialog exposes the full
    nested settings dictionary so reproducible test presets can be loaded,
    edited, saved, and reused without changing the app code.
    """

    def __init__(self, app: "RealtimeSpinApp"):
        super().__init__(app)
        self.app = app
        self.title("Advanced Settings")
        self.geometry("900x720")
        self.minsize(760, 560)
        self.transient(app)

        top = ttk.Frame(self)
        top.pack(fill=tk.X, padx=10, pady=10)
        ttk.Label(top, text="Preset").pack(side=tk.LEFT)
        self.preset_var = tk.StringVar(value=app.preset_var.get())
        self.preset_combo = ttk.Combobox(top, textvariable=self.preset_var, values=sorted(app.presets.keys()), state="readonly", width=32)
        self.preset_combo.pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="Load", command=self.load_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Apply To App", command=self.apply_to_app).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save Preset", command=self.save_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Save As New", command=self.save_as_new).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Delete Preset", command=self.delete_selected).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Reset Built-Ins", command=self.reset_builtins).pack(side=tk.LEFT, padx=4)

        self.text = scrolledtext.ScrolledText(self, wrap=tk.NONE, font=("Consolas", 10))
        self.text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self._set_text(app.advanced_settings)

        bottom = ttk.Frame(self)
        bottom.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Button(bottom, text="Close", command=self.destroy).pack(side=tk.RIGHT)

    def _set_text(self, payload: dict) -> None:
        """Replace the editor contents with formatted JSON."""
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", json.dumps(payload, indent=2))

    def _get_text_json(self) -> dict:
        """Parse and validate the editor contents as a JSON object."""
        raw = self.text.get("1.0", tk.END).strip()
        if not raw:
            raise ValueError("Advanced settings JSON is empty.")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("Advanced settings must be a JSON object.")
        return obj

    def _refresh_presets(self) -> None:
        """Synchronise preset drop-downs after a save, delete, or reset."""
        self.preset_combo["values"] = sorted(self.app.presets.keys())
        self.app.refresh_preset_list()

    def load_selected(self) -> None:
        """Load the selected preset into the JSON editor only."""
        name = self.preset_var.get().strip()
        if not name:
            return
        self._set_text(engine.get_preset(name, self.app.presets))

    def apply_to_app(self) -> None:
        """Validate the edited JSON and copy it into the visible app controls."""
        try:
            payload = engine.normalize_settings(self._get_text_json())
        except Exception as exc:
            messagebox.showerror("Advanced Settings", str(exc), parent=self)
            return
        self.app.apply_advanced_settings(payload)
        self.app.preset_var.set(str(payload.get("preset_name", self.app.preset_var.get())))
        messagebox.showinfo("Advanced Settings", "Applied to app controls.", parent=self)

    def save_selected(self) -> None:
        """Overwrite the currently selected preset on disk."""
        name = self.preset_var.get().strip()
        if not name:
            messagebox.showerror("Advanced Settings", "Select a preset name first.", parent=self)
            return
        try:
            payload = engine.normalize_settings(self._get_text_json())
        except Exception as exc:
            messagebox.showerror("Advanced Settings", str(exc), parent=self)
            return
        payload["preset_name"] = name
        self.app.presets[name] = payload
        engine.save_presets(self.app.presets)
        self._refresh_presets()
        self.app.preset_var.set(name)
        messagebox.showinfo("Advanced Settings", f"Saved preset '{name}'.", parent=self)

    def save_as_new(self) -> None:
        """Save the edited JSON as a new named preset."""
        name = simpledialog.askstring("Save Preset", "Preset name:", parent=self)
        if not name:
            return
        name = name.strip()
        try:
            payload = engine.normalize_settings(self._get_text_json())
        except Exception as exc:
            messagebox.showerror("Advanced Settings", str(exc), parent=self)
            return
        payload["preset_name"] = name
        payload["session_name"] = f"{name}_live"
        self.app.presets[name] = payload
        engine.save_presets(self.app.presets)
        self.preset_var.set(name)
        self._refresh_presets()
        messagebox.showinfo("Advanced Settings", f"Saved new preset '{name}'.", parent=self)

    def delete_selected(self) -> None:
        """Delete a user preset while protecting the default preset."""
        name = self.preset_var.get().strip()
        if not name:
            return
        if name == engine.DEFAULT_PRESET_NAME:
            messagebox.showerror("Advanced Settings", "Cannot delete the default preset.", parent=self)
            return
        if not messagebox.askyesno("Delete Preset", f"Delete preset '{name}'?", parent=self):
            return
        self.app.presets.pop(name, None)
        engine.save_presets(self.app.presets)
        self.preset_var.set(engine.DEFAULT_PRESET_NAME)
        self._refresh_presets()
        self._set_text(engine.get_preset(engine.DEFAULT_PRESET_NAME, self.app.presets))

    def reset_builtins(self) -> None:
        """Restore built-in presets and discard user edits to those presets."""
        if not messagebox.askyesno("Reset Built-Ins", "Reset presets back to built-in defaults?", parent=self):
            return
        self.app.presets = engine.reset_builtin_presets()
        self._refresh_presets()
        self.preset_var.set(engine.DEFAULT_PRESET_NAME)
        self._set_text(engine.get_preset(engine.DEFAULT_PRESET_NAME, self.app.presets))


class RealtimeSpinApp(tk.Tk):
    """Interactive desktop front-end for the synthetic real-time tracker.

    The GUI owns only presentation state. Rendering, tracking, filtering, and
    file export are delegated to ``engine.SessionRunner`` on a background
    thread so that the Tk event loop remains responsive during live playback.
    """

    def __init__(self):
        super().__init__()
        self.title("Spin Tracking Realtime App")
        self.geometry("1640x960")
        self.minsize(1280, 820)

        self.presets = engine.load_presets()
        self.advanced_settings = engine.get_preset(engine.DEFAULT_PRESET_NAME, self.presets)
        self.worker_thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.msg_queue: queue.Queue = queue.Queue()
        self.last_session_dir = ""
        self.image_ref = None

        self._build_vars()
        self._build_ui()
        self.apply_advanced_settings(self.advanced_settings)
        self.after(40, self._poll_queue)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_vars(self) -> None:
        """Create Tk variables that mirror the currently active settings."""
        self.preset_var = tk.StringVar(value=engine.DEFAULT_PRESET_NAME)
        self.fps_var = tk.StringVar(value="60")
        self.duration_var = tk.StringVar(value="3.0")
        self.continuous_var = tk.BooleanVar(value=False)
        self.rpm_var = tk.StringVar(value="35")
        self.axis_var = tk.StringVar(value="1,0,0")
        self.velocity_var = tk.StringVar(value="0,0,0")
        self.num_dots_var = tk.StringVar(value="42")
        self.ball_radius_px_var = tk.StringVar(value="420")
        self.dot_radius_cm_var = tk.StringVar(value="0.12")
        self.ball_radius_cm_var = tk.StringVar(value="2.625")
        self.record_var = tk.BooleanVar(value=False)
        self.output_root_var = tk.StringVar(value=str(engine.DEFAULT_OUTPUT_ROOT))
        self.session_name_var = tk.StringVar(value="current_defaults_live")
        self.status_var = tk.StringVar(value="Idle.")

    def refresh_preset_list(self) -> None:
        """Refresh the visible preset list after disk-backed preset changes."""
        self.preset_combo["values"] = sorted(self.presets.keys())

    def _build_ui(self) -> None:
        """Build the control panel, live frame view, and diagnostic plots."""
        root = ttk.Frame(self)
        root.pack(fill=tk.BOTH, expand=True)

        controls = ttk.Frame(root, padding=10)
        controls.pack(side=tk.LEFT, fill=tk.Y)
        content = ttk.Frame(root, padding=(0, 10, 10, 10))
        content.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(controls, text="Preset").grid(row=row, column=0, sticky="w")
        self.preset_combo = ttk.Combobox(controls, textvariable=self.preset_var, values=sorted(self.presets.keys()), state="readonly", width=28)
        self.preset_combo.grid(row=row, column=1, sticky="ew", pady=2)
        ttk.Button(controls, text="Load", command=self._load_selected_preset).grid(row=row, column=2, padx=4)
        row += 1

        for label, var in [
            ("FPS", self.fps_var),
            ("Duration (s)", self.duration_var),
            ("RPM", self.rpm_var),
            ("Axis x,y,z", self.axis_var),
            ("Velocity m/s x,y,z", self.velocity_var),
            ("Dot count", self.num_dots_var),
            ("Ball radius px", self.ball_radius_px_var),
            ("Ball radius cm", self.ball_radius_cm_var),
            ("Dot radius cm", self.dot_radius_cm_var),
        ]:
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky="w")
            entry = ttk.Entry(controls, textvariable=var, width=30)
            entry.grid(row=row, column=1, columnspan=2, sticky="ew", pady=2)
            if label == "Duration (s)":
                self.duration_entry = entry
            row += 1

        ttk.Checkbutton(controls, text="Continuous", variable=self.continuous_var, command=self._sync_control_states).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Checkbutton(controls, text="Record Mode", variable=self.record_var, command=self._sync_control_states).grid(row=row, column=1, sticky="w", pady=4)
        row += 1
        ttk.Label(controls, text="Spin estimator").grid(row=row, column=0, sticky="w")
        ttk.Label(controls, text="Causal vector Kalman", foreground="#245a24").grid(row=row, column=1, columnspan=2, sticky="w", pady=2)
        row += 1

        ttk.Label(controls, text="Session name").grid(row=row, column=0, sticky="w")
        ttk.Entry(controls, textvariable=self.session_name_var, width=30).grid(row=row, column=1, columnspan=2, sticky="ew", pady=2)
        row += 1
        ttk.Label(controls, text="Output folder").grid(row=row, column=0, sticky="w")
        self.output_entry = ttk.Entry(controls, textvariable=self.output_root_var, width=30)
        self.output_entry.grid(row=row, column=1, sticky="ew", pady=2)
        self.output_btn = ttk.Button(controls, text="Browse", command=self._browse_output_root)
        self.output_btn.grid(row=row, column=2, padx=4)
        row += 1

        buttons = ttk.Frame(controls)
        buttons.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(10, 6))
        self.start_btn = ttk.Button(buttons, text="Start", command=self._start_session)
        self.start_btn.pack(side=tk.LEFT, padx=2)
        self.pause_btn = ttk.Button(buttons, text="Pause", command=self._pause_session, state=tk.DISABLED)
        self.pause_btn.pack(side=tk.LEFT, padx=2)
        self.resume_btn = ttk.Button(buttons, text="Resume", command=self._resume_session, state=tk.DISABLED)
        self.resume_btn.pack(side=tk.LEFT, padx=2)
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self._stop_session, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=2)
        row += 1

        ttk.Button(controls, text="Restore Defaults", command=self._restore_defaults).grid(row=row, column=0, columnspan=3, sticky="ew", pady=2)
        row += 1
        ttk.Button(controls, text="Advanced Settings...", command=self._open_advanced).grid(row=row, column=0, columnspan=3, sticky="ew", pady=2)
        row += 1
        ttk.Label(controls, textvariable=self.status_var, wraplength=300, justify=tk.LEFT).grid(row=row, column=0, columnspan=3, sticky="ew", pady=(10, 0))

        notebook = ttk.Notebook(content)
        notebook.pack(fill=tk.BOTH, expand=True)
        live_tab = ttk.Frame(notebook)
        plots_tab = ttk.Frame(notebook)
        notebook.add(live_tab, text="Live View")
        notebook.add(plots_tab, text="Plots")

        self.video_label = ttk.Label(live_tab)
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        fig = Figure(figsize=(9, 7), dpi=100)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.94, wspace=0.24, hspace=0.30)
        self.ax_rpm = fig.add_subplot(221)
        self.ax_traj2d = fig.add_subplot(222)
        self.ax_speed = fig.add_subplot(223)
        self.ax_traj3d = fig.add_subplot(224, projection="3d")
        self.plot_canvas = FigureCanvasTkAgg(fig, master=plots_tab)
        self.plot_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.plot_figure = fig

        for col in range(3):
            controls.columnconfigure(col, weight=1)
        self._sync_control_states()

    def _sync_control_states(self) -> None:
        """Enable or disable controls whose availability depends on checkboxes."""
        duration_state = tk.DISABLED if self.continuous_var.get() else tk.NORMAL
        record_state = tk.NORMAL if self.record_var.get() else tk.DISABLED
        self.duration_entry.configure(state=duration_state)
        self.output_entry.configure(state=record_state)
        self.output_btn.configure(state=record_state)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _browse_output_root(self) -> None:
        """Open a folder chooser for recorded-session output."""
        path = filedialog.askdirectory(initialdir=self.output_root_var.get() or str(Path.cwd()))
        if path:
            self.output_root_var.set(path)

    def _load_selected_preset(self) -> None:
        """Load a named preset and push its values into the GUI controls."""
        name = self.preset_var.get().strip()
        if not name:
            return
        self.apply_advanced_settings(engine.get_preset(name, self.presets))

    def _restore_defaults(self) -> None:
        self.preset_var.set(engine.DEFAULT_PRESET_NAME)
        self.apply_advanced_settings(engine.get_preset(engine.DEFAULT_PRESET_NAME, self.presets))

    def _open_advanced(self) -> None:
        AdvancedSettingsDialog(self)

    def apply_advanced_settings(self, settings: dict) -> None:
        """Copy a normalised settings dictionary into user-editable controls."""
        self.advanced_settings = copy.deepcopy(settings)
        self.preset_var.set(str(settings.get("preset_name", engine.DEFAULT_PRESET_NAME)))
        self.fps_var.set(str(settings["fps"]))
        self.duration_var.set(str(settings["duration_s"]))
        self.continuous_var.set(bool(settings["continuous"]))
        self.rpm_var.set(str(settings["spin"]["rpm"]))
        self.axis_var.set(",".join(str(v) for v in settings["spin"]["axis_cam"]))
        self.velocity_var.set(",".join(str(v) for v in settings["motion"]["velocity_m_s"]))
        self.num_dots_var.set(str(settings["ball"]["num_dots"]))
        self.ball_radius_px_var.set(str(settings["ball"]["radius_px"]))
        self.ball_radius_cm_var.set(str(settings["ball"]["radius_cm"]))
        self.dot_radius_cm_var.set(str(settings["ball"]["dot_radius_cm"]))
        self.record_var.set(bool(settings["record"]["enabled"]))
        self.output_root_var.set(str(settings["record"]["output_root"]))
        self.session_name_var.set(str(settings["session_name"]))
        self._sync_control_states()

    def _collect_settings(self) -> dict:
        """Read GUI values, merge them with advanced settings, and validate them."""
        settings = copy.deepcopy(self.advanced_settings)
        settings["preset_name"] = self.preset_var.get().strip() or engine.DEFAULT_PRESET_NAME
        settings["mode"] = "constant"
        settings["fps"] = float(self.fps_var.get())
        settings["duration_s"] = float(self.duration_var.get())
        settings["continuous"] = bool(self.continuous_var.get())
        settings["spin"]["rpm"] = float(self.rpm_var.get())
        settings["spin"]["axis_cam"] = [float(v) for v in self.axis_var.get().replace(";", ",").split(",")]
        settings["motion"]["velocity_m_s"] = [float(v) for v in self.velocity_var.get().replace(";", ",").split(",")]
        settings["ball"]["num_dots"] = int(float(self.num_dots_var.get()))
        settings["ball"]["radius_px"] = int(float(self.ball_radius_px_var.get()))
        settings["ball"]["radius_cm"] = float(self.ball_radius_cm_var.get())
        settings["ball"]["dot_radius_cm"] = float(self.dot_radius_cm_var.get())
        settings["record"]["enabled"] = bool(self.record_var.get())
        settings["record"]["output_root"] = self.output_root_var.get().strip() or str(engine.DEFAULT_OUTPUT_ROOT)
        settings["session_name"] = self.session_name_var.get().strip() or "live_session"
        return engine.normalize_settings(settings)

    def _set_running_state(self, running: bool) -> None:
        """Update start/pause/resume/stop buttons for the current run state."""
        self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.pause_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.resume_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL if running else tk.DISABLED)

    def _start_session(self) -> None:
        """Start a simulation/tracking run in a worker thread."""
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        try:
            settings = self._collect_settings()
        except Exception as exc:
            messagebox.showerror("Invalid Settings", str(exc), parent=self)
            return
        self.advanced_settings = copy.deepcopy(settings)
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.msg_queue = queue.Queue()
        self.last_session_dir = ""
        self._set_running_state(True)
        self._set_status("Running...")

        def worker() -> None:
            runner = engine.SessionRunner(
                settings=settings,
                callback=lambda payload: self.msg_queue.put(payload),
                stop_event=self.stop_event,
                pause_event=self.pause_event,
                realtime=True,
            )
            try:
                runner.run()
            except Exception:
                pass

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _pause_session(self) -> None:
        self.pause_event.set()
        self._set_status("Paused.")

    def _resume_session(self) -> None:
        self.pause_event.clear()
        self._set_status("Running...")

    def _stop_session(self) -> None:
        self.stop_event.set()
        self._set_status("Stopping...")

    def _display_frame(self, frame_bgr) -> None:
        """Convert a BGR OpenCV frame into a Tk image and display it."""
        rgb = frame_bgr[:, :, ::-1]
        img = Image.fromarray(rgb)
        max_w = int(self.advanced_settings["display"]["max_width_px"])
        max_h = int(self.advanced_settings["display"]["max_height_px"])
        img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        self.image_ref = ImageTk.PhotoImage(img)
        self.video_label.configure(image=self.image_ref)

    def _update_plots(self, snapshot: dict) -> None:
        """Refresh live RPM, 2D trajectory, speed, and 3D trajectory plots."""
        self.ax_rpm.clear()
        self.ax_traj2d.clear()
        self.ax_speed.clear()
        self.ax_traj3d.clear()

        spin = snapshot["spin_series"]
        if len(snapshot["time_truth"]):
            self.ax_rpm.plot(snapshot["time_truth"], snapshot["rpm_true"], "k--", linewidth=2.0, label="true")
        if len(spin["rpm_est"]):
            label = str(spin.get("meta", {}).get("filter_kind", "causal_vec_kalman"))
            self.ax_rpm.plot(spin["t_est"], spin["rpm_est"], color="tab:cyan", linewidth=2.2, label=label, zorder=4)
        self.ax_rpm.set_title("Spin Rate")
        self.ax_rpm.set_xlabel("Time (s)")
        self.ax_rpm.set_ylabel("RPM")
        self.ax_rpm.grid(True, alpha=0.3)
        xmax_candidates = []
        for key in ["time_truth"]:
            if len(snapshot[key]):
                xmax_candidates.append(float(snapshot[key][-1]))
        for key in ["t_est"]:
            if len(spin.get(key, [])):
                xmax_candidates.append(float(spin[key][-1]))
        if xmax_candidates:
            self.ax_rpm.set_xlim(0.0, max(xmax_candidates))
        if self.ax_rpm.has_data():
            self.ax_rpm.legend(loc="upper right", fontsize=8, framealpha=0.95)

        traj2d_true = snapshot["traj2d_true"]
        traj2d_est = snapshot["traj2d_est"]
        if len(traj2d_true):
            self.ax_traj2d.plot(traj2d_true[:, 0], traj2d_true[:, 1], "k--", linewidth=2.0, label="true")
            self.ax_traj2d.scatter(traj2d_true[0, 0], traj2d_true[0, 1], c="k", s=24, marker="o")
            self.ax_traj2d.scatter(traj2d_true[-1, 0], traj2d_true[-1, 1], c="k", s=36, marker="x")
        if len(traj2d_est):
            self.ax_traj2d.plot(traj2d_est[:, 0], traj2d_est[:, 1], color="tab:cyan", linewidth=2.2, label="estimated")
            self.ax_traj2d.scatter(traj2d_est[0, 0], traj2d_est[0, 1], c="tab:cyan", s=22, marker="o")
            self.ax_traj2d.scatter(traj2d_est[-1, 0], traj2d_est[-1, 1], c="tab:cyan", s=34, marker="x")
        self.ax_traj2d.invert_yaxis()
        self.ax_traj2d.set_aspect("equal", adjustable="box")
        self.ax_traj2d.set_title("2D Trajectory")
        self.ax_traj2d.set_xlabel("u (px)")
        self.ax_traj2d.set_ylabel("v (px)")
        self.ax_traj2d.grid(True, alpha=0.3)
        if len(traj2d_true) or len(traj2d_est):
            all_u = []
            all_v = []
            if len(traj2d_true):
                all_u.append(traj2d_true[:, 0])
                all_v.append(traj2d_true[:, 1])
            if len(traj2d_est):
                all_u.append(traj2d_est[:, 0])
                all_v.append(traj2d_est[:, 1])
            u = engine._limits_with_pad(np.concatenate(all_u), frac=0.04, min_pad=6.0)
            v = engine._limits_with_pad(np.concatenate(all_v), frac=0.04, min_pad=6.0)
            self.ax_traj2d.set_xlim(*u)
            self.ax_traj2d.set_ylim(v[1], v[0])
            self.ax_traj2d.legend(loc="best", fontsize=8, framealpha=0.95)

        if len(snapshot["t_speed_true"]):
            self.ax_speed.plot(snapshot["t_speed_true"], snapshot["speed_true"], "k--", linewidth=2.0, label="true")
        if len(snapshot["t_speed_est"]):
            self.ax_speed.plot(snapshot["t_speed_est"], snapshot["speed_est"], color="tab:cyan", linewidth=2.2, label="estimated")
        self.ax_speed.set_title("3D Speed")
        self.ax_speed.set_xlabel("Time (s)")
        self.ax_speed.set_ylabel("m/s")
        self.ax_speed.grid(True, alpha=0.3)
        if len(snapshot["speed_true"]) or len(snapshot["speed_est"]):
            ymax = 0.0
            if len(snapshot["speed_true"]):
                ymax = max(ymax, float(np.nanmax(snapshot["speed_true"])))
            if len(snapshot["speed_est"]):
                ymax = max(ymax, float(np.nanmax(snapshot["speed_est"])))
            self.ax_speed.set_ylim(max(0.0, -0.05 * ymax), ymax * 1.08 + 1e-6)
            self.ax_speed.legend(loc="upper right", fontsize=8, framealpha=0.95)

        traj3d_true = snapshot["traj3d_true"]
        traj3d_est = snapshot["traj3d_est"]
        if len(traj3d_true):
            self.ax_traj3d.plot(traj3d_true[:, 0], traj3d_true[:, 1], traj3d_true[:, 2], "k--", linewidth=2.0, label="true")
            self.ax_traj3d.scatter(traj3d_true[0, 0], traj3d_true[0, 1], traj3d_true[0, 2], c="k", s=20, marker="o")
            self.ax_traj3d.scatter(traj3d_true[-1, 0], traj3d_true[-1, 1], traj3d_true[-1, 2], c="k", s=32, marker="x")
        if len(traj3d_est):
            self.ax_traj3d.plot(traj3d_est[:, 0], traj3d_est[:, 1], traj3d_est[:, 2], color="tab:cyan", linewidth=2.2, label="estimated")
            self.ax_traj3d.scatter(traj3d_est[0, 0], traj3d_est[0, 1], traj3d_est[0, 2], c="tab:cyan", s=20, marker="o")
            self.ax_traj3d.scatter(traj3d_est[-1, 0], traj3d_est[-1, 1], traj3d_est[-1, 2], c="tab:cyan", s=32, marker="x")
        self.ax_traj3d.set_title("3D Trajectory")
        self.ax_traj3d.set_xlabel("X (m)")
        self.ax_traj3d.set_ylabel("Y (m)")
        self.ax_traj3d.set_zlabel("Z (m)")
        if len(traj3d_true) or len(traj3d_est):
            pts = []
            if len(traj3d_true):
                pts.append(traj3d_true)
            if len(traj3d_est):
                pts.append(traj3d_est)
            engine._set_equal_3d_axes(self.ax_traj3d, np.concatenate(pts, axis=0))
            self.ax_traj3d.view_init(elev=24, azim=-58)
            self.ax_traj3d.legend(loc="best", fontsize=8, framealpha=0.95)

        self.plot_canvas.draw_idle()

    def _poll_queue(self) -> None:
        """Receive worker-thread messages and update the GUI safely on the Tk thread."""
        try:
            while True:
                payload = self.msg_queue.get_nowait()
                kind = payload.get("kind")
                if kind == "frame":
                    self._display_frame(payload["frame_bgr"])
                    metrics = payload["metrics"]
                    est_text = f"{metrics['rpm_estimate']:.2f}" if metrics["rpm_estimate"] == metrics["rpm_estimate"] else "waiting"
                    self._set_status(
                        f"Frame {metrics['frame_index']}  t={metrics['time_s']:.2f}s  "
                        f"RPM true={metrics['truth_rpm']:.2f}  est({metrics['estimator_name']})={est_text}\n"
                        f"dots={metrics['dot_count']}  circle={int(metrics['circle_success'])}  pose={int(metrics['pose_success'])}  "
                        f"proc_fps={metrics['proc_fps']:.1f}\n"
                        f"output={self.last_session_dir or 'not recording'}"
                    )
                    if "plots" in payload:
                        self._update_plots(payload["plots"])
                elif kind == "done":
                    self.last_session_dir = payload.get("session_dir", "")
                    self._set_running_state(False)
                    self._set_status(f"Done. Output: {self.last_session_dir or 'not recorded'}")
                    if payload.get("plots") is not None:
                        self._update_plots(payload["plots"])
                elif kind == "error":
                    self._set_running_state(False)
                    messagebox.showerror("Run Failed", payload.get("traceback", payload.get("message", "Unknown error")), parent=self)
        except queue.Empty:
            pass
        self.after(40, self._poll_queue)

    def _on_close(self) -> None:
        """Request worker shutdown before closing the Tk window."""
        self.stop_event.set()
        self.destroy()


def main() -> int:
    app = RealtimeSpinApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
