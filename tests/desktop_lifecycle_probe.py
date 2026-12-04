"""Run the real desktop loop against a disposable profile and an offline response."""
from time import perf_counter_ns, sleep

PYTHON_ENTRY = perf_counter_ns()

import builtins
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread, enumerate as threads, main_thread


FIXTURE_MARKER = ".desktop-lifecycle-fixture"


def run(root, scenario, launched_at):
    from app.settings.paths import RuntimePaths

    paths = RuntimePaths(root, root / "config", root / "models", root / "state")
    events = {"python_entry": PYTHON_ENTRY}
    spans = {}
    children = {}
    exceptions = []
    finished = Event()
    cancelled = Event()
    process = None
    window = None
    startup_history_rows = None
    closed_at = None
    request_done = False
    heartbeat_gap = 0
    close_heartbeat_gap = 0
    close_heartbeats = 0
    last_beat = None

    def mark(name):
        events.setdefault(name, perf_counter_ns())

    def track_children():
        if process is not None:
            for child in process.children(recursive=True):
                children.setdefault(child.pid, child)

    def timed(target, name, label, after=None):
        original = getattr(target, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            start = perf_counter_ns()
            try:
                result = original(*args, **kwargs)
                if after is not None:
                    after(*args)
                return result
            except Exception as error:
                exceptions.append((label, type(error).__name__))
                raise
            finally:
                spans.setdefault(label, []).append((start, perf_counter_ns()))

        setattr(target, name, wrapped)

    def watchdog():
        while not finished.wait(0.025):
            track_children()
            if closed_at is None or perf_counter_ns() - closed_at < 3_000_000_000:
                continue
            frames = sys._current_frames()
            summary = []
            for thread in threads():
                frame = frames.get(thread.ident)
                stack = []
                while frame is not None and len(stack) < 12:
                    stack.append([frame.f_globals.get("__name__"), frame.f_code.co_name])
                    frame = frame.f_back
                summary.append({"main": thread is main_thread(), "stack": stack})
            print(json.dumps({"watchdog": summary, "owned_children": list(children)}), flush=True)
            return

    def close():
        nonlocal closed_at
        if closed_at is None:
            closed_at = perf_counter_ns()
            mark("close_requested")
            window.close()

    def scripted_response(*args, **kwargs):
        mark("provider_called")
        if scenario == "pending":
            if not cancelled.wait(5):
                raise TimeoutError("The fixture provider was not cancelled.")
            mark("provider_cancelled")
        if scenario == "failed":
            from app.inference.engine import InferenceUnavailable
            raise InferenceUnavailable("Scripted desktop probe failure")
        return "Lifecycle probe response."

    def ready(owner):
        nonlocal window, process, startup_history_rows
        import psutil
        from PySide6.QtCore import QTimer
        from PySide6.QtTest import QTest

        qt = owner.application
        window = owner.window
        mark("window_shown")
        startup_history_rows = window.history_sidebar.list.count()
        process = psutil.Process()
        track_children()

        def beat():
            nonlocal last_beat, heartbeat_gap, close_heartbeat_gap, close_heartbeats
            now = perf_counter_ns()
            if last_beat is not None:
                base = events.get("ui_responsive")
                if base is None:
                    heartbeat_gap = max(heartbeat_gap, now - last_beat)
                elif closed_at is not None:
                    close_heartbeats += 1
                    close_heartbeat_gap = max(close_heartbeat_gap, now - max(closed_at, last_beat))
            last_beat = now

        heartbeat = QTimer(window, interval=10)
        heartbeat.timeout.connect(beat)
        beat()
        heartbeat.start()

        def check_request():
            nonlocal request_done
            if window.thread is not None:
                QTimer.singleShot(10, check_request)
                return
            request_done = any(message.get("content") == "Lifecycle probe response."
                               for message in window.service.store.messages())
            mark("request_settled")
            close()

        def interact():
            mark("ui_responsive")
            if scenario == "settings":
                window.settings_button.click()
                mark("settings_opened")
            if scenario == "slow_close":
                close_session = window.service.store.close_session

                def slow_save():
                    sleep(.6)  # Model a busy disk without changing the transaction.
                    close_session()

                window.service.store.close_session = slow_save
            if scenario in {"chat", "failed", "pending"}:
                submit()
            else:
                close()

        def submit():
            assert window.input.isEnabled()
            QTest.keyClicks(window.input, "Hello")
            assert window.input.toPlainText() == "Hello"
            mark("composer_input")
            # Replace only the external response, with no credentials or HTTP.
            window._ensure_cloud_ready = lambda: True
            window.inference.respond = scripted_response
            if scenario == "pending":
                window.inference.cancel_current_request = cancelled.set
            assert window.submit()
            QTimer.singleShot(0, wait_for_pending if scenario == "pending" else check_request)

        def wait_for_pending():
            if scenario == "pending" and "provider_called" in events:
                close()
            else:
                QTimer.singleShot(10, wait_for_pending)

        def after_loading():
            QTimer.singleShot(0, interact)

        owner.probe_after_loading = after_loading

    original_import = builtins.__import__
    hooked = set()
    owner = None

    def import_module(name, globals=None, locals=None, fromlist=(), level=0):
        nonlocal owner
        if level or name not in watched or name in hooked:
            return original_import(name, globals, locals, fromlist, level)
        hooked.add(name)
        start = perf_counter_ns()
        imported = original_import(name, globals, locals, fromlist, level)
        spans["import_" + watched[name]] = [(start, perf_counter_ns())]
        module = sys.modules[name]
        if name in {"app.settings.agent", "app.settings.cloud", "app.settings.model", "app.startup"}:
            module.PATHS = paths
        if name == "app.settings.agent":
            timed(module, "load_agent_feature_config", "agent_config")
        elif name == "PySide6.QtWidgets":
            timed(module.QApplication, "__init__", "qt_application")
        elif name == "app.ui.profile_loading":
            timed(module.ProfileLoadingCover, "present", "cover_present", lambda cover: (
                children.setdefault(cover.process.pid, __import__("psutil").Process(cover.process.pid))
                if cover.process is not None else None))
            timed(module.ProfileLoadingCover, "dismiss", "cover_dismiss")
            dismiss = module.ProfileLoadingCover.dismiss

            def dismiss_then_interact(cover, reveal=None):
                dismiss(cover, reveal=reveal)
                if owner is not None and reveal is window:
                    owner.probe_after_loading()

            module.ProfileLoadingCover.dismiss = dismiss_then_interact
        elif name == "app.ui.profile_application":
            timed(module.MainWindow, "__init__", "window_construct")
            timed(module.MainWindow, "prepare_conversation_history", "history_prepare")
            timed(module.MainWindow, "closeEvent", "close_event")
            timed(module.ProfileApplication, "shutdown", "owner_shutdown")
            timed(module.ProfileManager, "unlock", "profile_unlock")
            timed(module.ProfileManager, "lock", "profile_lock")

            class ObservedOwner(module.ProfileApplication):
                def start(self):
                    nonlocal owner
                    owner = self
                    super().start()
                    ready(self)

            module.ProfileApplication = ObservedOwner
        elif name == "app.startup":
            for function in ("load_cloud_config", "load_model_config", "detect_nvidia_memory_mib",
                             "build_agent_runtime", "build_application"):
                timed(module, function, function)
            timed(module.LocalModelCatalog, "__init__", "model_catalog")
            timed(module.ConversationStore, "__init__", "store_open")
            timed(module.ConversationStore, "close_session", "store_close")
            timed(module.ConversationService, "shutdown", "service_shutdown")
            timed(module.HybridInferenceEngine, "close", "inference_close")
            timed(module.BaselineRecorder, "__call__", "baseline_snapshot")
        elif name == "app.vault.logging":
            timed(module, "configure_profile_logging", "profile_logging")
        return imported

    watched = {
        "PySide6.QtWidgets": "qt", "app.settings.agent": "agent_config", "app.settings.cloud": "cloud_config",
        "app.settings.model": "model_config", "app.ui.profile_loading": "cover",
        "app.ui.profile_application": "profile_owner", "app.startup": "backend",
        "app.vault.logging": "profile_logging",
    }
    builtins.__import__ = import_module
    original_excepthook = sys.excepthook

    def unhandled(error_type, error, traceback):
        exceptions.append(("unhandled", error_type.__name__))
        if owner is not None:
            owner.application.exit(2)

    sys.excepthook = unhandled
    started = Thread(target=watchdog, name="probe-watchdog")
    started.start()
    try:
        mark("entry_import_begin")
        import app.main as entry
        mark("entry_import_end")
        entry.PATHS = paths
        sys.argv = [sys.argv[0]]
        result = entry.main()
        mark("entry_return")
    finally:
        builtins.__import__ = original_import
        sys.excepthook = original_excepthook
        finished.set()
        started.join()
    track_children()
    def live_children():
        for pid, child in children.items():
            if child.is_running():
                try:
                    yield [pid, child.name()]
                except psutil.NoSuchProcess:
                    continue

    import psutil
    print(json.dumps({
        "scenario": scenario, "exit": result, "request_succeeded": request_done,
        "events_ms": {name: round((stamp - launched_at) / 1e6, 2) for name, stamp in events.items()},
        "spans_ms": {name: [[round((start - launched_at) / 1e6, 2), round((end - start) / 1e6, 2)]
                            for start, end in values] for name, values in spans.items()},
        "startup_timer_gap_ms": round(heartbeat_gap / 1e6, 2),
        "shutdown_timer_gap_ms": round(close_heartbeat_gap / 1e6, 2),
        "shutdown_heartbeats": close_heartbeats,
        "owned_children": list(children),
        "live_children": list(live_children()),
        "startup_history_rows": startup_history_rows,
        "remaining_python_workers": [thread.name.split("-", 2)[0] for thread in threads()
                                     if thread is not main_thread() and not thread.name.startswith("Dummy-")],
        "exceptions": exceptions,
    }), flush=True)
    return result


def matrix(output, revision, scenarios):
    """Launch cases serially with committed settings and separate private storage."""
    output.mkdir()
    environment = {key: value for key, value in os.environ.items()
                   if not key.upper().startswith(("ORSI_", "OPENAI_", "DEEPSEEK_", "QT_"))}
    if os.name == "nt":
        environment["QT_QPA_PLATFORM"] = "windows"
    configs = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision, "config"],
                                      text=True).splitlines()
    script = str(Path(__file__).resolve())

    def prepare(root, profile):
        (root / "config").mkdir(parents=True)
        (root / FIXTURE_MARKER).touch(exist_ok=False)
        for config in configs:
            destination = root / config
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(subprocess.check_output(["git", "show", f"{revision}:{config}"]))
        if profile:
            subprocess.run([sys.executable, script, str(root), "prepare", "0"], check=True, env=environment)

    active = output / "active-profile"
    prepare(active, True)
    for index, scenario in enumerate(scenarios):
        root = active
        if scenario == "fresh":
            root = output / f"fresh-{index}"
            prepare(root, False)
        path = output / f"{index:02d}-{scenario}.jsonl"
        with path.open("x", encoding="utf-8") as log:
            start = perf_counter_ns()
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            process = subprocess.Popen([sys.executable, script, str(root), scenario, str(start)],
                                       stdout=log, env=environment, creationflags=flags)
            result = process.wait(timeout=45)
        print(index, scenario, result, flush=True)
        if result:
            raise SystemExit(result)
        report = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        if (report["exceptions"] or report["remaining_python_workers"]
                or any(name.lower() != "conhost.exe" for _, name in report["live_children"])
                or scenario == "chat" and not report["request_succeeded"]
                or scenario == "history" and not report["startup_history_rows"]
                or scenario == "pending" and "provider_cancelled" not in report["events_ms"]):
            raise SystemExit(f"Unexpected lifecycle outcome in {path.name}.")


if __name__ == "__main__":
    path, command, *options = sys.argv[1:]
    root = Path(path).resolve()
    state = Path(__file__).resolve().parents[1] / "state"
    if not root.is_relative_to(state) or root == state:
        raise SystemExit("Use a new disposable directory under the repository's state directory.")
    if command == "matrix":
        revision, *scenarios = options
        matrix(root, revision, scenarios or ["fresh", "chat", "history", "settings", "chat", "failed",
                                            "idle", "pending", "slow_close"])
    elif not (root / FIXTURE_MARKER).is_file():
        raise SystemExit("The probe can run only in a disposable fixture created by its matrix.")
    elif command == "prepare":
        from app.vault.profiles import ProfileManager
        manager = ProfileManager(root)
        manager.create(root / "profiles/probe", mode="portable", encrypted=False)
        manager.lock()
    else:
        raise SystemExit(run(root, command, int(options[0])))
