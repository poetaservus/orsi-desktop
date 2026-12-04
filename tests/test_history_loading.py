"""History reads scale with changed archives and IO cannot stall the Qt loop."""
from threading import Event, Timer

import pytest
from PySide6.QtCore import QThread, QTimer, Qt

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore, TurnHistoryError
from app.ui.main_window import MainWindow
from tests.test_conversation import RecordingInference
from tests.test_progress_narrative import app
from tests.test_attachment_composer import wait_for


@pytest.mark.parametrize("protected", [False, True])
def test_warm_listing_reads_no_bodies_and_restore_reads_only_the_chosen_archive(tmp_path, monkeypatch, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-cache-password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    store = ConversationStore(path)
    identities = []
    for index in range(12):
        identities.append(store.session_id)
        store.append("user", f"Topic {index}")
        store.append("assistant", "Private body omitted from catalog. " * 6000)
        store.new_session(preserve_history=True)
    store._archive_cache.clear()  # Simulate a cold catalog after a process restart.
    reads = []
    metadata_reads = []
    actual = store._read_archive
    metadata = store._read_archive_summary
    def read(path):
        reads.append(store._archive_key(path))
        return actual(path)
    monkeypatch.setattr(store, "_read_archive", read)
    def read_metadata(path):
        metadata_reads.append(store._archive_key(path))
        return metadata(path)
    monkeypatch.setattr(store, "_read_archive_summary", read_metadata)
    assert len(store.list_sessions()) == 13 and len(metadata_reads) == 12 and not reads
    metadata_reads.clear()
    reads.clear()
    assert len(store.list_sessions()) == 13 and not reads and not metadata_reads
    assert "Private body" not in repr(store._archive_cache)
    store.restore_session(identities[0])
    assert len(reads) == 1 and store.session_id == identities[0]
    reads.clear()
    store.append("assistant", "Additional result")
    store.new_session(preserve_history=True)
    assert len(store.list_sessions()) == 13 and not reads and not metadata_reads
    if session is not None:
        session.lock()
        assert not store._archive_cache


def test_warm_cache_does_not_authorize_an_archive_changed_to_another_identity(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    old = store.session_id
    store.append("user", "Old topic")
    store.new_session(preserve_history=True)
    current = store.session_id
    store.list_sessions()
    path = store._archive_path(old)
    document = store._read_archive(path)
    document.conversation_id = "different-identity"
    path.write_text(document.model_dump_json())
    with pytest.raises(TurnHistoryError):
        store.restore_session(old)
    assert store.session_id == current


def history_service(tmp_path):
    service = ConversationService(RecordingInference("Result"), ConversationStore(tmp_path / "chat.json"))
    service.run("Old topic")
    old = service.store.session_id
    service.new_session(preserve_history=True)
    service.run("Current topic")
    return service, old


def test_prepared_sidebar_opens_without_listing_and_stays_fresh_while_hidden(app, tmp_path, monkeypatch):
    service, _ = history_service(tmp_path)
    calls = []
    actual = service.list_sessions
    def listing(**kwargs):
        calls.append(QThread.currentThread())
        return actual(**kwargs)
    monkeypatch.setattr(service, "list_sessions", listing)
    window = MainWindow(service, "preloaded")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    try:
        window.prepare_conversation_history()
        assert len(calls) == 1 and window._history_loaded
        assert window.history_sidebar.list.count() == 2 and window.history_sidebar.isHidden()
        window.show()
        for _ in range(2):
            window.history_button.click()
            assert window._history_list_thread is None and not window.history_sidebar.status.text()
            window.history_button.click()
        assert len(calls) == 1
        window.create_new_session()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert len(calls) == 1 and window.history_sidebar.list.count() == 2
        assert window.history_sidebar.list.currentItem() is None
        window.input.setPlainText("Newest topic")
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        count = len(calls)
        assert count == 2 and all(thread != app.thread() for thread in calls[1:])
        window.history_button.click()
        assert len(calls) == count and window._history_list_thread is None
        assert "Newest topic" in window.history_sidebar.list.item(0).text()
        window._clear_profile_view()
        assert not window._history_loaded and window.history_sidebar.list.count() == 0
    finally:
        window.close()
        service.shutdown()


def test_startup_listing_failure_preserves_history_and_retries_on_open(app, tmp_path, monkeypatch):
    service, old = history_service(tmp_path)
    actual = service.list_sessions
    archive = service.store._archive_path(old)
    original = archive.read_bytes()
    def unavailable():
        raise OSError("Synthetic catalog failure")
    monkeypatch.setattr(service, "list_sessions", unavailable)
    window = MainWindow(service, "retry")
    try:
        window.prepare_conversation_history()
        assert not window._history_loaded and "unavailable" in window.history_sidebar.status.text()
        assert archive.read_bytes() == original
        monkeypatch.setattr(service, "list_sessions", actual)
        window.show()
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        assert window._history_loaded and window.history_sidebar.list.count() == 2
        assert archive.read_bytes() == original
    finally:
        window.close()
        service.shutdown()


def test_hidden_sidebar_retries_a_listing_overtaken_by_a_new_session(app, tmp_path, monkeypatch):
    service, _ = history_service(tmp_path)
    window = MainWindow(service, "refresh")
    window.prepare_conversation_history()
    entered, release = Event(), Event()
    actual = service.list_sessions
    calls = []
    def listing(*, cancelled=None):
        sessions = actual(cancelled=cancelled)
        calls.append(sessions)
        if len(calls) == 1:
            entered.set()
            release.wait(5)
        return sessions
    monkeypatch.setattr(service, "list_sessions", listing)
    try:
        window.show()
        window._refresh_history()
        wait_for(entered.is_set)
        window.create_new_session()
        window.input.setPlainText("Newest topic")
        window.submit()
        release.set()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert len(calls) == 2 and window.history_sidebar.isHidden()
        assert window.history_sidebar.list.count() == 3
        assert window.history_sidebar.list.currentItem().data(Qt.ItemDataRole.UserRole) == service.store.session_id
        window.history_button.click()
        assert window._history_list_thread is None and len(calls) == 2
    finally:
        release.set()
        wait_for(lambda: window._history_list_thread is None)
        window.close()
        service.shutdown()


def test_slow_listing_keeps_ui_live_and_profile_clear_rejects_late_results(app, tmp_path, monkeypatch):
    service, old = history_service(tmp_path)
    entered, release, heartbeat = Event(), Event(), Event()
    actual = service.list_sessions
    def slow_list(*, cancelled=None):
        assert QThread.currentThread() != app.thread()
        entered.set()
        release.wait(5)
        return actual(cancelled=cancelled)
    monkeypatch.setattr(service, "list_sessions", slow_list)
    window = MainWindow(service, "loading")
    window.show()
    # A broken synchronous implementation still unwinds instead of hanging pytest.
    rescue = Timer(4, release.set)
    rescue.start()
    try:
        window.history_button.click()
        QTimer.singleShot(0, heartbeat.set)
        wait_for(lambda: entered.is_set() and heartbeat.is_set())
        assert not release.is_set() and window.history_sidebar.isVisible()
        assert window.history_sidebar.status.text() == "Loading conversations…"
        window._clear_profile_view()
        release.set()
        wait_for(lambda: window._history_list_thread is None)
        assert window.history_sidebar.list.count() == 0 and not window.history_button.isEnabled()
    finally:
        release.set()
        rescue.cancel()
        wait_for(lambda: window._history_list_thread is None)
        window.close()
        service.shutdown()


@pytest.mark.parametrize("page_failure", [False, True])
def test_page_loading_is_off_thread_without_resuming_or_accounting(app, tmp_path, monkeypatch, page_failure):
    service, old = history_service(tmp_path)
    entered, release, heartbeat = Event(), Event(), Event()
    window = MainWindow(service, "opening")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: pytest.fail("History must not notify"))
    window.show()
    window.history_button.click()
    wait_for(lambda: window._history_list_thread is None)
    animation = window.history_dock.animation
    wait_for(lambda: animation.state() == animation.State.Stopped)
    sidebar = window.history_sidebar
    sidebar.search.setText("topic")
    item = next(sidebar.list.item(i) for i in range(sidebar.list.count())
                if sidebar.list.item(i).data(Qt.ItemDataRole.UserRole) == old)
    list_geometry = sidebar.list.geometry()
    list_resets = []
    sidebar.list.model().modelReset.connect(lambda: list_resets.append(True))
    actual = service.read_session_page
    current = service.store.session_id
    def slow_page(session_id, **kwargs):
        assert QThread.currentThread() != app.thread()
        entered.set()
        release.wait(5)
        if page_failure:
            raise OSError("Synthetic display failure")
        return actual(session_id, **kwargs)
    def forbidden(*args, **kwargs):
        pytest.fail("Browsing must not resume the engine or account for model context")
    monkeypatch.setattr(service, "read_session_page", slow_page)
    monkeypatch.setattr(service, "restore_session", forbidden)
    monkeypatch.setattr(service, "composer_context_budget", forbidden)
    requests = len(service.inference.calls)
    rescue = Timer(4, release.set)
    rescue.start()
    try:
        sidebar.list.setCurrentItem(item)
        sidebar.list.itemClicked.emit(item)
        QTimer.singleShot(0, heartbeat.set)
        wait_for(lambda: entered.is_set() and heartbeat.is_set())
        assert not release.is_set() and not window.input.isEnabled()
        assert sidebar.status.isHidden() and sidebar.list.geometry() == list_geometry
        assert [str(message._content) for message in window.chat._messages] == ["Current topic", "Result"]
        release.set()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window.input.isEnabled() and service.store.session_id == current
        assert not list_resets and sidebar.search.text() == "topic"
        selected = sidebar.list.currentItem()
        assert selected.data(Qt.ItemDataRole.UserRole) == (current if page_failure else old)
        assert [str(message._content) for message in window.chat._messages] == ["Current topic" if page_failure else "Old topic", "Result"]
        assert len(service.inference.calls) == requests
        if page_failure:
            assert sidebar.status.isVisible() and "Could not open" in sidebar.status.text()
        else:
            assert sidebar.status.isHidden() and sidebar.list.geometry() == list_geometry
            assert window.context_window.toolTip() == "Context calculated when continuing"
    finally:
        release.set()
        rescue.cancel()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        window.close()
        service.shutdown()


def test_close_cancels_listing_and_drains_its_owned_thread(app, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app.ui.profile_application import ProfileApplication

    service, _ = history_service(tmp_path)
    entered = Event()
    def listing(*, cancelled=None):
        entered.set()
        assert cancelled.wait(5)
        return []
    monkeypatch.setattr(service, "list_sessions", listing)
    window = MainWindow(service, "closing")
    window.show()
    window.history_button.click()
    wait_for(entered.is_set)
    retired = SimpleNamespace(_retired=[window], manager=SimpleNamespace(session=None), _legacy_pending=None)
    ProfileApplication._collect_retired(retired)
    assert retired._retired == [window]  # A hidden refresh still owns its view.
    window.close()
    wait_for(lambda: window._history_list_thread is None and not window.isVisible())
    ProfileApplication._collect_retired(retired)
    assert not retired._retired
    service.shutdown()
