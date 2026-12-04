"""New-chat storage stays off Qt's thread and preserves the old view on failure."""
from threading import Event, Thread, Timer, get_ident

import pytest
from PySide6.QtCore import QTimer

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.state.storage import JsonStore
from app.settings.personality import PersonalitySettings
from app.ui.main_window import MainWindow
from app.vault.engine import Vault
from app.vault.session import ProfileSession
from tests.test_attachment_composer import wait_for
from tests.test_conversation import RecordingInference
from tests.test_gui_language import app


@pytest.fixture(params=[False, True], ids=['plain', 'encrypted'])
def chat(app, tmp_path, request):
    session = ProfileSession(Vault.create(tmp_path / 'profile', b'synthetic-new-chat-worker')) if request.param else None
    path = session.storage_path('state/conversation_v1/conversation.json') if session else tmp_path / 'chat.json'
    store = ConversationStore(path)
    store.append('user', 'Synthetic previous question')
    store.append('assistant', 'Synthetic previous answer')
    service = ConversationService(RecordingInference(), store)
    window = MainWindow(service, 'SYNTHETIC', preferences_store=JsonStore(tmp_path / 'ui.json'))
    window.input.setPlainText('Keep this unsent draft')
    window.show()
    app.processEvents()
    yield window, service, session
    wait_for(lambda: window.thread is None and window._history_list_thread is None)
    window.close()
    wait_for(lambda: not window.isVisible())
    service.shutdown()
    app.processEvents()
    if session: session.lock()


def test_new_chat_opens_before_first_send_and_archives_off_thread(chat, app, monkeypatch):
    window, service, _ = chat
    entered, release, heartbeat = Event(), Event(), Event()
    calls = []
    previous = service.store.session_id
    original = service.store._store.snapshot

    def blocked(path, **kwargs):
        calls.append(get_ident())
        entered.set()
        assert release.wait(5)
        return original(path, **kwargs)

    monkeypatch.setattr(service.store._store, 'snapshot', blocked)
    window.new_session_button.click()
    assert window.thread is None and not calls
    assert window._pending_new_chat and window._intro_transition is not None
    assert service.store.session_id == previous and not window.chat._messages
    assert window.send.isEnabled() and not window.input.toPlainText()
    assert window._conversation_drafts[previous] == 'Keep this unsent draft'

    window.input.setPlainText('Synthetic first message')
    try:
        window.submit()
        wait_for(entered.is_set)
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set)
        assert len(calls) == 1 and calls[0] != get_ident()
        assert window.input.toPlainText() == 'Synthetic first message'
        assert not window.send.isEnabled() and not service.inference.calls
    finally:
        release.set()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert not window._pending_new_chat
    assert window._view_session_id == service.store.session_id != previous
    assert service.store.messages()[0]['content'] == 'Synthetic first message'
    assert not any('Synthetic previous question' in str(call) for call in service.inference.calls)
    assert len(service.read_session_page(previous)['messages']) == 2


@pytest.mark.parametrize('stage', ['archive', 'active'])
def test_failed_save_preserves_chat_draft_and_attachments(chat, monkeypatch, stage, tmp_path):
    window, service, _ = chat
    store = service.store
    previous = store.session_id
    before = store.path.read_bytes()
    window.create_new_session()
    window.input.setPlainText("Keep this unsent draft")
    source = tmp_path / "draft.txt"
    source.write_bytes(b"synthetic draft attachment")
    window.attachment_tray.add_paths([source])
    wait_for(lambda: window.attachment_tray.ready)
    ref = window.attachment_tray.references[0]
    assert ref.conversation_id != previous
    original = store._save_document

    def fail(path, document):
        if (stage == 'archive' and path.parent.name == 'archives') or (stage == 'active' and path == store.path):
            raise OSError('Synthetic storage failure')
        return original(path, document)

    monkeypatch.setattr(store, '_save_document', fail)
    if stage == 'archive':
        def fail_snapshot(*args, **kwargs):
            raise OSError('Synthetic storage failure')
        monkeypatch.setattr(store._store, 'snapshot', fail_snapshot)
    window.submit()
    wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert store.session_id == previous and window._pending_new_chat
    assert store.path.read_bytes() == before
    assert window.input.toPlainText() == 'Keep this unsent draft'
    assert window._intro_active and window.attachment_tray.references == (ref,)
    store.attachment_store.verify(ref)
    assert not window.chat._messages and not service.inference.calls
    assert window.send.isEnabled()


def test_close_waits_for_the_owned_save_before_shutting_down_service(chat, app, monkeypatch):
    window, service, _ = chat
    entered, release = Event(), Event()
    original = service.store._store.snapshot
    shutdown = service.shutdown
    closed = []

    def blocked(path, **kwargs):
        if path.parent.name == 'archives':
            entered.set()
            assert release.wait(5)
        return original(path, **kwargs)

    def record_shutdown():
        closed.append(True)
        shutdown()

    monkeypatch.setattr(service.store._store, 'snapshot', blocked)
    monkeypatch.setattr(service, 'shutdown', record_shutdown)
    try:
        window.create_new_session()
        window.input.setPlainText("Synthetic first message")
        window.submit()
        wait_for(entered.is_set)
        window.close()
        app.processEvents()
        assert window.thread is not None and not closed and not window.isEnabled()
    finally:
        release.set()
        wait_for(lambda: window.thread is None and window._history_list_thread is None and not window.isVisible())
    assert closed and not window.isVisible()


@pytest.mark.parametrize('chat', [True], indirect=True, ids=['encrypted'])
def test_profile_lock_drains_worker_and_rejects_late_gui_results(chat, app, monkeypatch):
    window, service, session = chat
    window.bind_profile(session)
    entered, release = Event(), Event()
    original = service.store._store.snapshot

    def blocked(path, **kwargs):
        if path.parent.name == 'archives':
            entered.set()
            assert release.wait(5)
        return original(path, **kwargs)

    monkeypatch.setattr(service.store._store, 'snapshot', blocked)
    window.create_new_session()
    window.input.setPlainText("Synthetic first message")
    window.submit()
    wait_for(entered.is_set)
    timer = Timer(.05, release.set)
    timer.start()
    try:
        session.lock()
    finally:
        release.set()
        timer.join()
    wait_for(lambda: window.thread is None and window._history_list_thread is None)
    app.processEvents()
    assert not window._pending_new_chat and not window.input.toPlainText()
    assert not window.chat._messages and not window.isEnabled()


@pytest.mark.parametrize('chat', [True], indirect=True, ids=['encrypted'])
def test_click_stays_live_while_another_operation_holds_protected_preferences(chat, app):
    window, service, session = chat
    # Production preferences share the vault's operation gate. The original worker
    # tests encrypted only conversation storage and missed this UI dependency.
    service.personality_settings = PersonalitySettings(JsonStore(session.storage_path('state/personality.json')))
    entered, release, heartbeat = Event(), Event(), Event()
    previous = window._view_session_id

    def hold_vault():
        with session.operation():
            entered.set()
            release.wait(5)

    holder = Thread(target=hold_vault)
    holder.start()
    assert entered.wait(3)
    safety = Timer(.5, release.set)  # Bound an old-code regression rather than hanging Qt.
    safety.start()
    try:
        window.new_session_button.click()
        assert not release.is_set(), 'The click waited for protected preference IO'
        QTimer.singleShot(0, heartbeat.set)
        wait_for(heartbeat.is_set)
        assert not release.is_set(), 'Qt could not process events while storage was busy'
        assert window.thread is None and window._pending_new_chat
        assert window._conversation_drafts[previous] == 'Keep this unsent draft'
        assert window.personality_selector.isEnabled() and window.send.isEnabled()
    finally:
        release.set()
        safety.cancel()
        safety.join()
        holder.join()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert not window.chat._messages and window.personality_selector.isEnabled()


def test_previous_conversation_is_still_openable_before_first_send(chat):
    window, service, _ = chat
    previous = service.store.session_id
    window.create_new_session()
    window._open_conversation(previous)
    wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert not window._pending_new_chat and window._view_session_id == previous
    assert window.input.toPlainText() == 'Keep this unsent draft'
    assert len(window.chat._messages) == 2

def test_first_input_persistence_failure_restores_text_without_running_model(chat, monkeypatch):
    window, service, _ = chat
    previous = service.store.session_id
    window.create_new_session()
    window.input.setPlainText('Retry this first message')

    def fail(*args, **kwargs):
        raise OSError('Synthetic first input write failure')

    with monkeypatch.context() as patch:
        patch.setattr(service.store, 'begin_turn', fail)
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert window.input.toPlainText() == 'Retry this first message'
    assert not service.inference.calls
    assert len(service.read_session_page(previous)['messages']) == 2

    window.submit()
    wait_for(lambda: window.thread is None and window._history_list_thread is None)
    assert service.store.messages()[0]['content'] == 'Retry this first message'
