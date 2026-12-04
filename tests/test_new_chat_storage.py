"""New chat snapshots durable bytes; display caches never gate the handoff."""
import json

import pytest

from app.conversation.store import ChatMessage, Conversation, ConversationStore, TurnHistoryError
from app.state.storage import JsonStore
from app.vault.engine import Vault
from app.vault.session import ProfileSession
from app.vault.types import OriginalChanged, RecordWrite, RecoveryRequired, State, StorageUnavailable


@pytest.fixture(params=[False, True], ids=["plain", "encrypted"])
def history(tmp_path, request):
    session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-handoff")) if request.param else None
    path = session.storage_path("state/conversation_v1/conversation.json") if session else tmp_path / "chat.json"
    store = ConversationStore(path)
    yield store, session
    if session:
        session.lock()


@pytest.mark.parametrize("closed", [False, True])
def test_new_chat_reuses_committed_bytes_and_summary_then_builds_pages_on_demand(history, monkeypatch, closed):
    store, session = history
    messages = [ChatMessage(role="user", content='Topic "session_status": "active" — ő'),
                ChatMessage(role="assistant", content="Preserve this answer",
                            metadata={"session_status": "active", "items": list(range(1000)), "null": None})]
    store._commit(Conversation(messages=messages, working_directory="C:/synthetic"))
    if closed:
        store.close_session()
    old = store.session_id
    expected = json.loads(store.path.read_text(encoding="utf-8"))
    expected["session_status"] = "closed"
    dump, dump_json = Conversation.model_dump, Conversation.model_dump_json
    with monkeypatch.context() as patch:
        def guarded_dump(document, *args, **kwargs):
            assert not document.messages and not document.turns, "New chat reserialized old history"
            return dump(document, *args, **kwargs)
        def guarded_json(document, *args, **kwargs):
            assert not document.messages and not document.turns, "New chat reserialized old history"
            return dump_json(document, *args, **kwargs)
        def forbidden(*args, **kwargs):
            pytest.fail("New chat must not build pages or reread the archived title")
        patch.setattr(Conversation, "model_dump", guarded_dump)
        patch.setattr(Conversation, "model_dump_json", guarded_json)
        patch.setattr(store, "_write_display_pages", forbidden)
        patch.setattr(store, "_read_archive_summary", forbidden)
        store.new_session(preserve_history=True)
        entries = store.list_sessions()
    assert {item["session_id"] for item in entries} == {old, store.session_id}
    assert not (store._display_path(old) / "header.json").exists()
    assert json.loads(store._archive_path(old).read_text(encoding="utf-8")) == expected
    assert "Preserve this answer" not in repr(store._archive_cache)
    first = store.read_session_page(old)
    assert [message.content for message in first["messages"]] == [message.content for message in messages]
    assert store._read_archive(store._archive_path(old)).messages[1].model_extra == messages[1].model_extra
    with monkeypatch.context() as patch:
        patch.setattr(store, "_rebuild_display_pages", lambda *a, **k: pytest.fail("Warm pages rebuilt"))
        assert store.read_session_page(old)["session_id"] == old


def test_changed_committed_source_cannot_replace_an_existing_archive(history):
    store, _ = history
    store.append("user", "Previous result")
    old = store.session_id
    store.new_session(preserve_history=True)
    store.restore_session(old)
    archive = store._archive_path(old)
    before = archive.read_bytes()
    changed = json.loads(store.path.read_text(encoding="utf-8"))
    changed["messages"][0]["content"] = "Externally replaced result"
    JsonStore(store.path).save(changed)
    active_bytes = store.path.read_bytes()
    with pytest.raises(TurnHistoryError, match="archived safely"):
        store.new_session(preserve_history=True)
    assert store.session_id == old and store.messages()[0]["content"] == "Previous result"
    assert store.path.read_bytes() == active_bytes and archive.read_bytes() == before


def test_legacy_layout_is_normalized_by_existing_startup_save(history):
    store, _ = history
    legacy = Conversation(messages=[ChatMessage(role="user", content="Legacy topic")])
    JsonStore(store.path).save(legacy.model_dump(mode="json"))
    restarted = ConversationStore(store.path)
    restarted.new_session(preserve_history=True)
    saved = json.loads(restarted._archive_path(legacy.conversation_id).read_text(encoding="utf-8"))
    assert saved["session_status"] == "closed" and saved["messages"][0]["content"] == "Legacy topic"


def test_unexpected_snapshot_header_preserves_both_records(history):
    store, _ = history
    store.append("user", "Keep current")
    target = store._archive_path(store.session_id)
    JsonStore(target).save({"existing": "preserve archive"})
    before = target.read_bytes()
    with pytest.raises(ValueError, match="snapshot"):
        store._store.snapshot(target, signature=store._saved_signature,
                              prefix=b"unexpected", replacement=b"replacement"[:10])
    assert target.read_bytes() == before
    assert store.messages()[0]["content"] == "Keep current"


def test_encrypted_snapshot_failure_retains_previous_archive_and_attachment_graph(tmp_path, monkeypatch):
    session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-copy-failure"))
    vault = session._vault
    try:
        vault.write_batch((RecordWrite("asset", b"synthetic attachment", retained=False),
                           RecordWrite("active", b"synthetic record", ("asset",)),
                           RecordWrite("archive", b"previous archive")))
        version = vault.record_version("active")
        def fail(catalog):
            raise OSError("Synthetic catalog failure")
        with monkeypatch.context() as patch:
            patch.setattr(vault, "_commit", fail)
            with pytest.raises(StorageUnavailable):
                vault.copy_record("active", "archive", expected_version=version, rewrite=lambda data: data)
        assert vault.state == State.UNAVAILABLE
        vault.unlock(b"synthetic-copy-failure")
        assert vault.read("archive") == b"previous archive" and vault.read("asset") == b"synthetic attachment"
        vault.copy_record("active", "archive", expected_version=version, rewrite=lambda data: data)
        vault.put("active", b"empty replacement")
        assert vault.read("archive") == b"synthetic record" and vault.read("asset") == b"synthetic attachment"
        vault.delete(("archive",))
        assert "asset" not in vault.list_paths()
    finally:
        session.lock()


def test_encrypted_copy_authenticates_source_and_checks_its_revision(tmp_path):
    vault = Vault.create(tmp_path / "profile", b"synthetic-copy-authentication")
    try:
        vault.put("active", b"synthetic record")
        vault.put("archive", b"previous archive")
        old_version = vault.record_version("active")
        vault.put("active", b"synthetic record")  # Same-sized replacement has a new authenticated revision.
        with pytest.raises(OriginalChanged):
            vault.copy_record("active", "archive", expected_version=old_version, rewrite=lambda data: data)
        version = vault.record_version("active")
        object_path = vault.root / "objects" / (version + ".bin")
        original = object_path.read_bytes()
        archive_path = vault.root / "objects" / (vault.record_version("archive") + ".bin")
        archive_bytes = archive_path.read_bytes()
        damaged = bytearray(original)
        damaged[-1] ^= 1
        object_path.write_bytes(damaged)
        with pytest.raises(RecoveryRequired):
            vault.copy_record("active", "archive", expected_version=version,
                              rewrite=lambda data: pytest.fail("Unauthenticated data reached the copier"))
        assert vault.state == State.RECOVERY_REQUIRED and archive_path.read_bytes() == archive_bytes
        object_path.write_bytes(original)  # Repair only this disposable corruption fixture to reopen it.
        vault.unlock(b"synthetic-copy-authentication")
        assert vault.read("archive") == b"previous archive"
    finally:
        vault.lock()


def test_plain_snapshot_failed_publication_preserves_records_and_releases_handles(tmp_path, monkeypatch):
    import app.state.storage as storage
    store = ConversationStore(tmp_path / "chat.json")
    store.append("user", "Keep this committed result")
    target = store._archive_path(store.session_id)
    JsonStore(target).save({"existing": "previous archive"})
    source_bytes, archive_bytes = store.path.read_bytes(), target.read_bytes()
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("Synthetic snapshot publication failure")
        patch.setattr(storage, "replace_state_file", fail)
        with pytest.raises(TurnHistoryError):
            store.new_session(preserve_history=True)
    assert store.path.read_bytes() == source_bytes and target.read_bytes() == archive_bytes
    assert not target.with_suffix(".json.tmp").exists()
    moved = store.path.with_name("handle-check.json")
    store.path.rename(moved)
    moved.rename(store.path)
    store.new_session(preserve_history=True)
    assert json.loads(target.read_text())["messages"][0]["content"] == "Keep this committed result"


def test_encrypted_snapshot_cannot_cross_profile_or_write_plaintext(tmp_path):
    session = ProfileSession(Vault.create(tmp_path / "one", b"synthetic-one"))
    other = ProfileSession(Vault.create(tmp_path / "two", b"synthetic-two"))
    try:
        store = ConversationStore(session.storage_path("state/chat.json"))
        store.append("user", "Private synthetic result")
        for target in (tmp_path / "plain.json", other.storage_path("state/archive.json")):
            with pytest.raises(ValueError, match="selected profile"):
                store._store.snapshot(target, signature=store._saved_signature,
                                      prefix=b"active", replacement=b"closed")
            assert not target.exists()
    finally:
        session.lock()
        other.lock()


def test_plain_snapshot_rejects_changes_during_copy_without_publishing(tmp_path, monkeypatch):
    import app.state.storage as storage
    store = ConversationStore(tmp_path / "chat.json")
    store.append("user", "Retain the previous archive")
    target = store._archive_path(store.session_id)
    JsonStore(target).save({"existing": "previous archive"})
    before = target.read_bytes()
    fsync = storage.os.fsync
    def change_source(fd):
        with store.path.open("ab") as handle:
            handle.write(b" ")
        fsync(fd)
    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "fsync", change_source)
        with pytest.raises(TurnHistoryError):
            store.new_session(preserve_history=True)
    assert target.read_bytes() == before and store.messages()[0]["content"] == "Retain the previous archive"


def test_archive_snapshot_reclaims_display_capacity_without_removing_canonical_history(tmp_path):
    session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-snapshot-capacity"))
    try:
        vault = session._vault
        store = ConversationStore(session.storage_path("state/conversation_v1/conversation.json"))
        store.append("user", "Earlier history")
        store.append("assistant", "x" * 200000)
        first = store.session_id
        store.new_session(preserve_history=True)
        store.read_session_page(first)
        prefix = store._display_path(first).parent.key + "/"
        assert any(path.startswith(prefix) for path in vault.list_paths())
        store.append("user", "Current history")
        store.append("assistant", "y" * 100000)
        current = store.session_id
        vault.set_quota(vault.usage_bytes() + 32 * 1024)
        store.new_session(preserve_history=True)
        assert not any(path.startswith(prefix) for path in vault.list_paths())
        assert store._read_archive(store._archive_path(first)).messages[0].content == "Earlier history"
        assert store._read_archive(store._archive_path(current)).messages[0].content == "Current history"
    finally:
        session.lock()
