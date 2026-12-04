"""Focused inventory, lifecycle, selection and actual Settings/tool boundaries."""
import asyncio
import json
import os
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.inference import model_discovery as discovery_module
from app.inference.model_discovery import ApiModel, ModelDiscovery, parse_models
from app.settings.openai_cloud import OpenAIModelCatalog, OpenAIModelProfile
from app.capabilities.provider_models import ProviderModelsAccess, ProviderModelsArguments, ProviderModelsCapability
from app.capabilities.contracts import CapabilityContext, CapabilityExecutionError
from app.runtime.cancellation import CancellationSource, CancellationToken, TaskCancelled
from tests.test_openai_phase1 import config, engine_with_transport, response
from tests.test_cloud_attachment_input import native_sdk


IDS = ("gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-astra", "gpt-image-2.5-flare",
       "text-embedding-3-small", "unknown-alias", "gpt-6.1-terra-2026-10-29", "ft:private:example")


def records(ids=IDS):
    return tuple(ApiModel(model, "openai", 1) for model in ids)


def install_listing(monkeypatch, ids=IDS, *, api_key="test-key-never-live"):
    async def fetch(base_url, key):
        assert key == api_key
        return records(ids)
    monkeypatch.setattr(discovery_module, "fetch_openai_models", fetch)


def make_discovery(monkeypatch, ids=IDS):
    install_listing(monkeypatch, ids)
    return ModelDiscovery("https://api.openai.com/v1", "test-key-never-live")


def context(tmp_path, cancellation=None):
    return CapabilityContext("call", "session", "turn", tmp_path, (tmp_path,), cancellation or CancellationToken())


def test_all_ids_deduped_exactly_without_prefix_filtering():
    payload = {"object": "list", "data": [{"id": key, "object": "model", "created": 1,
        "owned_by": "openai"} for key in (*IDS, IDS[0])]}
    parsed = parse_models(payload)
    assert [item.id for item in parsed] == sorted(IDS)


@pytest.mark.parametrize("payload", [
    {"object": "list", "data": [], "has_more": True},
    {"object": "list", "data": [{"id": "x", "object": "model", "created": True, "owned_by": "o"}]},
    {"object": "list", "data": [{"id": "x\nsecret", "object": "model", "created": 1, "owned_by": "o"}]},
    {"object": "list", "data": [{"id": "x", "object": "model", "created": 1, "owned_by": "o", "shutdown_date": "tomorrow"}]},
    {"data": []},
])
def test_invalid_or_partial_listing_is_never_published(payload):
    with pytest.raises(ValueError):
        parse_models(payload)


def test_discovery_complete_stale_error_and_no_secret_output(monkeypatch):
    discovery = make_discovery(monkeypatch)
    try:
        assert discovery.refresh().wait(3)
        before = discovery.snapshot()
        assert before.complete and len(before.models) == len(IDS)
        assert discovery.refresh().is_set()
        async def fail(*args):
            raise RuntimeError("test-key-never-live private provider body")
        monkeypatch.setattr(discovery_module, "fetch_openai_models", fail)
        assert discovery.refresh(force=True).wait(3)
        failed = discovery.snapshot()
        assert failed.models == before.models and failed.fetched_at == before.fetched_at
        assert failed.stale and failed.error == "provider_unavailable"
        assert "private provider body" not in repr(failed)
        assert "test-key-never-live" not in repr(failed)
        assert discovery.refresh().is_set()  # An offline turn must not trigger another retry.
        assert discovery.snapshot().revision == failed.revision
    finally:
        discovery.close()


def test_empty_listing_differs_from_missing_credentials(monkeypatch):
    discovery = make_discovery(monkeypatch, ())
    try:
        assert discovery.refresh().wait(3)
        assert discovery.snapshot().complete and not discovery.snapshot().models
        discovery.set_api_key("")
        assert discovery.refresh().wait(3)
        assert not discovery.snapshot().complete and discovery.snapshot().error == "authentication"
    finally:
        discovery.close()


def test_inventory_persists_in_its_encrypted_profile_without_claiming_current_access(monkeypatch, tmp_path):
    from app.state.storage import JsonStore
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession

    base_url = "https://api.openai.com/v1"
    record = "state/cloud_model_inventory_v1.json"
    model = "gpt-4.1-mini-2025-04-14"
    models = (model, "ft:private:example")
    password = b"synthetic-catalog-password"
    root = tmp_path / "profile"
    session = ProfileSession(Vault.create(root, password))
    try:
        install_listing(monkeypatch, models)
        store = JsonStore(session.storage_path(record))
        first = ModelDiscovery(base_url, "test-key-never-live", session=session, cache_store=store)
        assert first.refresh().wait(3) and first.remember()
        fetched_at = first.snapshot().fetched_at
        assert "test-key-never-live" not in json.dumps(store.load())
        worker, runner = first._worker, first._runner
    finally:
        session.lock()
    assert not worker.is_alive() and not runner._thread.is_alive()
    assert all(b"ft:private:example" not in file.read_bytes() for file in root.rglob("*") if file.is_file())

    vault = Vault(root)
    vault.unlock(password)
    reopened = ProfileSession(vault)
    other = ProfileSession(Vault.create(tmp_path / "other", password))
    try:
        store = JsonStore(reopened.storage_path(record))
        restored = ModelDiscovery(base_url, session=reopened, cache_store=store)
        other_inventory = ModelDiscovery(base_url, session=other, cache_store=JsonStore(other.storage_path(record)))
        assert not other_inventory.snapshot(include_saved=True).complete
        assert not restored.snapshot().complete
        saved = restored.snapshot(include_saved=True)
        assert saved.cached and saved.stale and saved.fetched_at == fetched_at
        assert {entry.id for entry in saved.models} == set(models)
        catalog = OpenAIModelCatalog(config(), reopened.storage_path("state/selection.json"), discovery=restored)
        baseline = catalog.current_profile
        catalog.select(model)
        assert catalog.current_profile.id == model and catalog.current_profile.max_output_tokens == 32768
        catalog.select(baseline.id)
        assert catalog.current_profile == baseline

        restored.set_api_key("new-key-never-live")
        assert not restored.snapshot().complete and restored.snapshot(include_saved=True).cached
        async def fail(*args):
            raise TimeoutError
        monkeypatch.setattr(discovery_module, "fetch_openai_models", fail)
        assert restored.refresh(force=True).wait(3) and restored.remember()
        assert restored.snapshot(include_saved=True).fetched_at == fetched_at
        assert len(store.load()["data"]) == 2
        install_listing(monkeypatch, ("gpt-6-luna",), api_key="new-key-never-live")
        assert restored.refresh(force=True).wait(3) and restored.remember()
        assert not restored.snapshot(include_saved=True).cached
        assert [entry["id"] for entry in store.load()["data"]] == ["gpt-6-luna"]
    finally:
        other.lock()
        reopened.lock()


def test_connection_change_cancels_deduplicates_discards_and_releases(monkeypatch):
    entered, cancelled = Event(), Event()
    async def block(*args):
        entered.set()
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()
    monkeypatch.setattr(discovery_module, "fetch_openai_models", block)
    discovery = ModelDiscovery("https://api.openai.com/v1", "old-private-key")
    done = discovery.refresh()
    assert entered.wait(3)
    assert discovery.refresh(force=True) is done
    worker, runner = discovery._worker, discovery._runner
    discovery.set_api_key("new-private-key")
    assert cancelled.is_set() and done.is_set()
    assert not worker.is_alive() and not runner._thread.is_alive()
    assert not discovery.snapshot().models and not discovery.snapshot().complete
    discovery.close()
    discovery.set_api_key("")  # Credential revocation after session stop is safe.


def test_profile_lock_stops_owned_discovery_and_revokes_reads(monkeypatch):
    from app.vault.credentials import _EphemeralSession
    from app.vault.types import VaultLocked
    session, entered = _EphemeralSession(), Event()
    async def block(*args):
        entered.set()
        await asyncio.sleep(60)
    monkeypatch.setattr(discovery_module, "fetch_openai_models", block)
    discovery = ModelDiscovery("https://api.openai.com/v1", "test", session=session)
    done = discovery.refresh()
    assert entered.wait(3)
    worker, runner = discovery._worker, discovery._runner
    session.lock()
    assert done.is_set() and not worker.is_alive() and not runner._thread.is_alive()
    with pytest.raises(VaultLocked):
        discovery.snapshot()
    with pytest.raises(VaultLocked):
        discovery.refresh()


def test_tool_cancellation_does_not_wait_for_the_catalog_deadline(monkeypatch, tmp_path):
    source = CancellationSource()
    source.cancel()
    discovery = make_discovery(monkeypatch)
    cloud = SimpleNamespace(model_discovery=discovery, catalog=OpenAIModelCatalog(config(), discovery=discovery))
    try:
        with pytest.raises(TaskCancelled):
            ProviderModelsAccess(SimpleNamespace(mode="cloud", cloud=cloud)).execute(
                ProviderModelsArguments(refresh=True), context(tmp_path, source.token))
        assert discovery._worker is None
    finally:
        discovery.close()


def test_production_bootstrap_registers_and_authorizes_catalog_read(monkeypatch, tmp_path):
    from app.agent.bootstrap import build_agent_runtime
    from app.inference.hybrid import HybridInferenceEngine
    from app.settings.agent import AgentFeatureConfig
    from app.security.permissions import PermissionDecision, prepare_capability_call
    cloud, _, requests, _ = engine_with_transport(monkeypatch)
    install_listing(monkeypatch)
    inference = HybridInferenceEngine(local=None, cloud=cloud, default_mode="cloud", fallback_to_local=False)
    runtime = build_agent_runtime(inference, config=AgentFeatureConfig(filesystem_stat_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state")
    try:
        assert "provider.models" in runtime.registry.model_visible_names
        from app.inference.openai_tools import responses_function_tools
        definitions = runtime.registry.model_definitions()
        before = [definition.model_dump_json() for definition in definitions]
        tools = responses_function_tools(definitions)
        assert len(tools) == 2 and all(tool["strict"] is True for tool in tools)
        assert [definition.model_dump_json() for definition in definitions] == before
        capability = runtime.registry.resolve("provider.models")
        result = capability.invoke({"search": "ft:"}, context(tmp_path))
        assert result.success and result.output["total"] == 1
        assert not requests and cloud.active_model == "gpt-6-luna"
        prepared = prepare_capability_call(capability, {}, context(tmp_path))
        assert runtime.permission_gate.evaluate(prepared).decision == PermissionDecision.ALLOW
    finally:
        runtime.shutdown()
        inference.close()


def test_provider_models_dispatches_through_existing_conversation_loop(monkeypatch, tmp_path):
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.inference.hybrid import HybridInferenceEngine
    from app.inference.protocol import ModelResponse
    from app.settings.agent import AgentFeatureConfig
    from tests.test_t3_orchestration import Replay, call
    cloud, _, _, _ = engine_with_transport(monkeypatch)
    install_listing(monkeypatch)
    replay = Replay([call("provider.models", {"search": "terra"}), ModelResponse.text("The catalog includes a compatible Terra chat model and an unknown snapshot.")])
    monkeypatch.setattr(cloud, "respond_with_capabilities", replay.respond_with_capabilities)
    inference = HybridInferenceEngine(local=None, cloud=cloud, default_mode="cloud", fallback_to_local=False)
    runtime = build_agent_runtime(inference, config=AgentFeatureConfig(filesystem_stat_enabled=True),
        portable_root=tmp_path, state_directory=tmp_path / "state")
    service = ConversationService(inference, ConversationStore(tmp_path / "state/history.json"),
        agent_runtime=runtime, portable_root=tmp_path)
    try:
        answer = service.run("Which Terra models are listed by this API connection?")
        assert "Terra" in answer
        settled = service._turn_result.settled_calls
        assert len(settled) == 1 and settled[0].result.success
        assert settled[0].result.output["total"] == 2
        assert not runtime.approval_manager.records and cloud.active_model == "gpt-6-luna"
    finally:
        service.shutdown()


def test_tool_utf8_page_bound_keeps_every_id_reachable(monkeypatch, tmp_path):
    ids = tuple(("界" * 490) + str(index) for index in range(100))
    discovery = make_discovery(monkeypatch, ids)
    cloud = SimpleNamespace(model_discovery=discovery, catalog=OpenAIModelCatalog(config(), discovery=discovery))
    access = ProviderModelsAccess(SimpleNamespace(mode="cloud", cloud=cloud))
    try:
        seen, cursor = set(), None
        while True:
            page = access.execute(ProviderModelsArguments(limit=100, cursor=cursor), context(tmp_path))
            assert len(json.dumps(page, ensure_ascii=False).encode("utf-8")) < 26 * 1024
            seen.update(entry["id"] for entry in page["models"] if entry["listed"])
            cursor = page["next_cursor"]
            if cursor is None:
                break
        assert seen == set(ids)
    finally:
        discovery.close()


@pytest.mark.parametrize("status,code", [(401, "authentication"), (403, "permission"), (429, "rate_limit"), (500, "provider_unavailable")])
def test_real_listing_transport_sanitizes_errors(monkeypatch, status, code):
    factory = httpx.AsyncClient
    def handler(request):
        assert request.url == "https://api.openai.com/v1/models"
        assert request.headers["authorization"] == "Bearer synthetic-secret"
        return httpx.Response(status, json={"error": "private upstream details"})
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: factory(transport=httpx.MockTransport(handler), **kwargs))
    discovery = ModelDiscovery("https://api.openai.com/v1", "synthetic-secret")
    try:
        assert discovery.refresh().wait(3)
        snapshot = discovery.snapshot()
        assert snapshot.error == code and not snapshot.complete
        assert "synthetic-secret" not in repr(snapshot) and "upstream" not in repr(snapshot)
    finally:
        discovery.close()


def test_real_transport_enforces_size_limit_and_timeout(monkeypatch):
    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * 33))
    monkeypatch.setattr(discovery_module, "MAX_BYTES", 32)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: factory(transport=transport, **kwargs))
    discovery = ModelDiscovery("https://api.openai.com/v1", "test")
    try:
        assert discovery.refresh().wait(3)
        assert discovery.snapshot().error == "malformed_response"
        async def slow(request):
            await asyncio.sleep(1)
            return httpx.Response(200)
        transport.handler = slow
        monkeypatch.setattr(discovery_module, "TIMEOUT", 0.02)
        assert discovery.refresh(force=True).wait(3)
        assert discovery.snapshot().error == "timeout"
    finally:
        discovery.close()


def test_tool_pages_search_revision_and_preserves_selection(monkeypatch, tmp_path):
    discovery = make_discovery(monkeypatch)
    catalog = OpenAIModelCatalog(config(), discovery=discovery)
    cloud = SimpleNamespace(model_discovery=discovery, catalog=catalog)
    inference = SimpleNamespace(mode="cloud", cloud=cloud)
    access = ProviderModelsAccess(inference)
    try:
        first = access.execute(ProviderModelsArguments(limit=3), context(tmp_path))
        assert first["complete"] and first["total"] == len(IDS)
        entries, page = first["models"], first
        while page["next_cursor"]:
            page = access.execute(ProviderModelsArguments(limit=3, cursor=page["next_cursor"]), context(tmp_path))
            entries += page["models"]
        assert {entry["id"] for entry in entries} == set(IDS)
        assert catalog.current_id == "gpt-6-luna"
        assert not any(entry["qualified"] for entry in entries)
        found = access.execute(ProviderModelsArguments(search="FT:"), context(tmp_path))
        assert [entry["id"] for entry in found["models"]] == ["ft:private:example"]
        with pytest.raises(CapabilityExecutionError):
            access.execute(ProviderModelsArguments(search="gpt", cursor=first["next_cursor"]), context(tmp_path))
        assert discovery.refresh(force=True).wait(3)
        with pytest.raises(CapabilityExecutionError):
            access.execute(ProviderModelsArguments(cursor=first["next_cursor"]), context(tmp_path))
        inference.mode = "local"
        assert not ProviderModelsCapability(access).available
        with pytest.raises(CapabilityExecutionError):
            access.execute(ProviderModelsArguments(), context(tmp_path))
    finally:
        discovery.close()


def test_new_profiles_switch_effective_wire_limits_and_restore(monkeypatch, tmp_path):
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.inference.hybrid import HybridInferenceEngine
    cloud, client, requests, _ = engine_with_transport(monkeypatch)
    install_listing(monkeypatch)
    cloud.catalog = OpenAIModelCatalog(cloud.config, tmp_path / "selection.json", discovery=cloud.model_discovery)
    hybrid = HybridInferenceEngine(local=None, cloud=cloud, default_mode="cloud", fallback_to_local=False)
    service = ConversationService(hybrid, ConversationStore(tmp_path / "history.json"))
    baseline = cloud.config.model_dump_json()
    try:
        assert cloud.model_discovery.refresh().wait(3)
        assert len(cloud.catalog.profiles) == 4
        service.run("Synthetic first turn")
        history = service.store.messages()
        service.select_cloud_model("gpt-6.1-terra")
        assert service.store.messages() == history
        assert (hybrid.context_length, hybrid.max_response_tokens) == (1050000, 128000)
        rows = {row["metric"]: row["value"] for row in service.status_dashboard().datasets[0].rows}
        assert rows["Active model"] == "gpt-6.1-terra"
        assert rows["Active model input limit"] == "922,000"
        assert rows["Active model output allowance"] == "128,000"
        service.run("Synthetic second turn")
        body = json.loads(requests[-1].content)
        assert body["model"] == "gpt-6.1-terra" and body["reasoning"] == {"effort": "medium"}
        assert body["max_output_tokens"] == 128000 and "temperature" not in body
        reloaded = OpenAIModelCatalog(cloud.config, tmp_path / "selection.json")
        assert reloaded.current_id == "gpt-6.1-terra" and reloaded.current_profile.max_output_tokens == 128000
        assert reloaded.current_profile.max_input_tokens == 922000
        service.select_cloud_model("gpt-6-luna")
        service.run("Synthetic third turn")
        assert [json.loads(request.content)["model"] for request in requests] == ["gpt-6-luna", "gpt-6.1-terra", "gpt-6-luna"]
        assert cloud.config.model_dump_json() == baseline
        with pytest.raises(ValueError):
            service.select_cloud_model("unknown-alias")
        assert cloud.active_model == "gpt-6-luna"
    finally:
        service.shutdown()
    assert client.is_closed()


def test_additional_profile_native_attachments_keep_bytes_and_counted_limits(monkeypatch, tmp_path, native_sdk):
    import base64
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.settings.images import ImageGenerationSettings
    from tests.test_attachment_processing import image_data
    from tests.test_cloud_attachment_input import inputs
    cloud, counts, bodies, _ = native_sdk()
    install_listing(monkeypatch, api_key="fake-never-live")
    assert cloud.model_discovery.refresh().wait(3)
    cloud.select_model("gpt-6.1-terra")
    assert cloud.supports_native_attachment_tools and cloud.supports_image_generation
    assert ImageGenerationSettings().tool(cloud.active_model)["type"] == "image_generation"
    service = ConversationService(cloud, ConversationStore(tmp_path / "chat.json"))
    try:
        data = image_data()
        ref = service.store.attachment_store.import_bytes(data, name="synthetic.png")
        assert service.run("Describe the supplied image.", attachments=[ref]) == "Done"
        assert bodies[-1]["model"] == "gpt-6.1-terra" and bodies[-1]["max_output_tokens"] == 128000
        assert counts[-1]["model"] == "gpt-6.1-terra" and counts[-1]["input"] == bodies[-1]["input"]
        encoded = inputs(bodies[-1], "input_image")[0]["image_url"].split(",", 1)[1]
        assert base64.b64decode(encoded) == data
    finally:
        service.shutdown()


def test_configuration_accepts_more_than_two_reviewed_profiles():
    profiles = (*config().profiles, OpenAIModelProfile(id="gpt-6.1-terra"),
                OpenAIModelProfile(id="gpt-6-astra", reasoning_effort="medium"))
    assert len(config(profiles=profiles).profiles) == 4


def test_catalog_missing_model_and_retired_preference_are_recoverable(monkeypatch, tmp_path):
    path = tmp_path / "choice.json"
    path.write_text(json.dumps({"schema_version": 1, "model": "retired-private-id"}))
    (tmp_path / "cloud_reasoning_selection_v1.json").write_text(json.dumps(
        {"schema_version": 1, "efforts": {"retired-private-id": "high"}}))
    discovery = make_discovery(monkeypatch, ())
    try:
        catalog = OpenAIModelCatalog(config(), path, discovery=discovery)
        assert catalog.current_id == "gpt-6-luna" and catalog.selection_notice
        assert json.loads(path.read_text())["model"] == "retired-private-id"
        assert discovery.refresh().wait(3)
        assert all(entry["listed"] is False for entry in catalog.view())
    finally:
        discovery.close()


def test_settings_and_composer_use_same_catalog_without_switching(monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow
    from tests.test_openai_selection import make_service
    app = QApplication.instance() or QApplication([])
    service, inference, cloud, _, requests = make_service(monkeypatch, tmp_path)
    image_models = ("gpt-image-2.6-flare", "gpt-image-2.6-sunburst")
    install_listing(monkeypatch, (*IDS, *image_models))
    cloud.catalog.discovery = cloud.model_discovery
    assert cloud.model_discovery.refresh().wait(3)
    window = MainWindow(service, "SYNTHETIC-HOST", inference=inference)
    try:
        window.show()
        window.settings_panel.show_section("Models")
        window.settings_panel.show()
        app.processEvents()
        panel = window.api_models_panel
        panel._render(force=True)
        assert panel.models.count() == len(IDS) + len(image_models)
        assert window.cloud_model_selector.count() == 4
        from PySide6.QtCore import Qt
        images = window.image_settings_page.choices["model"]
        assert str(images.itemData(images.findData("gpt-image-2.5-flare"), Qt.ItemDataRole.ToolTipRole)) == "Listed by this connection"
        assert str(images.itemData(images.findData("gpt-image-1-mini"), Qt.ItemDataRole.ToolTipRole)) == "Not listed by this connection"
        entries = {entry["id"]: entry for entry in cloud.catalog.view()}
        window.settings_panel.show_section("Image Generation")
        for model in image_models:
            assert entries[model]["role"] == "Image"
            assert entries[model]["support"] == "Image generation settings"
            index = images.findData(model)
            assert index >= 0
            assert images.itemData(index, Qt.ItemDataRole.ToolTipRole) == "Listed by this connection"
            images.setCurrentIndex(index)
            window.image_settings_page.save_button.click()
            assert cloud.image_settings.current.model == model
        images.setCurrentIndex(images.findData("gpt-image-2.5-flare"))
        window.image_settings_page.save_button.click()
        assert cloud.image_settings.current.model == "gpt-image-2.5-flare"
        window.settings_panel.show_section("Models")
        assert sum(str(window.composer_model_selector.itemData(i)).startswith("cloud:")
                   for i in range(window.composer_model_selector.count())) == 4
        panel.search.setText("FT:")
        assert panel.models.count() == 1 and "ft:private:example" in panel.models.item(0).text()
        assert cloud.active_model == "gpt-6-luna" and not requests
        cloud.set_api_key("")
        panel._render(force=True)
        assert panel.models.count() == 0  # Search cannot reveal the previous connection.
        panel.search.clear()
        assert panel.models.count() == 2  # Configured choices remain honest/offline.
        panel.revoke()
        assert not panel.timer.isActive() and panel.models.count() == 0
    finally:
        window.close()
        app.processEvents()


def test_refresh_exposes_reviewed_chat_and_keeps_live_in_voice_settings(monkeypatch, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from app.settings.model_capabilities import CHAT_CONTRACTS
    from app.state.storage import JsonStore
    from app.ui.main_window import MainWindow
    from tests.test_openai_selection import make_service

    app = QApplication.instance() or QApplication([])
    service, inference, cloud, _, requests = make_service(monkeypatch, tmp_path)
    install_listing(monkeypatch)
    cache = JsonStore(tmp_path / "inventory.json")
    cloud.model_discovery.close()
    cloud.model_discovery = ModelDiscovery(cloud.config.base_url, "test-key-never-live", cache_store=cache)
    cloud.catalog.discovery = cloud.model_discovery
    assert cloud.model_discovery.refresh().wait(3)
    window = MainWindow(service, "SYNTHETIC-HOST", inference=inference)
    try:
        available = tuple(CHAT_CONTRACTS) + ("gpt-live-1.1", "text-embedding-3-small", "gpt-image-2.6-flare")
        account = available + tuple(f"unknown-model-{i}" for i in range(99 - len(available)))
        install_listing(monkeypatch, account)
        panel = window.api_models_panel
        panel._refresh()
        assert cloud.model_discovery.refresh().wait(3)
        panel._poll()  # The panel can be hidden while the request completes.
        assert panel.models.count() == 99 and "99 API models listed" in panel.status.text()
        assert {entry["id"] for entry in cache.load()["data"]} == set(account)
        assert not panel.timer.isActive()
        settings_ids = {window.cloud_model_selector.itemData(i) for i in range(window.cloud_model_selector.count())}
        composer_ids = {window.composer_model_selector.itemData(i) for i in range(window.composer_model_selector.count())}
        assert settings_ids == CHAT_CONTRACTS.keys()
        assert {f"cloud:{model_id}" for model_id in settings_ids} <= composer_ids
        index = window.voice_settings_page.model.findData("gpt-live-1.1")
        assert index >= 0 and window.cloud_model_selector.findData("gpt-live-1.1") < 0
        live_row = next(panel.models.item(i) for i in range(panel.models.count())
                        if panel.models.item(i).data(Qt.ItemDataRole.UserRole) == "gpt-live-1.1")
        assert live_row.text() == live_row.toolTip() == "gpt-live-1.1 · Audio · Voice settings · Listed"
        unknown_row = next(panel.models.item(i) for i in range(panel.models.count())
                           if panel.models.item(i).data(Qt.ItemDataRole.UserRole) == "unknown-model-0")
        assert unknown_row.text() == unknown_row.toolTip() == "unknown-model-0 · Unknown · Compatibility unknown · Listed"
        window.voice_settings_page.model.setCurrentIndex(index)
        assert service.voice_settings.current.model == "gpt-live-1.1"
        assert cloud.active_model == "gpt-6-luna" and not requests
    finally:
        window.close()
        app.processEvents()


def test_listed_legacy_chat_omits_reasoning_and_keeps_selected_wire_limit(monkeypatch, tmp_path):
    payload = response(service_tier="default")
    cloud, client, requests, _ = engine_with_transport(monkeypatch, payload)
    install_listing(monkeypatch, ("gpt-6-luna", "gpt-4.1-mini-2025-04-14"))
    cloud.catalog = OpenAIModelCatalog(cloud.config, tmp_path / "selection.json", discovery=cloud.model_discovery)
    try:
        assert cloud.model_discovery.refresh().wait(3)
        cloud.respond([{"role": "user", "content": "Fixture turn."}])
        cloud.select_model("gpt-4.1-mini-2025-04-14")
        profile = cloud.catalog.current_profile
        assert profile.effective_context_length == 1_047_576 and profile.max_input_tokens == 1_014_808
        payload["model"] = profile.id
        cloud.respond([{"role": "user", "content": "Fixture turn."}])
        assert cloud.last_request_metrics.echoed_model == profile.id
        assert cloud.last_request_metrics.pricing_revision == cloud._pricing.active.revision
        payload["model"] = "gpt-6-rosalind"  # Published price, but outside the chat metrics allowlist.
        cloud.select_model("gpt-6-luna")
        cloud.respond([{"role": "user", "content": "Fixture turn."}])
        assert cloud.last_request_metrics.pricing_revision is None
        before, middle, after = (json.loads(request.content) for request in requests)
        assert before["model"] == after["model"] == "gpt-6-luna"
        assert before["reasoning"] == after["reasoning"] == {"effort": "none"}
        assert middle["model"] == "gpt-4.1-mini-2025-04-14" and middle["max_output_tokens"] == 32_768
        assert "reasoning" not in middle and "include" not in middle
    finally:
        cloud.close()
    assert client.is_closed()
