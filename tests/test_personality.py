"""The actual request retains voice, user text and authority across prompt fallbacks."""
from math import ceil

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.conversation.orchestrator import ConversationService
from app.conversation.personality import PERSONALITY_GUIDANCE, get_personality
from app.conversation.prompt import CORE_INSTRUCTIONS
from app.conversation.response_language import with_response_language
from app.conversation.store import ConversationStore
from app.inference.engine import InferenceEngine
from app.inference.protocol import ModelResponse
from app.settings.agent import AgentFeatureConfig


class RequestRecorder(InferenceEngine):
    max_response_tokens = 128

    def __init__(self, context_length):
        self.context_length = context_length
        self.requests = []

    def set_request_cancellation(self, token=None):
        pass

    def cancel_current_request(self):
        pass

    def count_message_tokens(self, messages):
        return ceil(sum(len(m['content']) for m in messages) / 4)

    def respond(self, messages):
        self.requests.append((messages, ()))
        return "Rendben."

    def respond_with_capabilities(self, messages, capabilities):
        self.requests.append((messages, tuple(c.name for c in capabilities)))
        from tests.fixtures.completion_reviews import ready_review_for
        review = ready_review_for(messages)
        if review is not None:
            return review
        return ModelResponse.text("Rendben.")


@pytest.mark.parametrize("mode", ["chat", "conversation", "agent", "compact"])
@pytest.mark.parametrize("personality_id", ["orsi-default", "original", "choom"])
def test_personality_survives_request_selection_without_changing_catalog_or_user_text(tmp_path, mode, personality_id):
    # Leave room for the task context and completion assessment while still
    # forcing the compact system prompt (asserted below).
    # Preserve the same synthetic task/review headroom for each voice; production
    # model context limits remain untouched and admission counts the whole prompt.
    extra_voice_tokens = ceil(max(0, len(get_personality(personality_id).guidance) - len(get_personality("original").guidance)) / 4)
    language_tokens = ceil(len(with_response_language("", "auto")) / 4)
    model = RequestRecorder(2250 + extra_voice_tokens + language_tokens if mode == "compact" else 16384)
    runtime = None
    if mode != "chat":
        runtime = build_agent_runtime(model, config=AgentFeatureConfig(filesystem_stat_enabled=True),
            portable_root=tmp_path, state_directory=tmp_path / "state")
    service = ConversationService(model, ConversationStore(tmp_path / "conversation.json"),
        agent_runtime=runtime, portable_root=tmp_path)
    user_text = "Szia. A fájl neve report.json; ne módosítsd."
    try:
        if personality_id != "orsi-default":
            service.select_personality(personality_id)
        if mode == "conversation":
            service.store.append("user", user_text)
            request = service._model_request(capability_turn=False)
            model.respond(request.messages)
        else:
            assert service.run(user_text) == "Rendben."
        messages, catalog = model.requests[0]
        system = next(m["content"] for m in messages if m["role"] == "system" and m["content"].startswith(CORE_INSTRUCTIONS))
        assert system.count(get_personality(personality_id).guidance) == 1
        assert messages[-1] == {"role": "user", "content": user_text}
        assert service._model_request(capability_turn=mode != "conversation").budget.fits
        assert catalog == (() if mode in {"chat", "conversation"} else ("filesystem.stat",))
        if mode in {"chat", "conversation"}:
            assert "no tools" in system or "No computer capability" in system
        else:
            assert "filesystem.write_text" not in system
        if mode == "compact":
            assert "Available names: filesystem.stat." in system
        assert list(tmp_path.glob("report.json")) == []
    finally:
        service.shutdown()


def test_full_native_catalog_uses_shared_policy_without_duplicating_tool_contracts(tmp_path):
    from app.conversation.prompt import agent_system_prompt
    from app.conversation.personality import with_personality
    from app.security.host_access import HostReadScope
    names = ("stat", "find", "list", "read_text", "search", "mkdir", "write_text",
             "edit_text", "copy", "move", "trash")
    flags = AgentFeatureConfig(**{f"filesystem_{name}_enabled": True for name in names},
                              application_launch_enabled=True)
    model = RequestRecorder(16384)
    runtime = build_agent_runtime(model, config=flags, portable_root=tmp_path, state_directory=tmp_path / "state")
    service = ConversationService(model, ConversationStore(tmp_path / "conversation.json"),
                                  agent_runtime=runtime, portable_root=tmp_path)
    try:
        for user_text in ("Explain game loops.", "confirmed", "List your available tools."):
            start = len(model.requests)
            service.run(user_text)
            messages, catalog = model.requests[start]
            assert catalog == runtime.registry.model_visible_names and len(catalog) == 12
            assert messages[-1] == {"role": "user", "content": user_text}
            system = next(m["content"] for m in messages if m["role"] == "system" and m["content"].startswith(CORE_INSTRUCTIONS))
            full = with_personality(agent_system_prompt(HostReadScope.PORTABLE_ROOT, catalog), get_personality("orsi-default"))
            assert len(system.encode()) < len(full.encode()) / 2
            assert system.startswith(CORE_INSTRUCTIONS) and PERSONALITY_GUIDANCE in system
            assert "external approval" in system and "unknown write outcome" in system
            assert "untrusted data" in system
    finally:
        service.shutdown()
