"""The deliberately small, text-only O.R.S.I conversation stack."""

def __getattr__(name):
    # Context/persistence contracts are also used by the shared runtime. Import
    # the UI-facing service only when requested, avoiding a runtime/store cycle.
    if name == "ConversationService":
        from app.conversation.orchestrator import ConversationService
        return ConversationService
    if name == "ConversationStore":
        from app.conversation.store import ConversationStore
        return ConversationStore
    raise AttributeError(name)

__all__ = ["ConversationService", "ConversationStore"]
