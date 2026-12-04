# Architecture

- app/main.py and app/startup.py initialize the Windows Qt application, choose the installation root, and compose the selected model backend and conversation runtime. The launcher and portable packaging scripts keep app dependencies under the installation directory.
- app/conversation/ owns conversation state, attachments, history, source selection, and context compaction. A cloud connection and project folder are part of the authority used to decide which sources can be reused. /sources scopes one request to its submitted text and selected attachments.
- app/orchestration/ and app/task_engine/ track work, tool results, recovery, and completion evidence. app/capabilities/ registers the available operations. app/execution/ and app/security/ enforce prepared-operation approvals and access policy on the host side of the model boundary.
- app/inference/ contains OpenAI Responses and optional local GGUF adapters. Model definitions and settings are versioned in config/. Connected models and provider requests depend on the account and selected mode.
- app/vault/ manages profile creation, encrypted storage, credentials, history, and backups. app/portable/ manages installation identity and development tooling. Runtime state and personal data are created locally.
- app/ui/ provides the Qt desktop, themes, model and personality controls, and approval prompts. app/voice/ handles press-to-talk, audio and opt-in Live sessions. app/runtime/skills/ handles explicit selection and import of compatible instruction packages.

The app can read supported Office file formats as attachments using general parsers. The retired Office MCP implementation and registrations are absent. Compatibility readers can still display historical Office receipts locally and omit retired arguments and results from provider history. [Security architecture](docs/security-architecture.md).
