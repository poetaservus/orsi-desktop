# Customer confidentiality architecture

O.R.S.I. uses the active conversation as the application boundary for customer context. A selected working directory confines structured file operations to the workspace and remains subject to the configured host-read policy. Cloud chat, public research and Live voice are separate recipients.

## Conversation and workspace

Selecting a different working folder opens a separate conversation and archives any populated conversation. Switching to Cloud also separates conversation history and drafts. Switching to Local
can retain the unsent draft of an empty conversation, with no new external processing. Open an archive to view it or continue under its saved recipient. Older archives with unknown recipient provenance can be viewed and continued locally. To process a historical source in Cloud, start a new chat and explicitly attach a reviewed copy.

The saved processing scope binds Local or the configured Cloud provider, endpoint, available organization and project routing, and an opaque credential identity. An encrypted saved credential uses its vault record version. A session-only credential uses an activation identifier that lasts for that backend connection. Changing models within an authorized connection preserves conversation continuity. Replacing a credential requires a new chat and a fresh submission of reviewed sources. Historical messages and attachments stay available in the original archive. Older Cloud archives with endpoint-only authorization also require a fresh submission. Session-only Cloud archives require fresh submission after their activation ends. Use distinct encrypted profiles when accounts or customers require independent data stores.

To limit a single operation, attach only the intended files and start the request with `/sources`. With an empty attachment tray, it uses only the current request. An unambiguous instruction such as “Use only the new customer file” can select the one current attachment. Recognized ambiguous source restrictions pause locally and ask for an explicit selection. The operation uses the selected attachment IDs and current request before counting and generation. It excludes prior conversation, derived summaries, worker results, previous voice dialogue, implicit images and ambient skills or tools. Explicit image generation can use the selected images. Later ordinary follow-ups can again use the conversation's eligible retained context. Use a separate workspace and conversation when the separation must continue beyond one operation.

Queued work captures the current recipient. Provider transports recheck it at dispatch, including attachment counts and HTTP retries. Responses credential replacement drains the previous runner, and stale worker calls lose dispatch authority. The connection identity does not independently verify who owns a provider key, and a replacement can require resubmission even within the same project. Requests already dispatched remain subject to the recipient's handling.

New attachment snapshots include their owning conversation. The composer captures that identity when the user selects a file, including for the first send in a new chat or while viewing an archive. Disk and encrypted stores both verify metadata and bytes before use. An attachment from another conversation requires an explicit reviewed copy. The image viewer makes a new snapshot when the user selects an image for a reply in another chat. Old stored references remain readable. Workspace path checks apply to structured host reads, protected paths and prepared operations, including both sides of copy and move. A missing or redirected workspace refuses further use until a valid workspace is selected.

## External requests

- Cloud chat can receive the current text, attached material and eligible context already bound to its selected recipient. OpenAI attachment and exact count requests may include full file bytes and display filenames. Response generation requests set storage off. Provider account policy governs independent retention.
- Web search sends the query to DuckDuckGo. A public page read requests the validated HTTPS URL. With Tool execution approval on, the card shows the exact query or URL before sending. With it off, permitted requests are authorized automatically. Each authorization covers one exact request. Redirect destinations need a separate request, and destination and credential checks apply in both modes.
- A Live session sends microphone audio after it connects and can remain active while minimized. Delegated workers send the request to the selected chat model. Live receives task status and worker progress commentary. The app screens commentary for recognizable credentials and projects local paths before sending it. Use the task menu to send an excerpt for spoken readback. Tool execution approval controls whether the menu action opens a review first. Each send is bound to the exact excerpt and current connection.
- GPT Transcribe is an independent Cloud speech destination, including while the chat model is Local. Vosk handles speech locally when installed. Use the speech settings to check that selection.

## Restricted Local launch

Set `ORSI_RESTRICTED_LOCAL=1` in the launch environment to prevent the app from enabling Cloud clients, web tools, cloud speech, online skill imports, website deployment, browser inspection, external tool launches, and shell execution. The restriction takes precedence over saved preferences. Local parsing, installed offline speech and local inference can still be used where the requisite model and runtime are installed. The owned llama-server uses numeric IPv4 loopback with redirects and proxies disabled.

This is application-level control. Windows, native dependencies, network-mounted paths and separately launched processes have their own controls. A complete offline deployment requires independently enforced and observed workstation egress restrictions. No offline claim follows from the Local chat selector alone.

## Execution and storage

The executor binds each approval to the exact prepared operation, consumes it once and checks active restrictions before invocation. The tool host uses the General Tool execution approval setting to choose between interactive review and automatic authorization for requests the permission policy marks for approval. Enabled general commands and applications run with the Windows account’s authority.

The following launch settings also apply to Cloud chat. The individual tool flags in `config/agent.json` still govern availability.

| Setting | Effect when set to `0` |
| --- | --- |
| `ORSI_ENABLE_GENERAL_EXECUTION` | Disable general execute and system capabilities, including shell, project verification, project inspection and external application launches. |
| `ORSI_ENABLE_SHELL_RUN` | Disable shell execution while leaving independently enabled project operations available. |
| `ORSI_ENABLE_DEPLOYMENT` | Disable the website deployment integration. |
| `ORSI_ENABLE_FULL_LOCAL_READ` | Disable broad local reads. The existing portable root and selected workspace restrictions still apply. |
| `ORSI_ENABLE_FULL_LOCAL_WRITE` | Limit structured writes and both endpoints of copy and move to the node's writable workspace. |
| `ORSI_ENABLE_WEB_SEARCH` | Disable web research. |

An active history deletion, a managed backup deletion and an outside-profile export have separate lifetimes. A retained backup can restore deleted records. Generated artifacts can carry hidden source metadata, especially for preserving exports. Review files before sharing them. App diagnostics are designed to retain bounded technical fields. OS crash reporting, clipboard history and independent system backups are managed separately.

See [privacy, network access, and deletion](privacy.md) for provider requests and profile deletion.

