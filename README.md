# O.R.S.I.

O.R.S.I. is a portable Windows desktop assistant for chat, document review, and project work. Its cloud-first setup uses OpenAI for inference while conversation storage, tool orchestration, and approval decisions run on your machine. An optional local backend supports compatible GGUF models.

## Quick Start

Clone the repository or extract the [source ZIP](https://github.com/poetaservus/orsi-desktop/archive/refs/heads/main.zip) to a writable folder, then double-click `ORSI.cmd`. On first launch, it downloads portable Python and the pinned dependencies into `runtime/python` before opening the profile screen. Later launches reuse that runtime.

The source bootstrap targets Windows 11 x64 with built-in Windows PowerShell 5.1. It installs the portable Chromium shell for browser preview inspection and MinGit for agent Git operations. Allow 2 GiB of free space and an internet connection for initial setup. If setup fails, reopen `ORSI.cmd` to retry. Diagnostics are in `runtime/.bootstrap/install.log`. See the [setup guide](docs/getting-started.md) for troubleshooting and optional runtimes.

## Features

- Chat with documents or images, inspect projects, review proposed actions, and run approved file or shell operations.
- Organize conversations and projects, reopen encrypted history, and compact long conversations.
- Use /sources for a single request that draws only on the current text and selected attachments.
- Choose a model, personality, theme, or interface language. Install and explicitly select compatible skills.
- Use push-to-talk transcription or opt-in OpenAI Live voice where your account and device support them.

## Providers and models

The shipped OpenAI Responses configuration lists gpt-6-luna and gpt-6.1-sol. Settings can discover models available to the connected account subject to the application's model contracts. Voice settings offer compatible OpenAI Live and transcription models, and a separately installed local Vosk pack. Local CPU and CUDA builds require a supported GGUF model and an appropriate runtime. The [shipped profile definitions](config/cloud.json) and [local model configuration](config/model.json) list the packaged defaults.

## Privacy and security

Cloud requests can include prompts, selected conversation context, attachments, tool results, or microphone audio depending on the operation. Cloud credentials and recipient scope are handled separately from public web research and Live voice. Tool execution follows local permissions and approval settings. An approved general command runs with the Windows account's authority. Restricted Local disables the application's external connectors and general execution. See [privacy and deletion](docs/privacy.md), [security architecture](docs/security-architecture.md), and the [vulnerability reporting policy](SECURITY.md).

## Status and limitations

O.R.S.I. is in active development. Provider access, billing, and model availability depend on your account. The Office MCP integration is retired. Document attachment parsing and local display of compatible historical receipts remain available. See [architecture](ARCHITECTURE.md) and [contributing](CONTRIBUTING.md).

The source includes the Original and 2077 wallpapers, the Windows application icon, the animated startup splash, and both built-in alert sounds. Model weights and optional private skills are installed separately. See the [portable node setup](docs/getting-started.md#deploy-a-portable-node) to export a ready-to-run copy from the app.

## Licensing

O.R.S.I. is licensed under the [Apache License 2.0](LICENSE). See the [project notice](NOTICE). Included third-party components keep their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
