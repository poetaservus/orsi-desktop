# Getting started

The public bootstrap targets Windows 11 x64 with Windows PowerShell 5.1 and the Windows copies of `curl.exe` and `tar.exe`. Use a writable local folder. A standard Windows account is sufficient for the intended setup. Keep different installations and profiles in separate locations. The first setup requires internet access.

## Start O.R.S.I.

Clone `https://github.com/poetaservus/orsi-desktop.git` or extract the source ZIP, then double-click `ORSI.cmd`. The launcher prepares the portable CPython 3.12 runtime and dependencies and then opens the existing profile screen. The installed runtime includes MinGit for agent Git operations. A Git client is only needed in advance if you choose to clone the source. The launcher scopes PowerShell execution policy to its installer process. An enforced organizational policy can still block it.

Allow 2 GiB of free space for downloads, temporary staging, and the cloud runtime. The first setup or a repair needs HTTPS access to GitHub Releases, PyPI, and the Playwright browser CDN, including their download hosts. Browser preview inspection uses the application-local Chromium shell installed by the launcher. A valid runtime can be reused offline. Online provider, web search, and Live voice features still require network access.

## Troubleshoot setup

- **Download failed.** Check the connection to GitHub and PyPI. Reopen `ORSI.cmd` to retry.
- **Extraction or install failed.** Check drive space and write access. Use a shorter local folder if Windows reports an overly long path.
- **Repair could not publish the runtime.** Close the O.R.S.I. window from this folder, then retry.
- **PowerShell is blocked by organizational policy.** Ask your administrator about running the reviewed local installer.

Review `runtime/.bootstrap/install.log` for the failed operation and native exit code. Review local paths and other diagnostic details before sharing an excerpt. For a terminal-only check, `ORSI.cmd --verify-bootstrap` runs the same installer without opening the desktop.

## Configure a profile and provider

Create a fresh profile from the profile screen and choose encryption for saved personal data. For cloud use, select Cloud in the chat interface and configure OpenAI in the API settings with a key from your own provider account. Keep the key session-only or explicitly save it in an encrypted profile. The named environment variable OPENAI_API_KEY is supported by the cloud backend where environment credential lookup is enabled. Avoid putting a credential in versioned configuration, shell commands shared in reports, or issue text.

The shipped config declares local as the initial mode and does not fall back automatically to a local model for cloud errors. Choose Cloud before sending with a cloud-only runtime. For local inference, choose an installed model in Settings. A missing key or model requires setup before inference can run.

## Optional runtimes

For CPU or CUDA inference, close the app and run the reviewed builder from the source checkout. Replace `cpu` with `cuda` for a compatible NVIDIA GPU and driver. Allow 8 GiB of free space for CUDA setup and obtain compatible GGUF weights separately. Offline speech model weights also ship separately. [Push-to-talk and Vosk setup](offline-voice.md).

    powershell -NoProfile -ExecutionPolicy Bypass -File .\packaging\build-portable-runtime.ps1 -Backend cpu

## Deploy a portable node

Deployment prepares portable project Python and virtualenv on demand and reuses the app’s bundled Git. If bundled Git is missing, deployment downloads the pinned MinGit release. The first export may need internet access to NuGet, PyPI, or GitHub.

In **Settings → Personal profile**, select **Deploy portable node…** and choose a new destination folder. Choose a fresh node for an empty profile, or explicitly select the current profile to bring its data with you. Launch `ORSI.cmd` from the exported folder. A prepared node includes its application runtime and can start offline. Cloud inference still needs network access and provider credentials.

## Store and move data

The portable launcher resolves application configuration, models, state and runtime relative to its own checkout. A portable profile uses profiles/ within the installation. Windows-local profiles are stored under the Windows local application data directory. Keep a separate profile for separate work. Close the app before moving the folder. Store a copy of recovery material independently and keep your own backups. [Privacy and deletion](privacy.md).

Vault key rotation retains the previous encrypted profile. Recovery was tested by terminating the O.R.S.I. process before and after the active profile switched. Durability during sudden physical power loss remains unverified.

New encrypted profiles use Argon2id with 256 MiB of memory and three passes. Older profiles use the parameters recorded in their headers. In **Settings → Personal profile → Security**, **Upgrade password derivation** uses your current password to rewrap the existing data keys. Previously copied headers can still unlock those data keys with their matching credentials. **Rotate vault keys** creates fresh data keys.

The new Argon2id default was benchmarked on one Windows host. Performance on low-memory hardware remains unverified. Upgrade recovery was tested by terminating the O.R.S.I. process before and after header replacement. Durability during sudden physical power loss remains unverified.

To restore an encrypted backup, use the password or recovery key that belonged to that backup and choose a different password for the restored profile. O.R.S.I. creates fresh encryption keys, applies the current Argon2id defaults, and verifies the copy before selecting it. The original backup keeps its original credentials and protection. Set up a new recovery key from the restored profile's Security settings if you want recovery enabled there.

Stopping the O.R.S.I. process abruptly during restore can leave an inactive encrypted staging directory at the chosen destination. Process termination was tested before and after the profile switch. Restore durability during sudden physical power loss remains unverified.

To start without the app's cloud connectors or general execution, set ORSI_RESTRICTED_LOCAL=1 in the launch environment for that session. Local inference needs the optional model runtime. Exact permissions and operating-system boundaries are described in [security architecture](security-architecture.md).

## Develop

The [contributing guide](../CONTRIBUTING.md) describes the focused offline test selection. Review commands before enabling shell tools or running project code supplied by others.

Both archive-audit cases of `test_delete_archive_cascades_run_nodes_and_handles_managed_backup_choice` reproduced on baseline `8514f65`, with the managed backup kept and with it discarded. Both fail before restoration because the expected run audit record is unavailable. The restore changes leave these failures open. [Archive-audit test](../tests/test_privacy_security.py#L572)
