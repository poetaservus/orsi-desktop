# Privacy, network access, and deletion

## What leaves the computer

Cloud mode sends the current input and selected conversation context to the selected
provider. Requests can also include file and image attachments, tool results, and
inspection screenshots. A native attachment may be sent for token counting before it
is sent for generation. GPT Transcribe uploads a recording when that transcription
mode is selected. Opening the Models page can look up your account's model inventory.

The OpenAI HTTP connector uses the selected credential and the official API origin.
It ignores environment proxies and custom certificate paths, sends an app-controlled
header set, and refuses redirects. The optional SDK Responses WebSocket currently uses
the HTTP fallback. The API receives a cache correlation key for generation requests.
O.R.S.I. sends the Responses request with storage disabled. Provider retention depends
on the provider and account configuration.

Switching to Cloud opens a separate conversation. Switching to Local can keep an
unsent draft in an empty conversation. Changing between Local and Cloud in a
populated conversation separates its context.

Changing the working folder opens a separate chat by default. Turn on
**Keep chat when changing folders** in General settings to keep the transcript
visible and start fresh model context for the new folder.

To recall earlier workspace text, ask directly and name the topic. For example,
“What did we decide about caching in the previous workspace?” O.R.S.I. searches
earlier messages locally. A unique match can supply one earlier exchange for the
requested reply. In Cloud mode, that text goes to the selected provider under
the conversation’s existing recipient settings. The visible reply becomes part
of the current workspace’s conversation history.

To reuse an earlier file or image, explicitly attach a reviewed copy. To send
historical material to a new recipient, start a new chat and attach the sources
you want that recipient to process.

Replacing the Cloud credential requires that fresh submission even when the provider
and endpoint stay the same. To use only the text and files you are about to send,
attach the selected files and start the request with `/sources`. This applies to
one operation. Ordinary follow-ups can continue to use eligible chat history.

With Tool execution approval enabled, O.R.S.I. shows the exact search query and
recipient or the page's HTTPS URL before sending. With that setting off,
O.R.S.I. automatically authorizes requests allowed by policy. Each authorization
covers one exact request. A redirect to a new recipient requires a separate
request. Clicking a link opens the default browser with its own privacy rules.
Skill imports, online package installation, and website deployment make separate
requests when invoked.

Live voice receives speech while connected, delegated task status, and screened worker
progress commentary. Requests such as “keep the findings in chat” limit automatic Live
updates for that task to app-provided status. A direction such as “for this conversation,
keep all findings in chat” applies to work in that chat, including after a Live reconnect.
A worker’s detailed answer stays in chat until you separately approve sending an exact
excerpt for Live readback. GPT Transcribe is a separate audio destination and can upload
a released recording even while the chat model is Local.

[Customer confidentiality architecture](security-architecture.md) describes Restricted
Local launch, workspace controls and execution boundaries.

File tools exclude common credential stores and protected profiles. Cloud text and
tool results are checked for recognizable credentials. Decoded text attachments are
also checked against the selected key before encoding. The cloud reader checks
complete text files, skill references, and history snapshots before returning pages
or search snippets. Cloud file reads screen up to 8 MiB per file. Larger files
can be read in Local mode. Earlier cloud recall pages are refreshed from the
underlying history when needed.
Credential checks recognize common formats and structured assignments. Unrecognized
secrets and secrets in images or binary documents may still be sent.

Cloud tool results replace newly disclosed filesystem paths with local references
and mask recognizable paths in free-form output. Paths already supplied in tool
arguments can appear in the corresponding result. File text, search snippets,
and skill reference text retain their literal contents, including paths written
into that content. Initial Cloud prompts use home-relative folder names for
automatic filesystem guidance. A folder explicitly selected for project work
still supplies that working directory. The projection cannot reliably identify
paths embedded in arbitrary encodings, images, or other opaque data.
Local history keeps the original receipts.

Use Local mode or a redacted copy for private material. An approved project or shell
command runs with your account's filesystem and network permissions. Its environment
is minimized and package tools get a temporary home, but it is still executable code.

## What deletion covers

Select an archived conversation in Personal Profile to remove the archive, its saved
agent runs, and unshared attachments from the active encrypted profile. Open another
conversation first if the one you want to remove is active. A separate confirmation
can remove all current managed backups, including those of unrelated records. If you
keep those backups, they can restore earlier versions of deleted conversations.
New Chat archives the current conversation with its run links. An explicit
non-archiving reset removes unarchived runs from the active encrypted profile
with the conversation. Unlinked records left by earlier resets cannot be identified
from an archive alone.

Deleting records leaves shared assets, independent backups, exports, original files,
and copies already sent to other services. Whole-profile deletion also covers the
profile copies registered with O.R.S.I. Filesystem deletion does not guarantee physical
erasure. If some files are still held open, the app reports that cleanup is pending.

New inspection screenshots travel in memory for the live turn. Recovery checkpoints
omit the pixels. Saved tool receipts can include checks, image digests, and opaque
references. Older app versions wrote PNGs under application
state in the verification folder. Those older files and any pre-existing plaintext
logs are outside conversation deletion.
