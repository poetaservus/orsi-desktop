# Third-party notices

## Offline speech recognition

[Vosk](https://github.com/alphacep/vosk-api/blob/master/COPYING) and the
[US English pack](https://alphacephei.com/vosk/models) are Apache-2.0.
The pinned Windows wheel supplies Vosk and its GCC, C++ and pthread runtime DLLs.
See the [speech setup guide](docs/offline-voice.md) for package versions and paths.

## Public desktop Python

The source installer downloads the CPython 3.12.16 Windows x64
[Python Build Standalone distribution](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124)
from Astral. The bootstrap pins the release asset's SHA-256 and retains
its bundled PSF license and notices. PyPI artifacts are pinned by SHA-256 in
the public installer locks. Distributions retain their included license files.

## Portable development Python

Project environments use the official CPython 3.12.10 x64
[NuGet distribution](https://www.nuget.org/packages/python/3.12.10), separate
from the GUI's runtime. Its PSF license, full standard library,
venv support and bundled ensurepip wheel are retained under
`runtime/development-tools/python`. The archive's SHA-256 is pinned by
`app/portable/developer_python.py`; no host Python installation is copied.

The managed project workflow also bundles virtualenv 20.31.2 (MIT),
distlib 0.3.9 (PSF-2.0), filelock 3.18.0 (Unlicense), and platformdirs
4.3.8 (MIT). Their PyPI wheel hashes are pinned in `packaging/virtualenv.lock`.
Deployment retains the installed distributions' license files and virtualenv's
embedded seed wheels under `runtime/development-tools/virtualenv`.

## Portable Git

The Windows runtime uses the official x64 MinGit asset from
[Git for Windows 2.56.1.windows.2](https://github.com/git-for-windows/git/releases/tag/v2.56.1.windows.2).
The bootstrap verifies the SHA-256 pinned in `packaging/public-git.lock.json`
and retains the distribution, including its `LICENSE.txt` and dependency notices.
The [source for this release](https://github.com/git-for-windows/git/tree/v2.56.1.windows.2)
is available from Git for Windows.

## Portable public-web tools

Web search uses [DDGS 9.16.1](https://github.com/deedy5/ddgs) (MIT), with only
its DuckDuckGo payload/parser adapter enabled. Page extraction uses
[Trafilatura 2.3.1](https://github.com/adbar/trafilatura) (Apache-2.0).
The complete pinned dependency list is in `requirements-web.txt`; wheel hashes
used for this qualification are in `packaging/web-search-wheels.sha256`.
Portable runtime exports retain dependency distributions, data and license files.
Search providers and retrieved website content retain their own terms and rights.

The PRIMP 2.0.1 Windows wheel omits its license file. Its upstream license from
<https://github.com/deedy5/primp/blob/main/LICENSE> is included here:

```text
MIT License

Copyright (c) 2024 deedy5

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## T3 Code task lifecycle adaptation

The replacement in `app/orchestration/` adapts lifecycle and identity design from
[T3 Code](https://github.com/pingdotgg/t3code), tag `v0.1.2`, commit
`044f07257c9684ae4543bd1e1ebf9c394e9e3830` (MIT, T3 Tools Inc.).

Reviewed upstream sources at that commit:

- `docs/orchestration-v2/README.md`
- `docs/orchestration-v2/entity-ids-and-correlation.md`
- `apps/server/src/orchestration-v2/CommandReceiptStore.ts`
- `apps/server/src/orchestration-v2/RunExecutionService.ts`
- `apps/server/src/orchestration-v2/RunFinalizationService.ts`

This is a Python adaptation for O.R.S.I's existing desktop, model API and exact
approval/tool interfaces. It does not embed or execute T3's TypeScript server,
Effect services, provider CLI adapters, database schema, or full event graph.
The adapted boundaries are scoped command receipts, separate application-owned
run/tool identities, root-only completion after child tool settlement, and
cancellable provider work. O.R.S.I's JSON/encrypted storage, Windows file lease,
provider protocol adapter, and tool executor are application-specific.
The earlier OpenCode notices below still apply to retained provider adapters;
the old agent/task execution loops were removed.

```text
MIT License

Copyright (c) 2026 T3 Tools Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Portable MCP and Windows runtime

The application-local runtime includes the official
[MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) 2.3.0 and
`mcp-types` 2.3.0 under the MIT license, and
[pywin32](https://github.com/mhammond/pywin32) 312 with its bundled license notices.
Reviewed runtime additions and their exact versions are in `requirements-mcp.txt`.
[Pillow](https://github.com/python-pillow/Pillow) 12.3.0 includes its HPND/PIL notices.
Complete installed distribution license files remain under
`runtime/python/Lib/site-packages/`, including each package's `.dist-info/licenses/`
and pywin32 component notices. Preserve these files when deploying portable nodes.
`tools/verify_mcp_runtime.py` verifies pins, application-local native imports and
the presence of bundled license metadata. No library source is vendored in `app/`.

## Selectable interface fonts

Lora, Merriweather, Outfit, Nunito, DM Sans and Montserrat are bundled unchanged
from the official [Google Fonts repository](https://github.com/google/fonts/tree/67bc647ce1910e92f461bcc82aae30f21d21a9cc/ofl).
Their full SIL Open Font License notices, pinned source URLs and SHA-256 hashes
are included under `app/ui/assets/fonts/`. Preserve the adjacent `OFL-*.txt`
licenses when distributing the portable app. These fonts load from local assets
without installation or network access.

## Conformist theme: DM Sans and Lucide

Conformist bundles the unmodified DM Sans variable font from the official
[Google Fonts repository](https://github.com/google/fonts/tree/5b35b7208dd4100571326fdf37f030b32a524232/ofl/dmsans),
under the SIL Open Font License 1.1. Its complete copyright notice and license are
in `app/ui/assets/themes/conformist/fonts/OFL-DM-Sans.txt`.

Its outline icons are adapted from
[Lucide](https://github.com/lucide-icons/lucide/tree/dab294f313897bacaa968b725b3259fa37c17bd1/icons),
with fixed stroke colors and a flat accent background on Send. The complete
ISC and applicable Feather MIT notices are in
`app/ui/assets/themes/conformist/icons/LICENSE-Lucide.txt`. Both license files
travel with exported/imported themes. Pinned source URLs and asset hashes are
recorded in the theme folder's `SOURCES.md`.

## 2077 theme: Saira

2077 includes an unchanged copy of the application's existing Saira font,
Copyright 2020 The Saira Project Authors (https://github.com/Omnibus-Type/Saira),
under SIL Open Font License 1.1. Its complete notice is bundled at
`app/ui/assets/themes/2077/fonts/OFL-Saira.txt` and travels with theme exports.
Source and hash information are recorded in `app/ui/assets/themes/2077/SOURCES.md`.

## An Idea theme: Outfit, Newsreader and Red Hat Mono

An Idea bundles unchanged variable fonts from the official
[Google Fonts repository](https://github.com/google/fonts/tree/29b4ec6df2522a8aee279414b78a07910b065874/ofl):
Outfit (Copyright 2021 The Outfit Project Authors), Newsreader (Copyright 2020
The Newsreader Project Authors), and Red Hat Mono (Copyright 2024 The Red Hat
Project Authors). Each uses SIL Open Font License 1.1. Complete notices are
included in `app/ui/assets/themes/an-idea/fonts/OFL-*.txt` and travel with theme
exports. Pinned download URLs and SHA-256 hashes are in that theme's `SOURCES.md`.
The gold Send icon, graphite control checkmark, archive-paper layers and
pre-softened composer shadow are original project artwork.

## Offline language hints

The portable runtime installs langid 1.1.6 (BSD license), by Marco Lui and
Timothy Baldwin, from [langid.py](https://github.com/saffsd/langid.py).
It performs local statistical language identification; it does not translate
messages or contact a service. Its wheel omits the upstream license file;
redistribution preserves the complete upstream notice below and NumPy's
installed distribution/licenses.
No library source or training data was copied into application source files.

```text
langid.py -
Language Identifier by Marco Lui April 2011

Based on research by Marco Lui and Tim Baldwin.

Copyright 2011 Marco Lui <saffsd@gmail.com>. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice, this list of
      conditions and the following disclaimer.
   2. Redistributions in binary form must reproduce the above copyright notice, this list
      of conditions and the following disclaimer in the documentation and/or other materials
      provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDER ``AS IS'' AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
The views and conclusions contained in the software and documentation are those of the
authors and should not be interpreted as representing official policies, either expressed
or implied, of the copyright holder.
```

## Attachment document parsers

The portable runtime installs pypdf 6.19.0 (BSD-3-Clause) and defusedxml 0.7.1
(Python Software Foundation License). Their source projects are
[pypdf](https://github.com/py-pdf/pypdf) and
[defusedxml](https://github.com/tiran/defusedxml).
The installed distributions retain their complete licenses at
`pypdf-6.19.0.dist-info/licenses/LICENSE` and
`defusedxml-0.7.1.dist-info/LICENSE` inside the portable site-packages directory.
Portable redistribution must preserve those distribution/license directories.
No source from these libraries was copied into the application.

## Browser preview inspection

The portable Windows runtime includes Microsoft's [Playwright for Python 1.63.0](https://github.com/microsoft/playwright-python/tree/v1.63.0) under Apache 2.0. The installed wheel retains the driver licenses and notices, including `playwright/driver/package/LICENSE`, `NOTICE`, and `ThirdPartyNotices.txt`. The Python dependencies [greenlet](https://github.com/python-greenlet/greenlet) and [pyee](https://github.com/jfhbrook/pyee) retain the licenses supplied in their wheels.

The [Playwright 1.63.0 browser registry](https://github.com/microsoft/playwright/blob/v1.63.0/packages/playwright-core/browsers.json) specifies Windows browser and helper revisions. The [Chrome for Testing headless shell](https://developer.chrome.com/docs/chromium/headless) keeps its bundled `LICENSE.headless_shell`. The [Winldd helper source](https://github.com/microsoft/playwright/tree/v1.63.0/browser_patches/winldd) is in the Playwright repository. Playwright's FFmpeg build `n7.0.1-playwright-build-1011` retains `COPYING.LGPLv2.1` beside the executable. [FFmpeg 7.0.1 source](https://ffmpeg.org/releases/ffmpeg-7.0.1.tar.xz)

## OpenCode

O.R.S.I.'s model-first capability routing, bounded structured-call repair, invalid-call feedback,
and continuation behavior are substantially derived from architectural and behavioral patterns in
OpenCode.

- Upstream repository: <https://github.com/anomalyco/opencode>
- Revision used: `d870e22c70f27103016dcd479edcfebf86136d93`
- Cloud Phase 1 reference: `907b3bc518fa48e90e8ec24dd327d13eee71c36c`.
  Responses selection (`provider/provider.ts`), capability-gated sampling
  (`session/llm/request.ts`), and disabled response storage (`provider/transform.ts`)
  are adapted in the Python OpenAI backend. OpenAI documentation governs API behavior.
- Cloud Phase 2.1 uses that same revision's Responses protocol, input converter and
  tool preparation patterns. `app/inference/openai_tools.py` adapts flat function
  definitions and exact call/result ID pairing. It explicitly uses strict schemas
  per OpenAI documentation; the upstream protocol's non-strict default is not ported.
- Cloud Phase 2.2 adapts the same pinned Responses protocol's provider-metadata
  and encrypted-reasoning replay patterns in `app/inference/openai_replay.py`.
  OpenAI documentation governs preservation of complete output items, including
  function/message item IDs, argument strings and assistant phase fields. The
  Python adaptation adds O.R.S.I.-specific pre-execution persistence and bounded,
  restart-safe settlement; it never resumes provider calls as an execution plan.
- Cloud Phase 3.1 adapts that same revision's typed Responses terminal-event
  handling in `app/inference/openai_stream.py`. OpenAI documentation governs
  streaming and connection cancellation. Retry ownership uses the pinned
  official Python SDK rather than an additional OpenCode retry loop.
- Cloud Phase 3.2 follows that pinned protocol's inclusive input/output usage
  totals and cached/reasoning subset accounting. OpenAI documentation and the
  pinned SDK additionally govern cache-write counts. Context estimates and
  pressure-only result excerpts are O.R.S.I.-specific adaptations; cached input
  never reduces the context budget and reasoning is not counted twice.
- Upstream files used as references:
  - `packages/llm/src/protocols/openai-responses.ts`
  - `packages/opencode/src/session/tools.ts`
  - `packages/opencode/src/session/llm.ts`
  - `packages/opencode/src/session/llm/request.ts`
  - `packages/opencode/src/session/llm/native-request.ts`
  - `packages/opencode/src/session/llm/native-runtime.ts`
  - `packages/opencode/src/session/processor.ts`
  - `packages/opencode/src/session/prompt.ts`
  - `packages/opencode/src/tool/registry.ts`
  - `packages/opencode/src/tool/tool.ts`
  - `packages/opencode/src/tool/json-schema.ts`
  - `packages/opencode/src/tool/invalid.ts`
  - `packages/opencode/src/provider/transform.ts`
  - `packages/opencode/src/permission/index.ts`

O.R.S.I. files containing substantially derived behavior are:

- `app/agent/runtime.py`
- `app/agent/feedback.py`
- `app/inference/tool_repair.py`
- `app/inference/openai_backend.py` (cloud Phase 1 reference)
- `app/inference/openai_tools.py` (cloud Phase 2.1 reference)
- `app/inference/openai_replay.py` (cloud Phase 2.2 reference)
- `app/inference/openai_stream.py` (cloud Phase 3.1 reference)

The implementation is a Python/Pydantic adaptation for O.R.S.I.; no block of upstream TypeScript
was copied verbatim.

OpenCode license at the pinned revision:

```text
MIT License

Copyright (c) 2025 opencode

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Source distribution and optional runtimes

This distribution contains application source, licensed font and icon assets,
locale catalogs, and test fixtures. It does not bundle an interpreter, Qt or
Python wheels, model weights, Node.js, Git, Vosk packs, llama.cpp binaries,
or CUDA runtime libraries. Installing or redistributing those artifacts invokes
their respective terms. PySide6/Qt is available under LGPLv3/GPLv3 or a
commercial license, depending on the component and distribution. The
[Qt distribution guidance](https://www.qt.io/development/open-source-lgpl-obligations)
covers obligations for a binary redistributor. License files shipped by
dependencies must remain with any separately distributed runtime.

The TasteSkill importer fixture retains the upstream MIT notice in
[its license](tests/fixtures/tasteskill/LICENSE). Its source revision and hashes
are recorded in the accompanying fixture manifest.
