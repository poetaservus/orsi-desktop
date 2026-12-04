from __future__ import annotations

import logging
import os
import sys
import ctypes
from pathlib import Path
from typing import Iterable

from app.inference.engine import InferenceEngine, InferenceUnavailable
from app.inference.local_documents import LocalDocumentInputs
from app.inference.diagnostics import record_completion_diagnostics
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError
from app.settings.model import ModelConfig
from app.inference.protocol import (
    ModelCapabilityDefinition,
    ModelResponse,
    model_capability_definitions,
    native_chat_messages,
    native_function_tools,
    normalize_native_chat_completion,
)


log = logging.getLogger(__name__)
_DLL_DIRECTORY_HANDLES = []
_DLL_LIBRARY_HANDLES = []


def _configure_portable_cuda_dlls() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    if _DLL_DIRECTORY_HANDLES:
        return
    package_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for relative in (("cu13", "bin", "x86_64"), ("cuda_runtime", "bin"), ("cublas", "bin")):
        directory = package_root.joinpath(*relative)
        if directory.is_dir():
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))
            log.info("Added portable CUDA DLL directory: %s", directory)
            for name in ("cudart64_13.dll", "cublasLt64_13.dll", "cublas64_13.dll"):
                library = directory / name
                if library.is_file():
                    _DLL_LIBRARY_HANDLES.append(ctypes.CDLL(str(library)))
                    log.info("Preloaded portable CUDA DLL: %s", library)


def _probe_native_context(llama_cpp, model_path: Path) -> int | None:
    probe = None
    try:
        from llama_cpp._internals import LlamaModel
        params = llama_cpp.llama_model_default_params()
        params.vocab_only = True
        params.n_gpu_layers = 0
        probe = LlamaModel(path_model=str(model_path), params=params, verbose=False)
        metadata = probe.metadata()
        architecture = metadata.get("general.architecture")
        value = metadata.get(f"{architecture}.context_length") if architecture else None
        if value is None:
            value = next((item for key, item in metadata.items() if key.endswith(".context_length")), None)
        return int(value) if value is not None else None
    except Exception as exc:
        log.warning("Could not determine the GGUF native context length: %s", exc)
        return None
    finally:
        if probe is not None:
            probe.close()


class LlamaCppInferenceEngine(LocalDocumentInputs, InferenceEngine):
    def __init__(self, config: ModelConfig):
        path = config.resolved_model_path
        if not path.is_file(): raise InferenceUnavailable(f"No local GGUF model found at {path}. Update config/model.json.")
        if sys.version_info[:2] != (3, 12):
            raise InferenceUnavailable(
                f"O.R.S.I local inference requires Python 3.12 x64, but Python "
                f"{sys.version_info.major}.{sys.version_info.minor} is running. "
                "Launch O.R.S.I with its bundled Python 3.12 runtime."
            )
        _configure_portable_cuda_dlls()
        try:
            from llama_cpp import Llama, llama_cpp
        except (ImportError, OSError, RuntimeError) as exc:
            raise InferenceUnavailable(
                "llama-cpp-python could not load its native libraries. Reinstall the CUDA wheel inside "
                "O.R.S.I's Python 3.12 virtual environment."
            ) from exc
        self.config = config
        self.max_response_tokens = config.max_tokens
        supports_gpu = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        gpu_offload_available = bool(supports_gpu()) if callable(supports_gpu) else None
        native_context = _probe_native_context(llama_cpp, path)
        selection = config.select_context(native_context=native_context,
                                          gpu_offload_available=gpu_offload_available is True)
        self.context_length = selection.length
        self.native_context_length = selection.native_context
        self.context_selection = selection
        log.info("llama.cpp GPU offload available: %s; requested layers: %s",
                 gpu_offload_available, config.gpu_layers)
        log.info("Selected context length: %s tokens (%s; native=%s; GPU total/free MiB=%s/%s)",
                 selection.length, selection.reason, selection.native_context,
                 selection.gpu_total_mib, selection.gpu_free_mib)
        if config.gpu_layers != 0 and gpu_offload_available is False:
            log.warning("GPU layers were requested, but this llama-cpp-python build has no GPU offload backend.")
        try:
            cache_options = ({"type_k": llama_cpp.GGML_TYPE_Q8_0,
                              "type_v": llama_cpp.GGML_TYPE_Q8_0, "flash_attn": True}
                             if config.cache_type == "q8_0" else {})
            self.model = Llama(model_path=str(path), n_ctx=self.context_length,
                               n_gpu_layers=config.gpu_layers, verbose=False, **cache_options)
        except Exception as exc:
            raise InferenceUnavailable(
                "The local model could not be initialized on this computer. "
                "Try the CPU portable build or select Cloud mode."
            ) from exc

    def count_message_tokens(self, messages: list[dict[str, str]]) -> int:
        """Use the GGUF tokenizer and its embedded chat template."""
        self.require_text_messages(messages)
        template = (
            self.model.metadata.get("tokenizer.chat_template")
            or self.model.metadata.get("tokenizer.chat_template.default")
        )
        if template:
            try:
                from llama_cpp.llama_chat_format import Jinja2ChatFormatter

                eos_id = self.model.token_eos()
                bos_id = self.model.token_bos()
                formatter = Jinja2ChatFormatter(
                    template=template,
                    eos_token=self.model._model.token_get_text(eos_id) if eos_id != -1 else "",
                    bos_token=self.model._model.token_get_text(bos_id) if bos_id != -1 else "",
                    stop_token_ids=[eos_id] if eos_id != -1 else None,
                )
                formatted = formatter(messages=messages)
                return len(self.model.tokenize(
                    formatted.prompt.encode("utf-8"),
                    add_bos=not formatted.added_special,
                    special=True,
                ))
            except Exception as exc:
                log.warning("Could not count the formatted prompt with the GGUF template: %s", exc)

        # A model without a usable embedded template still gets its real
        # tokenizer, with a small allowance for role separators.
        tokens = sum(
            len(self.model.tokenize(
                str(message.get("content", "")).encode("utf-8"),
                add_bos=False,
                special=False,
            ))
            for message in messages
        )
        return tokens + 4 * len(messages) + 3

    def respond(self, messages: list[dict[str, str]]) -> str:
        from app.inference.summary_request import bounded_text_output
        self.require_text_messages(messages)
        response = self.model.create_chat_completion(**{
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": bounded_text_output(self.config.max_tokens),
        })
        record_completion_diagnostics(log, response, provider="local-llama-cpp")
        message = response["choices"][0]["message"]
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            completion = CompletionMetadata.from_payload(response)
            if completion.incomplete:
                raise IncompleteResponseError("The model response was cut off.", completion)
            raise InferenceUnavailable("The local model returned an empty response.")
        completion = CompletionMetadata.from_payload(response)
        return CompletionText(content if completion.incomplete else content.strip(), completion)

    def respond_with_capabilities(
        self,
        messages: list[dict[str, str]],
        capabilities: Iterable[ModelCapabilityDefinition],
    ) -> ModelResponse:
        if not messages:
            raise InferenceUnavailable("Local inference received an empty conversation.")
        from app.inference.local_images import has_image_inputs
        if has_image_inputs(messages):
            from app.inference.attachments import AttachmentError
            raise AttachmentError("The Python local backend is not qualified for image input. Use the native vision model.")
        definitions = model_capability_definitions(
            capabilities,
            require_nonempty=True,
        )
        response = self.model.create_chat_completion(
            messages=native_chat_messages(messages, definitions),
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            tools=native_function_tools(definitions),
            tool_choice="auto",
        )
        record_completion_diagnostics(log, response, provider="local-llama-cpp")
        return normalize_native_chat_completion(response, definitions)

    def close(self) -> None:
        self.model.close()
