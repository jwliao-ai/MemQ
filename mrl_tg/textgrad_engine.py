"""TextGrad engine adapter for MemQ's existing LLM providers."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from textgrad.engine import EngineLM

from mrl_tg.providers.base import BaseLLM

from .audit import VPIAuditLogger


class ProviderTextGradEngine(EngineLM):
    def __init__(
        self,
        provider: BaseLLM,
        *,
        model_string: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        disable_thinking: bool = False,
        audit_logger: Optional[VPIAuditLogger] = None,
    ) -> None:
        self.provider = provider
        self.model_string = model_string or getattr(provider, "model", "memq-provider")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking
        self.audit_logger = audit_logger
        self._audit_local = threading.local()

    @contextmanager
    def audit_context(self, **context: Any) -> Iterator[None]:
        previous = getattr(self._audit_local, "context", None)
        self._audit_local.context = dict(context)
        try:
            yield
        finally:
            self._audit_local.context = previous

    def generate(self, prompt: Any, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        if isinstance(prompt, list):
            prompt = "\n".join(
                item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
                for item in prompt
            )
        messages = [
            {
                "role": "system",
                "content": system_prompt or self.system_prompt,
            },
            {"role": "user", "content": str(prompt)},
        ]
        generation_kwargs = dict(kwargs)
        if self.disable_thinking:
            generation_kwargs.setdefault(
                "extra_body",
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
        try:
            usage_role = str(
                (getattr(self._audit_local, "context", None) or {}).get(
                    "prompt_type", "textgrad_optimizer"
                )
            )
            call_kwargs = {
                "temperature": generation_kwargs.pop(
                    "temperature", self.temperature
                ),
                "max_tokens": generation_kwargs.pop(
                    "max_tokens", self.max_tokens
                ),
                **generation_kwargs,
            }
            generate_with_role = getattr(
                self.provider, "generate_with_role", None
            )
            if callable(generate_with_role):
                response = generate_with_role(
                    messages,
                    usage_role=usage_role,
                    **call_kwargs,
                )
            else:
                response = self.provider.generate(messages, **call_kwargs)
        except Exception as exc:
            if self.audit_logger is not None:
                context = dict(getattr(self._audit_local, "context", None) or {})
                context["error_type"] = type(exc).__name__
                context["error_message"] = str(exc)
                self.audit_logger.log_prompt(
                    prompt_type=str(context.pop("prompt_type", "textgrad_optimizer")),
                    system_prompt=str(system_prompt or self.system_prompt),
                    user_prompt=str(prompt),
                    response="",
                    region_id=context.pop("region_id", None),
                    critic_version_before=context.pop("critic_version_before", None),
                    criterion_before=context.pop("criterion_before", None),
                    gradient=context.pop("gradient", None),
                    context=context,
                )
            raise
        raw_response = response
        if (
            system_prompt
            and "<IMPROVED_VARIABLE>" in system_prompt
            and "<IMPROVED_VARIABLE>" not in response
        ):
            response = (
                "<IMPROVED_VARIABLE>"
                + response.strip()
                + "</IMPROVED_VARIABLE>"
            )
        if self.audit_logger is not None:
            context: Dict[str, Any] = dict(
                getattr(self._audit_local, "context", None) or {}
            )
            self.audit_logger.log_prompt(
                prompt_type=str(context.pop("prompt_type", "textgrad_optimizer")),
                system_prompt=str(system_prompt or self.system_prompt),
                user_prompt=str(prompt),
                response=str(raw_response),
                region_id=context.pop("region_id", None),
                critic_version_before=context.pop("critic_version_before", None),
                critic_version_after=context.pop("critic_version_after", None),
                criterion_before=context.pop("criterion_before", None),
                criterion_after=context.pop("criterion_after", None),
                gradient=context.pop("gradient", None),
                context=context,
            )
        return response

    def __call__(self, prompt: Any, system_prompt: Optional[str] = None, **kwargs: Any) -> str:
        return self.generate(prompt, system_prompt=system_prompt, **kwargs)
