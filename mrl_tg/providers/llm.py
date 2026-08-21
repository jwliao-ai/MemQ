"""
OpenAI-compatible LLM provider implementation.

This module provides concrete implementations of the BaseLLM interface
for OpenAI and OpenAI-compatible services.
"""

import json
import re
import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import List, Dict, Any, Optional
from openai import OpenAI

try:
    from tenacity import (
        retry,
        stop_after_attempt,
        wait_exponential,
        retry_if_exception_type,
    )
except Exception:  # fallback if tenacity is unavailable

    def retry(*args, **kwargs):
        def deco(fn):
            return fn

        return deco

    def stop_after_attempt(*args, **kwargs):
        return None

    def wait_exponential(*args, **kwargs):
        return None

    def retry_if_exception_type(*args, **kwargs):
        return None


import logging

from .base import (
    BaseLLM,
    LLMError,
    is_retryable_api_error,
    API_MAX_RETRIES,
    API_RETRY_BASE_DELAY,
    API_RETRY_MAX_DELAY,
    get_retry_delay,
)


class OpenAILLM(BaseLLM):
    """
    OpenAI-compatible LLM provider.

    Supports both OpenAI's official API and any OpenAI-compatible services
    (like local models served via vLLM, ollama, etc.).
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        default_temperature: float = 0.7,
        default_max_tokens: Optional[int] = None,
        token_log_dir: Optional[str] = None,
        token_log_path: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize OpenAI LLM provider.

        Args:
            api_key: API key for authentication
            base_url: Base URL for API (None for official OpenAI)
            model: Model name to use
            default_temperature: Default temperature for generation
            default_max_tokens: Default max tokens for generation
            **kwargs: Additional configuration parameters
        """
        super().__init__(**kwargs)

        # Validate API key
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be empty")

        self.model = model
        self.base_url = base_url
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.request_timeout = float(kwargs.pop("request_timeout", 300.0))
        self.stream = kwargs.pop("stream", False)
        self._token_log_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self._token_log_path = self._resolve_token_log_path(
            token_log_path, token_log_dir
        )

        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_requests = 0
        self._usage_by_role: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )
        self._restore_usage_from_log()

        # Initialize OpenAI client
        client_kwargs = {
            "api_key": api_key,
            "timeout": self.request_timeout,
            # Retry exactly once in this provider. The OpenAI SDK otherwise
            # multiplies every application attempt by its own retry policy.
            "max_retries": 0,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        try:
            self.client = OpenAI(**client_kwargs)
        except Exception as e:
            raise LLMError(f"Failed to initialize OpenAI client: {e}")

    @staticmethod
    def _resolve_token_log_path(
        token_log_path: Optional[str],
        token_log_dir: Optional[str],
    ) -> Path:
        if token_log_path:
            path = Path(token_log_path)
        else:
            base_dir = token_log_dir or "local_cache"
            path = Path(base_dir) / "token_usage.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _restore_usage_from_log(self) -> None:
        if not self._token_log_path.exists():
            return
        for line in self._token_log_path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                usage = entry.get("usage") or {}
                if not usage:
                    continue
                prompt_tokens = int(
                    usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                )
                completion_tokens = int(
                    usage.get("completion_tokens") or usage.get("output_tokens") or 0
                )
            except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
                continue
            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_requests += 1
            role_usage = self._usage_by_role[
                str(entry.get("usage_role") or "unclassified")
            ]
            role_usage["requests"] += 1
            role_usage["prompt_tokens"] += prompt_tokens
            role_usage["completion_tokens"] += completion_tokens

    @staticmethod
    def _usage_details_to_dict(details: Any) -> Dict[str, Any]:
        if details is None:
            return {}
        fields = [
            "reasoning_tokens",
            "audio_tokens",
            "text_tokens",
            "image_tokens",
            "cached_tokens",
            "accepted_prediction_tokens",
            "rejected_prediction_tokens",
        ]
        payload: Dict[str, Any] = {}
        for key in fields:
            val = getattr(details, key, None)
            if val is not None:
                payload[key] = val
        if payload:
            return payload
        try:
            if isinstance(details, dict):
                return details
            if hasattr(details, "model_dump"):
                return details.model_dump()
        except Exception:
            return {}
        return {}

    def _usage_to_dict(self, usage: Any) -> Dict[str, Any]:
        if usage is None:
            return {}
        payload: Dict[str, Any] = {}
        for key in [
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "input_tokens",
            "output_tokens",
        ]:
            val = getattr(usage, key, None)
            if val is not None:
                payload[key] = val
        completion_details = getattr(usage, "completion_tokens_details", None)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        if completion_details is not None:
            payload["completion_tokens_details"] = self._usage_details_to_dict(
                completion_details
            )
        if prompt_details is not None:
            payload["prompt_tokens_details"] = self._usage_details_to_dict(
                prompt_details
            )
        if payload:
            return payload
        try:
            if isinstance(usage, dict):
                return usage
            if hasattr(usage, "model_dump"):
                return usage.model_dump()
        except Exception:
            return {}
        return {}

    @staticmethod
    def _summarize_messages(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        total_chars = 0
        image_items = 0
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "text":
                        total_chars += len(item.get("text", "") or "")
                    elif item.get("type") == "image_url":
                        image_items += 1
        return {
            "messages_count": len(messages),
            "prompt_chars": total_chars,
            "image_items": image_items,
        }

    def _log_token_usage(self, payload: Dict[str, Any]) -> None:
        if not self._token_log_path:
            return
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
        try:
            text = json.dumps(entry, ensure_ascii=False, default=str)
        except Exception:
            text = json.dumps(
                {"ts": entry.get("ts"), "payload": str(payload)}, ensure_ascii=False
            )
        with self._token_log_lock:
            with open(self._token_log_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    def usage_snapshot(self) -> Dict[str, int]:
        with self._usage_lock:
            prompt_tokens = int(self.total_prompt_tokens)
            completion_tokens = int(self.total_completion_tokens)
            return {
                "requests": int(self.total_requests),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

    def usage_by_role_snapshot(self) -> Dict[str, Dict[str, int]]:
        with self._usage_lock:
            return {
                role: {
                    **values,
                    "total_tokens": (
                        int(values["prompt_tokens"])
                        + int(values["completion_tokens"])
                    ),
                }
                for role, values in self._usage_by_role.items()
            }

    def generate_with_role(
        self,
        messages: List[Dict[str, str]],
        *,
        usage_role: str,
        **kwargs: Any,
    ) -> str:
        return self.generate(messages, _usage_role=usage_role, **kwargs)

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """
        Generate response using OpenAI Chat Completions API.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            **kwargs: Generation parameters (temperature, max_tokens, etc.)

        Returns:
            Generated response text

        Raises:
            LLMError: If generation fails after retries
        """
        usage_role = str(kwargs.pop("_usage_role", "unclassified") or "unclassified")
        generation_kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.default_temperature),
        }

        if "max_tokens" not in kwargs and "max_completion_tokens" in kwargs:
            kwargs["max_tokens"] = kwargs.get("max_completion_tokens")

        if "max_tokens" in kwargs:
            generation_kwargs["max_tokens"] = kwargs.get("max_tokens")
        elif self.default_max_tokens is not None:
            generation_kwargs["max_tokens"] = self.default_max_tokens

        for key, value in kwargs.items():
            if key not in generation_kwargs:
                generation_kwargs[key] = value

        last_error: Optional[Exception] = None
        for attempt in range(1, API_MAX_RETRIES + 1):
            try:
                if self.stream:
                    # Streaming mode: collect chunks to avoid gateway timeout
                    stream_resp = self.client.chat.completions.create(
                        **generation_kwargs,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                    content_parts: list = []
                    finish_reason = None
                    usage = None
                    for chunk in stream_resp:
                        if chunk.choices:
                            delta = chunk.choices[0].delta
                            if delta and delta.content:
                                content_parts.append(delta.content)
                            if chunk.choices[0].finish_reason:
                                finish_reason = chunk.choices[0].finish_reason
                        if hasattr(chunk, "usage") and chunk.usage is not None:
                            usage = chunk.usage
                    content = "".join(content_parts)
                else:
                    response = self.client.chat.completions.create(**generation_kwargs)
                    choice = response.choices[0]
                    content = choice.message.content or ""
                    finish_reason = getattr(choice, "finish_reason", None)
                    usage = getattr(response, "usage", None)
                prompt_tokens = (
                    getattr(usage, "prompt_tokens", 0) or 0
                    if usage is not None else 0
                )
                completion_tokens = (
                    getattr(usage, "completion_tokens", 0) or 0
                    if usage is not None else 0
                )
                with self._usage_lock:
                    self.total_requests += 1
                    self.total_prompt_tokens += int(prompt_tokens)
                    self.total_completion_tokens += int(completion_tokens)
                    role_usage = self._usage_by_role[usage_role]
                    role_usage["requests"] += 1
                    role_usage["prompt_tokens"] += int(prompt_tokens)
                    role_usage["completion_tokens"] += int(completion_tokens)
                if finish_reason in {"length", "content_filter"}:
                    logging.warning(
                        "LLM generation stopped early (finish_reason=%s). Consider increasing max_tokens (now=%s).",
                        finish_reason,
                        generation_kwargs.get("max_tokens"),
                    )
                if usage is not None:
                    logging.debug(
                        "LLM usage: prompt_tokens=%s, completion_tokens=%s, total_tokens=%s",
                        getattr(usage, "prompt_tokens", None),
                        getattr(usage, "completion_tokens", None),
                        getattr(usage, "total_tokens", None),
                    )
                try:
                    usage_payload = self._usage_to_dict(usage)
                    self._log_token_usage(
                        {
                            "provider": "llm",
                            "usage_role": usage_role,
                            "model": getattr(response, "model", self.model),
                            "base_url": self.base_url,
                            "request_params": {
                                k: v
                                for k, v in generation_kwargs.items()
                                if k != "messages"
                            },
                            "prompt_stats": self._summarize_messages(messages),
                            "usage": usage_payload,
                            "finish_reason": finish_reason,
                        }
                    )
                except Exception:
                    logging.debug("Failed to log token usage", exc_info=True)
                if attempt > 1:
                    logging.info(
                        "LLM request succeeded on attempt %d/%d (model=%s)",
                        attempt,
                        API_MAX_RETRIES,
                        self.model,
                    )
                return content
            except Exception as e:
                last_error = e
                status = None
                try:
                    status = getattr(getattr(e, "response", None), "status_code", None)
                except Exception:
                    pass
                try:
                    self._log_token_usage(
                        {
                            "provider": "llm",
                            "usage_role": usage_role,
                            "model": self.model,
                            "base_url": self.base_url,
                            "request_params": {
                                k: v
                                for k, v in generation_kwargs.items()
                                if k != "messages"
                            },
                            "prompt_stats": self._summarize_messages(messages),
                            "error": str(e),
                            "status": status,
                        }
                    )
                except Exception:
                    logging.debug("Failed to log token usage on error", exc_info=True)

                retryable = is_retryable_api_error(e)
                if retryable and attempt < API_MAX_RETRIES:
                    delay = get_retry_delay(attempt, e)
                    logging.warning(
                        "LLM request failed (attempt %d/%d, model=%s, status=%s, error=%s). "
                        "Retrying in %.1fs... | %s",
                        attempt,
                        API_MAX_RETRIES,
                        self.model,
                        status,
                        e.__class__.__name__,
                        delay,
                        e,
                    )
                    time.sleep(delay)
                    continue

                logging.error(
                    "LLM request failed (attempt %d/%d, model=%s, status=%s, error=%s, retryable=%s): %s",
                    attempt,
                    API_MAX_RETRIES,
                    self.model,
                    status,
                    e.__class__.__name__,
                    retryable,
                    e,
                    exc_info=True,
                )
                raise LLMError(f"Failed to generate response: {e}") from e

        raise LLMError(
            f"Failed to generate response after {API_MAX_RETRIES} attempts: {last_error}"
        ) from last_error

    def get_token_usage(self) -> Dict[str, int]:
        """Get cumulative token usage for this provider instance."""
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }

    @retry(
        stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1, min=2, max=5)
    )
    def extract_keywords(self, text: str, max_keywords: int = 8) -> List[str]:
        """
        Extract keywords from text using LLM.

        This method uses the LLM to identify key concepts that can be used
        for the AveFact retrieval strategy.

        Args:
            text: Input text to analyze
            max_keywords: Maximum number of keywords to extract

        Returns:
            List of extracted keywords

        Raises:
            LLMError: If keyword extraction fails
        """
        prompt = f"""
        Extract up to {max_keywords} key concepts or keywords from the following text.
        Focus on the most important nouns, actions, and specific entities.
        Return only the keywords separated by commas, nothing else.
        
        Text: {text}
        
        Keywords:"""

        messages = [{"role": "user", "content": prompt}]

        try:
            response = self.generate(messages, temperature=0, max_tokens=100)

            # Parse keywords from response
            keywords_text = response.strip()

            # Split by commas and clean up
            keywords = []
            for keyword in keywords_text.split(","):
                keyword = keyword.strip().lower()
                # Remove quotes and extra whitespace
                keyword = re.sub(r'^["\']|["\']$', "", keyword)
                keyword = re.sub(r"\s+", " ", keyword)

                if keyword and len(keyword) > 1:  # Filter out single characters
                    keywords.append(keyword)

            return keywords[:max_keywords]

        except Exception as e:
            raise LLMError(f"Failed to extract keywords: {e}")

    def generate_script(self, trajectory: str, images: Optional[List[Dict[str, Any]]] = None) -> str:
        """
        Generate high-level script from trajectory.

        Args:
            trajectory: Detailed task trajectory
            images: Optional list of image dicts with 'url' key for multimodal input

        Returns:
            High-level script representation
        """
        prompt = f"""
        Analyze the following detailed task trajectory and create a concise,
        high-level script that captures the essential steps and decision points.

        The script should be:
        1. Generic enough to apply to similar tasks
        2. Specific enough to provide useful guidance
        3. 3-5 high-level steps maximum
        4. Focus on the strategy and key decisions, not detailed actions

        Trajectory:
        {trajectory}

        High-level script:"""

        if images:
            content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images:
                content.append({"type": "image_url", "image_url": {"url": img["url"]}})
            messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]
        else:
            messages = [{"role": "user", "content": prompt}]
        return self.generate_with_role(
            messages,
            usage_role="memory_proceduralization",
            temperature=self.default_temperature,
            max_tokens=self.default_max_tokens,
        )


class MockLLM(BaseLLM):
    """
    Mock LLM provider for testing purposes.

    This provider returns predefined responses and is useful for
    unit testing without making actual API calls.
    """

    def __init__(
        self, responses: Optional[Dict[str, str]] = None, **kwargs: Any
    ) -> None:
        """
        Initialize mock LLM provider.

        Args:
            responses: Dictionary mapping input patterns to responses
            **kwargs: Additional configuration parameters
        """
        super().__init__(**kwargs)
        self.responses = responses or {}
        self.call_count = 0

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Generate mock response."""
        self.call_count += 1

        # Extract the user message content
        user_content = ""
        for msg in messages:
            if msg.get("role") == "user":
                user_content = msg.get("content", "")
                break

        # Check for predefined responses
        for pattern, response in self.responses.items():
            if pattern.lower() in user_content.lower():
                return response

        # Default response
        return f"Mock response {self.call_count} for: {user_content[:50]}..."

    def extract_keywords(self, text: str, max_keywords: int = 8) -> List[str]:
        """Extract mock keywords."""
        # Simple keyword extraction for testing
        words = text.lower().split()
        keywords = [w for w in words if len(w) > 3][:max_keywords]
        return keywords if keywords else ["test", "keyword"]
