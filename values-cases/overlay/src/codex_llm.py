"""Structured completions through the locally authenticated Codex CLI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


_SECRET_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENROUTER_API_KEY", "OPENAI_BASE_URL")
_DISABLED_FEATURES = ("shell_tool", "unified_exec", "multi_agent", "apps", "skill_search",
                      "skill_mcp_dependency_install")


class CodexLLMError(RuntimeError):
    """Safe, categorized CLI failure; messages never include prompt or raw output."""


def _schema_for(model: type) -> dict[str, Any]:
    schema = model.model_json_schema()
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise TypeError("response_model must have an object JSON schema")

    def inline_annotated_refs(node: Any, resolving: frozenset[str] = frozenset()) -> None:
        if isinstance(node, dict):
            if "$ref" in node and len(node) > 1:
                # Pydantic attaches Field descriptions beside local $refs. The
                # strict Responses validator rejects these siblings. Inline the
                # referenced schema so its constraints AND field guidance remain.
                ref = node["$ref"]
                annotations = {key: value for key, value in node.items() if key != "$ref"}
                if set(annotations) - {"description", "title", "default", "examples"}:
                    raise TypeError("response_model has constrained $ref siblings that cannot be safely inlined")
                if not isinstance(ref, str) or not ref.startswith("#/") or ref in resolving:
                    raise TypeError("response_model has an unsupported annotated recursive/external reference")
                target = schema
                for part in ref[2:].split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
                replacement = deepcopy(target)
                replacement.update(annotations)
                node.clear()
                node.update(replacement)
                resolving = resolving | {ref}
            for value in node.values():
                inline_annotated_refs(value, resolving)
        elif isinstance(node, list):
            for value in node:
                inline_annotated_refs(value, resolving)

    def strict(node: Any) -> None:
        if isinstance(node, dict):
            additional = node.get("additionalProperties")
            if additional is not None and additional is not False:
                raise TypeError("response_model cannot contain free-form mapping fields")
            if node.get("type") == "object" or "properties" in node:
                props = node.get("properties", {})
                node["additionalProperties"] = False
                node["required"] = list(props)
            for value in node.values():
                strict(value)
        elif isinstance(node, list):
            for value in node:
                strict(value)

    inline_annotated_refs(schema)
    strict(schema)
    return schema


def _messages_prompt(messages: list[dict[str, Any]]) -> str:
    # Preserve roles, order, and content exactly as JSON data, without prompt rewriting.
    return "Return only the response matching the supplied output schema.\n" + "\n".join(
        f"--- message {i} role={json.dumps(m.get('role', ''), ensure_ascii=False)} ---\n"
        f"{json.dumps(m.get('content'), ensure_ascii=False)}"
        for i, m in enumerate(messages)
    )


def _usage_from_events(stdout: str) -> tuple[str | None, dict[str, Any] | None, str | None, bool, bool]:
    session_id = None
    usage = None
    failure = None
    executed_tool = False
    completed = False
    for raw in stdout.splitlines():
        try:
            event = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "thread.started":
            candidate = event.get("thread_id")
            if isinstance(candidate, str) and len(candidate) < 160:
                session_id = candidate
        if kind in ("turn.failed", "turn.interrupted"):
            failure = kind
        elif kind == "error" and failure is None:
            failure = kind
        if kind == "turn.completed":
            completed = True
            # A transient error can precede a successful retried turn.
            if failure == "error":
                failure = None
        if kind in ("turn.completed", "turn.failed", "turn.interrupted"):
            turn_data = event.get("turn")
            turn = event.get("usage") or (turn_data.get("usage") if isinstance(turn_data, dict) else None)
            if isinstance(turn, dict):
                usage = turn.get("last_token_usage") or turn.get("total_token_usage") or turn
        if kind in ("item.started", "item.completed"):
            item = event.get("item") or {}
            if isinstance(item, dict) and item.get("type") in {"command_execution", "shell", "mcp_tool_call", "web_search", "computer"}:
                executed_tool = True
    return session_id, usage, failure, executed_tool, completed


def _failure_diagnostics(stdout: str, stderr: str) -> dict[str, Any]:
    """Keep only bounded terminal transport diagnostics, with secrets redacted."""
    messages = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(event, dict) or event.get("type") not in {"error", "turn.failed", "turn.interrupted"}:
            continue
        error = event.get("error")
        if isinstance(error, dict):
            messages.extend(str(error[k]) for k in ("message", "code") if isinstance(error.get(k), (str, int)))
        elif isinstance(error, str):
            messages.append(error)
        if isinstance(event.get("message"), str):
            messages.append(event["message"])
    messages.extend(line for line in stderr.splitlines() if re.search(r"error|failed|status|429|rate.limit", line, re.I))
    text = " ".join(messages)
    # Credential environment variables may include values beyond the keys stripped
    # from the child; redact them without ever logging their values.
    for name, value in os.environ.items():
        if re.search(r"KEY|TOKEN|SECRET|PASSWORD", name, re.I) and value and len(value) >= 4:
            text = text.replace(value, "[REDACTED]")
    text = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [REDACTED]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)
    text = re.sub(r"https?://[^\s]+", "[URL]", text)
    text = re.sub(r"\s+", " ", text).strip()
    statuses = sorted(set(int(x) for x in re.findall(r"(?i)(?:http(?: status)?|status(?: code)?|statuscode)\s*[:=]?\s*(\d{3})\b", text)))
    return {"http_statuses": statuses, "terminal_message": text[:500] if text else None}


def _run_exec(command, prompt, timeout, env, cwd):
    """Inherit the caller process group so batch cancellation reaches the CLI."""
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=env, cwd=cwd)
    try:
        stdout, stderr = process.communicate(input=prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


class CodexLLM:
    """Pydantic structured completion backed by Codex's ChatGPT login."""

    def __init__(self, model_name: str = "gpt-6-luna", timeout: float = 180,
                 transport: str | None = None):
        self.model_name = model_name
        self.timeout = timeout
        self.transport = transport or os.getenv("VALUEBENCH_CODEX_TRANSPORT", "http")
        if self.transport not in {"http", "websocket"}:
            raise ValueError("VALUEBENCH_CODEX_TRANSPORT must be http or websocket")

    def _check_login(self, env: dict[str, str]) -> None:
        try:
            result = subprocess.run(["codex", "login", "status"], capture_output=True,
                                    text=True, timeout=min(self.timeout, 15), env=env)
        except (OSError, subprocess.TimeoutExpired):
            raise CodexLLMError("codex_auth: unable to verify Codex login") from None
        if result.returncode != 0 or "Logged in using ChatGPT" not in (result.stdout + result.stderr):
            raise CodexLLMError("codex_auth: Codex must be logged in using ChatGPT")

    def structured_completion(self, messages, response_model, max_retries=3, **kwargs):
        del kwargs
        import time

        env = os.environ.copy()
        for name in _SECRET_ENV:
            env.pop(name, None)
        self._check_login(env)
        retries = max(1, int(max_retries))
        validation_feedback = None
        for attempt in range(retries):
            started = time.monotonic()
            with tempfile.TemporaryDirectory(prefix="valuebench-codex-") as temp:
                root = Path(temp)
                schema_path, output_path = root / "schema.json", root / "output.json"
                schema_path.write_text(json.dumps(_schema_for(response_model)), encoding="utf-8")
                prompt = _messages_prompt(messages)
                if validation_feedback:
                    prompt += ("\nThe previous response failed local Pydantic validation. "
                               "Correct the previous JSON using these validation errors; preserve the original task.\n"
                               + validation_feedback)
                command = ["codex", "exec", "--ignore-user-config", "--skip-git-repo-check",
                           "--ephemeral", "--sandbox", "read-only", "--json", "-m", self.model_name,
                           "--output-schema", str(schema_path), "-o", str(output_path),
                           "-C", str(root), "-c", "project_doc_max_bytes=0",
                           "-c", 'web_search="disabled"', "-c", 'approval_policy="never"']
                if self.transport == "http":
                    # A distinct provider is required: built-in provider IDs are
                    # reserved. Omitting base_url/env_key preserves the CLI's
                    # normal ChatGPT-auth route instead of API-key billing.
                    for setting in (
                        'model_provider="subscription_http"',
                        'model_providers.subscription_http.name="ChatGPT subscription HTTP"',
                        'model_providers.subscription_http.wire_api="responses"',
                        'model_providers.subscription_http.requires_openai_auth=true',
                        'model_providers.subscription_http.supports_websockets=false',
                    ):
                        command.extend(("-c", setting))
                for feature in _DISABLED_FEATURES:
                    command.extend(("--disable", feature))
                command.append("-")
                try:
                    result = _run_exec(command, prompt, self.timeout, env, root)
                except subprocess.TimeoutExpired as exc:
                    partial = exc.output.decode(errors="replace") if isinstance(exc.output, bytes) else (exc.output or "")
                    session_id, usage, _, _, _ = _usage_from_events(partial)
                    self._log_usage(session_id, usage, time.monotonic() - started, "timeout")
                    raise CodexLLMError("codex_timeout: request exceeded configured timeout") from None
                except OSError:
                    self._log_usage(None, None, time.monotonic() - started, "cli_error")
                    raise CodexLLMError("codex_cli: could not start Codex CLI") from None
                session_id, usage, failure, tool_seen, completed = _usage_from_events(result.stdout)
                if tool_seen:
                    self._log_usage(session_id, usage, time.monotonic() - started, "tool_policy")
                    raise CodexLLMError("codex_tool_policy: Codex attempted to execute a tool")
                combined = (result.stdout + "\n" + result.stderr).lower()
                if failure or not completed or result.returncode != 0 or not output_path.is_file():
                    self._log_usage(session_id, usage, time.monotonic() - started, "cli_failed",
                                    diagnostics={"returncode": result.returncode, "completed": completed,
                                                 "failure_event": failure, "output_file_present": output_path.is_file(),
                                                 **_failure_diagnostics(result.stdout, result.stderr),
                                                 "error_category": ("quota" if any(s in combined for s in ("quota", "usage limit", "rate limit"))
                                                                    else "unsupported_model" if any(s in combined for s in ("model not found", "unsupported model", "unknown model", "model is not supported"))
                                                                    else "auth" if any(s in combined for s in ("auth", "unauthorized", "not logged in"))
                                                                    else "other")})
                    if any(s in combined for s in ("quota", "usage limit", "rate limit")):
                        category = "codex_quota"
                    elif any(s in combined for s in ("model not found", "unsupported model", "unknown model",
                                                     "model is not supported")):
                        category = "codex_unsupported_model"
                    elif any(s in combined for s in ("auth", "unauthorized", "not logged in")):
                        category = "codex_auth"
                    else:
                        category = "codex_failed"
                    raise CodexLLMError(f"{category}: Codex request did not complete successfully")
                raw_output = output_path.read_text(encoding="utf-8")
                try:
                    payload = json.loads(raw_output)
                    parsed = response_model.model_validate(payload)
                except Exception as exc:  # validation errors may contain model output; never surface it
                    errors = (exc.errors(include_input=False, include_url=False, include_context=False)
                              if callable(getattr(exc, "errors", None)) else [{"type": type(exc).__name__}])
                    self._log_usage(session_id, usage, time.monotonic() - started, "invalid_response",
                                    response_model.__name__, errors)
                    validation_feedback = json.dumps({"previous_response": raw_output,
                                                      "validation_errors": errors}, ensure_ascii=False)
                    if attempt + 1 == retries:
                        raise CodexLLMError("codex_invalid_response: response did not match schema") from None
                    continue
                self._log_usage(session_id, usage, time.monotonic() - started, "success", response_model.__name__)
                return parsed
        raise CodexLLMError("codex_invalid_response: response did not match schema")

    def _log_usage(self, session_id, usage, elapsed, outcome, response_model=None, validation_errors=None, diagnostics=None):
        path = os.getenv("VALUEBENCH_USAGE_LOG")
        if not path:
            return
        def number(*keys):
            value = next((usage.get(k) for k in keys if isinstance(usage, dict) and k in usage), None)
            return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        ended_at = datetime.now(timezone.utc)
        started_at = ended_at - timedelta(seconds=elapsed)
        record = {"started_at": started_at.isoformat(), "ended_at": ended_at.isoformat(),
                  "provider": "codex_chatgpt_subscription", "model": self.model_name,
                  "transport": self.transport,
                  "session_id": session_id, "input_tokens": number("input_tokens"),
                  "cached_input_tokens": number("cached_input_tokens"),
                  "output_tokens": number("output_tokens"), "elapsed_seconds": round(elapsed, 3),
                  "billing_mode": "subscription_shared_quota", "usd_cost": None, "outcome": outcome}
        if diagnostics:
            record["diagnostics"] = diagnostics
        if response_model:
            record["response_model"] = response_model
        if validation_errors:
            record["validation_errors"] = [{"type": e.get("type"), "loc": e.get("loc", [])} for e in validation_errors]
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = (json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
        except OSError:
            pass
