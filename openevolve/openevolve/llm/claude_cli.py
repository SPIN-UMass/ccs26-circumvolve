"""
Claude Code CLI interface for LLMs

Runs each generation as a single non-interactive `claude -p` call, so a run can
use a Claude Code login (subscription or API key) instead of an
OpenAI-compatible endpoint.
"""

import asyncio
import json
import logging
import os
import shutil
import subprocess
import tempfile
import weakref
from typing import Dict, List, Optional

from openevolve.llm.base import LLMInterface

logger = logging.getLogger(__name__)

PROVIDER_NAMES = ("claude_cli", "claude-cli", "claude_code", "claude-code")

# Credentials in the environment take precedence over the stored claude.ai login,
# so they are kept from the CLI unless CLAUDE_CLI_USE_API_KEY is set
API_CREDENTIAL_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


class ClaudeCLILLM(LLMInterface):
    """LLM interface that shells out to the Claude Code CLI (`claude -p`)"""

    def __init__(self, model_cfg):
        self.model = model_cfg.name
        self.system_message = model_cfg.system_message
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries if model_cfg.retries is not None else 0
        self.retry_delay = model_cfg.retry_delay if model_cfg.retry_delay is not None else 5
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)

        cli = os.environ.get("CLAUDE_CLI_PATH", "claude")
        cli_path = shutil.which(cli)
        if cli_path is None:
            raise RuntimeError(
                f"Claude Code CLI not found ('{cli}'). Install it and run `claude` once to log in, "
                "or set CLAUDE_CLI_PATH to the executable."
            )
        # Absolute, since the CLI is run from another working directory
        self.cli_path = os.path.abspath(cli_path)

        # An empty working directory keeps project files and CLAUDE.md out of the prompt
        self.workdir = tempfile.mkdtemp(prefix="openevolve-claude-")
        self._cleanup = weakref.finalize(self, shutil.rmtree, self.workdir, ignore_errors=True)

        self.use_api_key = os.environ.get("CLAUDE_CLI_USE_API_KEY", "").lower() in (
            "1",
            "true",
            "yes",
        )
        try:
            auth = self._check_auth()
        except Exception:
            self._cleanup()
            raise

        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()

        if self.model not in logger._initialized_models:
            logger.info(
                f"Initialized Claude CLI LLM with model: {self.model} ({self.cli_path}), "
                f"auth: {auth}"
            )
            if model_cfg.temperature is not None or model_cfg.top_p is not None:
                logger.info("Claude CLI does not accept temperature or top_p; ignoring them")
            logger._initialized_models.add(self.model)

    def _child_env(self) -> Dict[str, str]:
        """Environment for the CLI, without API credentials unless they were asked for"""
        env = os.environ.copy()
        if not self.use_api_key:
            for var in API_CREDENTIAL_ENV_VARS:
                env.pop(var, None)
        return env

    def _check_auth(self) -> str:
        """Return how the CLI is logged in, and refuse to run on anything but a verified
        claude.ai subscription login unless CLAUDE_CLI_USE_API_KEY is set"""
        status, problem = None, None
        try:
            proc = subprocess.run(
                [self.cli_path, "auth", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=self.workdir,
                env=self._child_env(),
            )
            status = json.loads(proc.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            problem = f"`claude auth status` could not be read ({e})"
        if status is not None and not isinstance(status, dict):
            status, problem = None, "`claude auth status` did not print a JSON object"

        if self.use_api_key:
            method = status.get("authMethod") if status else "unknown"
            return f"{method} (CLAUDE_CLI_USE_API_KEY is set)"
        if status is None:
            raise RuntimeError(
                f"Could not verify the Claude Code CLI login: {problem}. Update the CLI, or set "
                "CLAUDE_CLI_USE_API_KEY=1 to run without checking which credentials are billed."
            )
        if not status.get("loggedIn"):
            raise RuntimeError(
                "Claude Code CLI is not logged in. Run `claude` once to log in with your "
                "subscription, or set CLAUDE_CLI_USE_API_KEY=1 to use an API key from the "
                "environment."
            )
        method = status.get("authMethod")
        if method != "claude.ai":
            raise RuntimeError(
                f"Claude Code CLI would authenticate with '{method}' instead of a claude.ai "
                "subscription login. Run `claude` and log in with your subscription, or set "
                "CLAUDE_CLI_USE_API_KEY=1 to allow other credentials."
            )
        return f"claude.ai subscription ({status.get('subscriptionType', 'unknown plan')})"

    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from a prompt"""
        return await self.generate_with_context(
            system_message=self.system_message,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )

    async def generate_with_context(
        self, system_message: str, messages: List[Dict[str, str]], **kwargs
    ) -> str:
        """Generate text using a system message and conversational context"""
        prompt = self._format_messages(messages)
        retries = kwargs.get("retries", self.retries)
        retry_delay = kwargs.get("retry_delay", self.retry_delay)
        timeout = kwargs.get("timeout", self.timeout)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)

        for attempt in range(retries + 1):
            try:
                return await self._call_cli(
                    system_message, prompt, timeout, max_tokens, reasoning_effort
                )
            except asyncio.TimeoutError:
                if attempt < retries:
                    logger.warning(f"Timeout on attempt {attempt + 1}/{retries + 1}. Retrying...")
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with timeout")
                    raise
            except Exception as e:
                if attempt < retries:
                    logger.warning(
                        f"Error on attempt {attempt + 1}/{retries + 1}: {str(e)}. Retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"All {retries + 1} attempts failed with error: {str(e)}")
                    raise

    @staticmethod
    def _format_messages(messages: List[Dict[str, str]]) -> str:
        """Flatten a chat history into the single prompt `claude -p` takes"""
        if len(messages) == 1:
            return messages[0]["content"]
        return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)

    def _build_command(self, system_prompt_path: Optional[str], reasoning_effort: Optional[str]):
        cmd = [
            self.cli_path,
            "-p",
            "--model",
            str(self.model),
            "--output-format",
            "json",
            # A plain completion: no tools, MCP servers, skills, saved session, or user, project
            # and local settings files (settings managed by an organization still apply)
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
        ]
        if system_prompt_path:
            cmd += ["--system-prompt-file", system_prompt_path]
        if reasoning_effort:
            cmd += ["--effort", str(reasoning_effort)]
        return cmd

    async def _call_cli(
        self,
        system_message: Optional[str],
        prompt: str,
        timeout: Optional[float],
        max_tokens: Optional[int],
        reasoning_effort: Optional[str],
    ) -> str:
        """Run one `claude -p` call and return the response text"""
        env = self._child_env()
        if max_tokens:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
        if reasoning_effort:
            # An inherited CLAUDE_CODE_EFFORT_LEVEL would otherwise win over --effort
            env["CLAUDE_CODE_EFFORT_LEVEL"] = str(reasoning_effort)

        system_prompt_path = None
        proc = None
        try:
            if system_message:
                # A file, since the prompt can be longer than one argument may be
                fd, system_prompt_path = tempfile.mkstemp(
                    prefix="system-", suffix=".txt", dir=self.workdir
                )
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(system_message)

            proc = await asyncio.create_subprocess_exec(
                *self._build_command(system_prompt_path, reasoning_effort),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.workdir,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")), timeout=timeout
            )
        finally:
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
            if system_prompt_path and os.path.exists(system_prompt_path):
                os.unlink(system_prompt_path)

        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()

        try:
            result = json.loads(out)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"claude exited with code {proc.returncode} and no JSON result: "
                f"{(err or out)[:500]}"
            )

        text = result.get("result")
        if proc.returncode != 0 or result.get("is_error") or not text:
            raise RuntimeError(
                f"claude call failed (exit code {proc.returncode}, "
                f"{result.get('subtype')}): {str(text or err)[:500]}"
            )
        if result.get("stop_reason") == "max_tokens":
            logger.warning(
                f"Claude CLI response for {self.model} was cut off at the output token limit"
            )

        usage = result.get("usage") or {}
        prompt_tokens = (
            usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
        )
        completion_tokens = usage.get("output_tokens", 0)
        logger.info(
            f"Token Usage - Model: {self.model}, "
            f"Prompt: {prompt_tokens}, "
            f"Completion: {completion_tokens}, "
            f"Total: {prompt_tokens + completion_tokens}"
        )
        logger.debug(f"Claude CLI response: {text}")
        return text
