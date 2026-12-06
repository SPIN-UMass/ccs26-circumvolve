"""
Tests for ClaudeCLILLM in openevolve.llm.claude_cli, run against a fake `claude` executable
"""

import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from dataclasses import asdict
from unittest.mock import patch

from openevolve.config import Config, LLMModelConfig
from openevolve.llm.claude_cli import ClaudeCLILLM
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.llm.openai import OpenAILLM

FAKE_CLAUDE = """#!{python}
import json, os, sys, time

args = sys.argv[1:]
has_key = "ANTHROPIC_API_KEY" in os.environ or "ANTHROPIC_AUTH_TOKEN" in os.environ
if args[:2] == ["auth", "status"]:
    method = "api_key" if has_key else os.environ.get("FAKE_CLAUDE_AUTH", "claude.ai")
    print(json.dumps({{
        "loggedIn": method != "none",
        "authMethod": method,
        "subscriptionType": "team",
    }}))
    sys.exit(0)
prompt = sys.stdin.read()
system = ""
if "--system-prompt-file" in args:
    with open(args[args.index("--system-prompt-file") + 1]) as f:
        system = f.read()
with open(os.environ["FAKE_CLAUDE_RECORD"], "a") as f:
    f.write(json.dumps({{
        "args": args,
        "prompt": prompt,
        "system": system,
        "cwd": os.getcwd(),
        "has_key": has_key,
        "max_output_tokens": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"),
    }}) + "\\n")

mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "hang":
    time.sleep(30)
if mode == "fail_once":
    with open(os.environ["FAKE_CLAUDE_RECORD"]) as f:
        if len(f.readlines()) == 1:
            mode = "error"
if mode == "error":
    print(json.dumps({{"is_error": True, "subtype": "error_during_execution", "result": "boom"}}))
    sys.exit(1)
if mode == "garbage":
    print("not json")
    sys.exit(0)
sys.stderr.write("a warning on stderr\\n")
print(json.dumps({{
    "is_error": False,
    "subtype": "success",
    "result": "echo: " + prompt,
    "usage": {{"input_tokens": 3, "cache_read_input_tokens": 7, "output_tokens": 5}},
}}))
"""


class TestClaudeCLILLM(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = os.path.join(self.tmp.name, "claude")
        with open(self.fake, "w") as f:
            f.write(FAKE_CLAUDE.format(python=sys.executable))
        os.chmod(self.fake, os.stat(self.fake).st_mode | stat.S_IEXEC)
        self.record = os.path.join(self.tmp.name, "record.jsonl")
        self.set_env(CLAUDE_CLI_PATH=self.fake, FAKE_CLAUDE_RECORD=self.record)
        for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CLI_USE_API_KEY"):
            os.environ.pop(var, None)

    def set_env(self, **values):
        patcher = patch.dict(os.environ, values)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_llm(self, **overrides):
        cfg = dict(
            name="sonnet",
            provider="claude_cli",
            system_message="be brief",
            max_tokens=32000,
            timeout=20,
            retries=0,
            retry_delay=0,
        )
        cfg.update(overrides)
        return ClaudeCLILLM(LLMModelConfig(**cfg))

    def calls(self):
        with open(self.record) as f:
            return [json.loads(line) for line in f]

    def test_generate_passes_prompt_system_and_flags(self):
        llm = self.make_llm(reasoning_effort="low")
        result = asyncio.run(
            llm.generate_with_context("you evolve code", [{"role": "user", "content": "hello"}])
        )
        self.assertEqual(result, "echo: hello")

        call = self.calls()[0]
        self.assertEqual(call["prompt"], "hello")
        self.assertEqual(call["system"], "you evolve code")
        self.assertEqual(call["max_output_tokens"], "32000")
        self.assertEqual(os.path.realpath(call["cwd"]), os.path.realpath(llm.workdir))
        args = call["args"]
        self.assertEqual(args[args.index("--model") + 1], "sonnet")
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--effort") + 1], "low")
        self.assertIn("-p", args)
        self.assertEqual(os.listdir(llm.workdir), [])

    def test_generate_uses_configured_system_message(self):
        llm = self.make_llm()
        asyncio.run(llm.generate("hi"))
        self.assertEqual(self.calls()[0]["system"], "be brief")

    def test_multiple_messages_are_flattened(self):
        llm = self.make_llm()
        asyncio.run(
            llm.generate_with_context(
                "sys",
                [
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "two"},
                    {"role": "user", "content": "three"},
                ],
            )
        )
        self.assertEqual(
            self.calls()[0]["prompt"], "[user]\none\n\n[assistant]\ntwo\n\n[user]\nthree"
        )

    def test_error_result_raises(self):
        self.set_env(FAKE_CLAUDE_MODE="error")
        llm = self.make_llm()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            asyncio.run(llm.generate("hi"))

    def test_non_json_output_raises(self):
        self.set_env(FAKE_CLAUDE_MODE="garbage")
        llm = self.make_llm()
        with self.assertRaisesRegex(RuntimeError, "no JSON result"):
            asyncio.run(llm.generate("hi"))

    def test_retries_after_error(self):
        self.set_env(FAKE_CLAUDE_MODE="fail_once")
        llm = self.make_llm(retries=1)
        self.assertEqual(asyncio.run(llm.generate("hi")), "echo: hi")
        self.assertEqual(len(self.calls()), 2)

    def test_timeout_kills_process(self):
        self.set_env(FAKE_CLAUDE_MODE="hang")
        llm = self.make_llm(timeout=1)
        with self.assertRaises(asyncio.TimeoutError):
            asyncio.run(llm.generate("hi"))

    def test_api_key_is_kept_from_cli_by_default(self):
        self.set_env(ANTHROPIC_API_KEY="sk-test", ANTHROPIC_AUTH_TOKEN="token")
        llm = self.make_llm()
        asyncio.run(llm.generate("hi"))
        self.assertFalse(self.calls()[0]["has_key"])

    def test_api_key_is_passed_when_asked_for(self):
        self.set_env(ANTHROPIC_API_KEY="sk-test", CLAUDE_CLI_USE_API_KEY="1")
        llm = self.make_llm()
        asyncio.run(llm.generate("hi"))
        self.assertTrue(self.calls()[0]["has_key"])

    def test_not_logged_in_raises(self):
        self.set_env(FAKE_CLAUDE_AUTH="none")
        with self.assertRaisesRegex(RuntimeError, "not logged in"):
            self.make_llm()

    def test_non_subscription_login_raises(self):
        self.set_env(FAKE_CLAUDE_AUTH="console")
        with self.assertRaisesRegex(RuntimeError, "instead of a claude.ai subscription"):
            self.make_llm()

    def test_missing_cli_raises(self):
        self.set_env(CLAUDE_CLI_PATH=os.path.join(self.tmp.name, "no-such-claude"))
        with self.assertRaisesRegex(RuntimeError, "Claude Code CLI not found"):
            self.make_llm()


class TestProviderSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fake = os.path.join(tmp.name, "claude")
        with open(fake, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
        patcher = patch.dict(os.environ, {"CLAUDE_CLI_PATH": fake})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_ensemble_picks_client_per_model(self):
        ensemble = LLMEnsemble(
            [
                LLMModelConfig(name="sonnet", provider="claude_cli"),
                LLMModelConfig(name="gpt-5.1", api_key="test", api_base="http://test"),
            ]
        )
        self.assertIsInstance(ensemble.models[0], ClaudeCLILLM)
        self.assertIsInstance(ensemble.models[1], OpenAILLM)

    def test_unknown_provider_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown LLM provider"):
            LLMEnsemble([LLMModelConfig(name="x", provider="nope")])

    def test_llm_level_provider_applies_to_all_models(self):
        config = Config.from_dict(
            {"llm": {"provider": "claude_cli", "models": [{"name": "sonnet"}, {"name": "opus"}]}}
        )
        self.assertEqual([m.provider for m in config.llm.models], ["claude_cli", "claude_cli"])
        self.assertEqual(config.llm.evaluator_models[0].provider, "claude_cli")
        # No API key is needed, and the field survives the round trip to worker processes
        rebuilt = LLMModelConfig(**asdict(config.llm.models[0]))
        self.assertIsInstance(LLMEnsemble([rebuilt]).models[0], ClaudeCLILLM)

    def test_model_level_provider_overrides_llm_level(self):
        config = Config.from_dict(
            {
                "llm": {
                    "provider": "claude_cli",
                    "models": [{"name": "gpt-5.1", "provider": "openai"}, {"name": "sonnet"}],
                }
            }
        )
        self.assertEqual([m.provider for m in config.llm.models], ["openai", "claude_cli"])


if __name__ == "__main__":
    unittest.main()
