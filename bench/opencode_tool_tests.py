#!/usr/bin/env python3
"""OpenCode & Tekken v15 tool-calling readiness harness for Mistral 5 Flash on TensorFold.

Delegates directly to upstream ``tensorfold_testkit.tool_call_check`` (both ``stream=false`` and
``stream=true`` OpenAI tool-call matrix, Tekken v15 leaked-control-token checks, and optional
3-task real ``opencode run`` E2E coding smoke suite in an isolated temp directory).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tensorfold_testkit.mock.server import Mock
from tensorfold_testkit.tool_call_check import ToolCallConfig, run_tool_call_check


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run OpenCode & OpenAI tool-calling readiness checks.")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible server base URL")
    p.add_argument("--model", default="mistral5-flash", help="Served model name (default: mistral5-flash)")
    p.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per probe (default: 512)")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds (default: 180)")
    p.add_argument("--with-opencode", action="store_true", help="Also run real opencode CLI 3-task smoke suite")
    p.add_argument("--require-opencode", action="store_true", help="Fail if opencode CLI is absent or fails")
    p.add_argument("--mock", action="store_true", help="Run against the local testkit stand-in server, no GPU")
    p.add_argument("--fault", help="With --mock: plant a stand-in server fault (e.g. tools)")
    p.add_argument("--out", type=Path, help="Optional JSON output path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = ToolCallConfig(
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        with_opencode=bool(args.with_opencode or args.require_opencode),
        require_opencode=bool(args.require_opencode),
        mock=args.mock,
    )
    if args.mock:
        with Mock(name=args.model, fault=args.fault, delay=0.002, together_s=0.02, chunk_delay=0.0002) as srv:
            result = run_tool_call_check(srv.url, args.model, cfg)
    else:
        result = run_tool_call_check(args.url, args.model, cfg)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    verdict = "PASS" if result["passed"] else "FAIL"
    print(
        f"opencode_tool_tests: {verdict} "
        f"({result['cases_passed']}/{result['cases_total']} matrix cases, "
        f"opencode={result['opencode'].get('status')}, {result['duration_s']:.2f}s)"
    )
    for err in result.get("failures") or ():
        print(f"  FAIL: {err}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
