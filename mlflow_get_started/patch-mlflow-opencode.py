#!/usr/bin/env python3
"""
Re-apply the @mlflow/opencode session-metadata patch (idempotent).

WHY THIS EXISTS
---------------
`@mlflow/opencode` is stuck at 0.2.0-rc.1 (2026-03-13, never updated) and calls
`core_1.InMemoryTraceManager.getInstance()`. But the shipped `@mlflow/core` 0.2.0
no longer *root-exports* `InMemoryTraceManager`, so that call throws. The throw
happens exactly in the block that writes `mlflow.trace.session`, so opencode
traces land in MLflow WITHOUT a session id and therefore never aggregate into
the MLflow "Chat Sessions" view (Claude Code aggregates fine because its plugin
is fully bundled and immune to this version skew).

THE FIX
-------
Require `InMemoryTraceManager` from its real module
(`@mlflow/core/dist/core/trace_manager`) instead of the package root, and write
the metadata with literal keys (`core_1.TraceMetadataKey.TRACE_SESSION` is also
undefined at root). `updateCurrentTrace` can NOT be used here: the plugin builds
the span with `startSpan` without an active-trace context, so there is no
"current trace" to update — you must look the trace up by `parentSpan.traceId`.

The opencode plugin lives in a cache dir and is OVERWRITTEN whenever opencode
reinstalls/updates the plugin, so re-run this script after any such update.

USAGE
-----
    python3 patch-mlflow-opencode.py          # apply (idempotent; backs up *.orig)
    python3 patch-mlflow-opencode.py --check   # report status, change nothing
                                               # exit 0 = patched, 1 = needs patch
"""
import glob
import os
import sys

# Must match the ORIGINAL (unpatched) block byte-for-byte (4-space base indent).
BROKEN = """    // Set trace metadata
    try {
        const traceManager = core_1.InMemoryTraceManager.getInstance();
        const trace = traceManager.getTrace(parentSpan.traceId);
        if (trace) {
            trace.info.requestPreview = userPrompt.slice(0, MAX_PREVIEW_LENGTH);
            if (finalResponse) {
                trace.info.responsePreview = finalResponse.slice(0, MAX_PREVIEW_LENGTH);
            }
            trace.info.traceMetadata = {
                ...trace.info.traceMetadata,
                [core_1.TraceMetadataKey.TRACE_SESSION]: sessionId,
                [core_1.TraceMetadataKey.TRACE_USER]: process.env.USER || '',
            };
        }
    }
    catch (error) {
        if (DEBUG) {
            console.error('[mlflow] Failed to update trace metadata:', error);
        }
    }"""

FIXED = """    // Set trace metadata
    // PATCH (patch-mlflow-opencode.py): @mlflow/core 0.2.0 does not root-export
    // InMemoryTraceManager, so the original code threw and dropped the session id
    // (no MLflow Chat Session grouping). Require it from its module + literal keys.
    try {
        const { InMemoryTraceManager } = require('@mlflow/core/dist/core/trace_manager');
        const traceManager = InMemoryTraceManager.getInstance();
        const trace = traceManager.getTrace(parentSpan.traceId);
        if (trace) {
            trace.info.requestPreview = userPrompt.slice(0, MAX_PREVIEW_LENGTH);
            if (finalResponse) {
                trace.info.responsePreview = finalResponse.slice(0, MAX_PREVIEW_LENGTH);
            }
            trace.info.traceMetadata = {
                ...trace.info.traceMetadata,
                'mlflow.trace.session': sessionId,
                'mlflow.trace.user': process.env.USER || '',
            };
        }
    }
    catch (error) {
        if (DEBUG) {
            console.error('[mlflow] Failed to update trace metadata:', error);
        }
    }"""

# Presence of this string == already patched.
MARKER = "@mlflow/core/dist/core/trace_manager"

GLOB = os.path.expanduser(
    "~/.cache/opencode/packages/*@mlflow/opencode*/node_modules/"
    "@mlflow/opencode/dist/index.js"
)


def main() -> int:
    check = "--check" in sys.argv
    files = [f for f in glob.glob(GLOB) if not f.endswith(".orig")]
    if not files:
        print("[error] no @mlflow/opencode dist/index.js found under ~/.cache/opencode.")
        print("        Is opencode installed and is '@mlflow/opencode' in opencode.json plugins?")
        return 1

    rc = 0
    for f in files:
        with open(f, encoding="utf-8") as fh:
            src = fh.read()

        if MARKER in src:
            print(f"[ok] already patched: {f}")
            continue
        if BROKEN not in src:
            print(f"[warn] not patched, but the expected original block was NOT found.")
            print(f"       The plugin may have changed; inspect manually: {f}")
            rc = max(rc, 2)
            continue
        if check:
            print(f"[needs-patch] {f}")
            rc = max(rc, 1)
            continue

        bak = f + ".orig"
        if not os.path.exists(bak):
            with open(bak, "w", encoding="utf-8") as bh:
                bh.write(src)
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(src.replace(BROKEN, FIXED, 1))
        print(f"[patched] {f}")
        print(f"          backup: {bak}")
        print("          restart any running opencode session to load the fix.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
