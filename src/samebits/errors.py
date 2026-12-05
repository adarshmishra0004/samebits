"""Errors every layer shares: what counts as an *infrastructure* failure, and how an adapter reports it.

CLAUDE.md rule 5: only infrastructure failures (a crash, a timeout, out of memory, a lost connection, a refused
budget) may be retried, and never because of what the model said. They must also never be *scored*: a run that
hit one is thrown away and redone, it does not become a model failure.

A subprocess adapter reports one by exiting with :data:`EX_TEMPFAIL` (75, ``sysexits.h``'s "temporary failure").
The runner then retries the cell, logs the retry in ``run.json`` and never closes or ledgers the failed attempt.

One failure must NOT be retried: a refused budget (``gemini.BudgetExceeded``). Retrying cannot help and every attempt
would only re-run the model for nothing. The adapter exits with :data:`EX_FATAL` (76, "fatal: stop the batch"); the
runner stops the whole batch at once: no retry, no ledger line, a message that names the cap.
"""
from __future__ import annotations

import sys
from typing import Any, Callable

EX_TEMPFAIL = 75   # infrastructure failure: retry the cell
EX_FATAL = 76      # fatal: stop the whole batch (a refused budget); never retried


class InfrastructureError(RuntimeError):
    """A crash, timeout, lost connection or refused budget that has nothing to do with the model's answer."""


class BatchStop(RuntimeError):
    """The whole batch must stop now: no retry, no further cell (a refused budget). Its message names the cause
    (for the budget: the cap). An adapter exits with 76 for it; the runner turns it into ``BatchAborted``."""


class InfrastructureAbort(BaseException):
    """Raised inside a third-party benchmark loop that swallows ``Exception`` (BFCL records "Error during
    inference" as the model's answer; tau2 may wrap errors). Deriving from ``BaseException`` lets it pass those
    handlers and abort the whole adapter at once. The adapter turns it into :class:`InfrastructureError`."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"   # the proxy's 400 error type; tau2's own termination reason


class ContextWindowExceeded(RuntimeError):
    """A BFCL or tau2 conversation outgrew its benchmark's registered context window (Decision 15; deviation of
    2026-12-05, PREREGISTRATION §8). A model outcome, not a harness bug: the conversation grew from the model's own
    turns and the tool outputs it asked for. The item ends there and is scored as failed, as official BFCL does
    for any inference error. An ordinary ``Exception``, so BFCL's own loop records it as the item's answer."""


class HarnessAbort(BaseException):
    """A harness bug inside a benchmark loop that swallows ``Exception`` (for example the proxy answering 400:
    a prompt the template cannot render, a context that does not fit). It must stop the adapter at once and
    must never be scored as the model's failure. Not an infrastructure failure: retrying cannot help (exit 1)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _chain(exc: BaseException):
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def is_fatal_exception(exc: BaseException) -> bool:
    """True if the batch must stop at once: a refused budget (``BudgetExceeded``) or an explicit :class:`BatchStop`."""
    try:
        from . import gemini

        budget: type = gemini.BudgetExceeded
    except ImportError:  # pragma: no cover
        budget = BatchStop
    return any(isinstance(e, (BatchStop, budget)) for e in _chain(exc))


def is_infrastructure_exception(exc: BaseException) -> bool:
    """True for an exception that is about the machinery, never about what the model answered. A fatal one
    (:func:`is_fatal_exception`) is not infrastructure: it is never retried.

    Looks at the whole ``__cause__`` / ``__context__`` chain, because benchmark libraries often re-raise
    (``raise RuntimeError(...) from e``) around a lost connection.
    """
    if is_fatal_exception(exc):
        return False
    return any(_is_infra_one(e) for e in _chain(exc))


def _is_infra_one(exc: BaseException) -> bool:
    if isinstance(exc, (InfrastructureError, InfrastructureAbort, TimeoutError, ConnectionError, MemoryError)):
        return True
    # imported lazily: this module must import in every venv
    try:
        import httpx

        if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
            return True
    except ImportError:  # pragma: no cover
        pass
    try:
        from . import gemini

        if isinstance(exc, gemini.GeminiError):    # incl. KeyNotFound, network and HTTP errors (BudgetExceeded is fatal)
            return True
    except ImportError:  # pragma: no cover
        pass
    try:
        import openai

        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return True
    except ImportError:
        pass
    return False


def exit_code_for(exc: BaseException) -> int:
    """76 for a fatal stop (budget), 75 for an infrastructure failure, 1 for anything else (a bug)."""
    if is_fatal_exception(exc):
        return EX_FATAL
    return EX_TEMPFAIL if is_infrastructure_exception(exc) else 1


def run_adapter_main(main: Callable[[], Any]) -> None:
    """Run an adapter's ``main()`` and map failures to exit codes: 76 fatal (stop the batch), 75 infrastructure
    (retry the cell), 1 harness bug. Any other exception propagates unchanged (a bug: a traceback, no retry)."""
    try:
        main()
    except HarnessAbort as e:
        print(f"HARNESS ERROR: {e.reason}", file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    except (Exception, InfrastructureAbort) as e:
        if is_fatal_exception(e):
            print(f"FATAL, STOP THE BATCH: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            raise SystemExit(EX_FATAL) from None
        if isinstance(e, InfrastructureAbort) or is_infrastructure_exception(e):
            print(f"INFRASTRUCTURE FAILURE: {getattr(e, 'reason', None) or f'{type(e).__name__}: {e}'}", file=sys.stderr, flush=True)
            raise SystemExit(EX_TEMPFAIL) from None
        raise
