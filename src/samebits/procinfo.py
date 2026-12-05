"""Facts about a running process, from macOS: its peak memory, and how it ended.

Peak memory (PREREGISTRATION decision 18) is ``ri_lifetime_max_phys_footprint`` of ``proc_pid_rusage``: the largest
physical footprint the process ever had, the number Activity Monitor calls "Memory". It is read the same way for both
runtimes: from llama-server for GGUF, from the proxy for MLX (and from the proxy in GGUF runs, which is the Python
overhead the MLX number includes).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import signal
import subprocess
from typing import Any

MEASURE = "ri_lifetime_max_phys_footprint"
RUSAGE_INFO_V4 = 4
# struct rusage_info_v4 (<sys/resource.h>): a 16-byte uuid, then 35 uint64 fields in this order
_V4_FIELDS = (
    "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
    "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
    "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
    "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
    "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
    "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time",
)


class _RUsageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in _V4_FIELDS]


def rusage(pid: int) -> dict[str, int] | None:
    """The ``rusage_info_v4`` of a live process of ours, or None (no libproc: not macOS; no such process; refused)."""
    try:
        lib = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib", use_errno=True)
        fn = lib.proc_pid_rusage
    except (OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    info = _RUsageInfoV4()
    if fn(int(pid), RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        return None
    return {name: int(getattr(info, name)) for name in _V4_FIELDS}


def peak_footprint(pid: int) -> int | None:
    """Bytes, or None if it cannot be read."""
    info = rusage(pid)
    return None if info is None else info[MEASURE] or None


def memory_record(model: tuple[str, int], proxy_pid: int | None) -> dict[str, Any]:
    """``run.json`` ``memory``. ``model`` is (what the process is, its pid): the one that holds the model.
    ``proxy_pid`` is the proxy when it is a different process (GGUF runs), else None."""
    name, pid = model
    return {"measure": MEASURE, "model_process": {"process": name, "peak_bytes": peak_footprint(pid)},
            "proxy": None if proxy_pid is None else {"process": "proxy", "peak_bytes": peak_footprint(proxy_pid)}}


def describe_exit(p: subprocess.Popen[Any] | None, wait: float = 0.0) -> str:
    """"running", "exited with code N" or "killed by signal N (SIGNAME)". ``wait`` gives a dying process that long."""
    if p is None:
        return "never started"
    if p.poll() is None and wait > 0:
        try:
            p.wait(wait)
        except subprocess.TimeoutExpired:
            pass
    code = p.poll()
    if code is None:
        return "running"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = "unknown"
        return f"killed by signal {-code} ({name})"
    return f"exited with code {code}"
