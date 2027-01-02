"""Measure the installed V5.4 CLI on an existing synthetic canonical input.

The harness invokes an explicit ``verirl`` executable as a child process,
samples its peak OS working set (PeakWorkingSetSize), records wall time and
report resources, and verifies input/output hashes. It uses no repository
VeriRL import for timing or arithmetic.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--json", dest="json_path", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--eps", default="0.0001")
    parser.add_argument("--std-ddof", default="1")
    parser.add_argument("--sample-interval-seconds", type=float, default=0.02)
    return parser.parse_args()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _ProcessEntry32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class _WindowsTreeWorkSet:
    """Sample the working set of a console launcher and its Python child."""

    def __init__(self, pid: int) -> None:
        if os.name != "nt":
            raise RuntimeError("Windows helper used on a non-Windows host")
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessEntry32W),
        ]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessEntry32W),
        ]
        kernel32.Process32NextW.restype = wintypes.BOOL
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        self._kernel32 = kernel32
        self._psapi = psapi
        self._handles: dict[int, int] = {}
        handle = kernel32.OpenProcess(0x0010 | 0x1000, False, pid)
        if not handle:
            raise OSError(ctypes.get_last_error(), "OpenProcess failed")
        self._handles[pid] = handle

    def _add_descendants(self) -> None:
        snapshot = self._kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
        invalid = ctypes.c_void_p(-1).value
        if not snapshot or snapshot == invalid:
            return
        children: dict[int, list[int]] = {}
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(entry)
            if self._kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
                while True:
                    children.setdefault(int(entry.th32ParentProcessID), []).append(
                        int(entry.th32ProcessID)
                    )
                    if not self._kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                        break
        finally:
            self._kernel32.CloseHandle(snapshot)
        pending = list(self._handles)
        while pending:
            parent = pending.pop()
            for child in children.get(parent, []):
                if child in self._handles:
                    continue
                handle = self._kernel32.OpenProcess(0x0010 | 0x1000, False, child)
                if handle:
                    self._handles[child] = handle
                    pending.append(child)

    def working_set_bytes(self) -> int:
        self._add_descendants()
        total = 0
        for handle in list(self._handles.values()):
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if self._psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                total += int(counters.WorkingSetSize)
        return total

    def close(self) -> None:
        for handle in self._handles.values():
            self._kernel32.CloseHandle(handle)
        self._handles.clear()


def _run_and_measure(
    command: list[str],
    *,
    log_path: Path,
    sample_interval: float,
) -> tuple[int, float, int | None, int]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    samples = 0
    peak = 0
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
        started = time.perf_counter()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        helper: _WindowsTreeWorkSet | None = None
        try:
            if os.name == "nt":
                helper = _WindowsTreeWorkSet(process.pid)
            while process.poll() is None:
                if helper is not None:
                    peak = max(peak, helper.working_set_bytes())
                    samples += 1
                time.sleep(sample_interval)
            peak = max(peak, helper.working_set_bytes()) if helper is not None else peak
            process.wait()
            elapsed = time.perf_counter() - started
        finally:
            if helper is not None:
                helper.close()
            if process.poll() is None:
                process.kill()
                process.wait()
    if os.name != "nt":
        import resource

        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak = int(rss * (1 if sys.platform == "darwin" else 1024))
    return int(process.returncode), elapsed, (peak if peak else None), samples


def main() -> int:
    args = _args()
    cli = args.cli.resolve()
    input_path = args.input.resolve()
    html_path = args.html.resolve()
    json_path = args.json_path.resolve()
    if not cli.is_file() or not input_path.is_file():
        raise SystemExit("CLI and input must be existing files.")
    if html_path.exists() or json_path.exists():
        raise SystemExit("Output report targets must not already exist for this measurement.")
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    before = {
        "sha256": _sha(input_path),
        "bytes": input_path.stat().st_size,
    }
    command = [
        str(cli),
        "stream",
        str(input_path),
        "--out",
        str(html_path),
        "--json",
        str(json_path),
        "--eps",
        args.eps,
        "--std-ddof",
        args.std_ddof,
    ]
    exit_code, elapsed, peak_bytes, samples = _run_and_measure(
        command,
        log_path=args.log.resolve(),
        sample_interval=args.sample_interval_seconds,
    )
    after = {
        "sha256": _sha(input_path),
        "bytes": input_path.stat().st_size,
    }
    if exit_code != 0 or not html_path.is_file() or not json_path.is_file():
        raise SystemExit(f"CLI failed: exit={exit_code}; see {args.log}")
    if before != after:
        raise SystemExit("Input changed during measurement.")
    report = json.loads(json_path.read_text(encoding="utf-8"))
    version = subprocess.run(
        [str(cli), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    ).stdout.strip()
    payload: dict[str, Any] = {
        "schema_version": "verirl.benchmark.v5.4",
        "synthetic": True,
        "scope": (
            "Fresh subprocess of the explicit installed CLI stream command; one run per "
            "size, default filesystem cache, no CPU pinning; peak working set of the "
            "launched Windows process tree sampled while the command runs."
        ),
        "cli": str(cli),
        "cli_version": version,
        "input": str(input_path),
        "input_bytes": before["bytes"],
        "input_sha256": before["sha256"],
        "input_unchanged": before == after,
        "exit_code": exit_code,
        "wall_seconds": elapsed,
        "throughput_records_per_second": report["total_records"] / elapsed,
        "peak_working_set_bytes": peak_bytes,
        "peak_working_set_mib": (None if peak_bytes is None else peak_bytes / (1024**2)),
        "peak_working_set_sampling": {
            "method": (
                "sum of current WorkingSetSize for the launcher and recursively discovered "
                "descendants; GetProcessMemoryInfo, Windows Toolhelp32"
                if os.name == "nt"
                else "getrusage"
            ),
            "interval_seconds": args.sample_interval_seconds,
            "samples": samples,
        },
        "records": report["total_records"],
        "groups": report["total_groups"],
        "steps": report["num_steps"],
        "audit_verdict": report["audit"]["verdict"],
        "audit_passed": report["audit"]["passed"],
        "integrity_status": report["integrity"]["status"],
        "integrity_reasons": report["integrity"]["reasons"],
        "gate_status": report["gates"]["status"],
        "temporary_disk_peak_bytes": report["resources"]["temporary_disk_peak_bytes"],
        "temporary_files_created": report["resources"]["temporary_files_created"],
        "parse_seconds": report["resources"]["parse_seconds"],
        "compute_seconds": report["resources"]["compute_seconds"],
        "html": str(html_path),
        "html_bytes": html_path.stat().st_size,
        "html_sha256": _sha(html_path),
        "json": str(json_path),
        "json_bytes": json_path.stat().st_size,
        "json_sha256": _sha(json_path),
        "groups_displayed": report["groups_displayed"],
        "candidate_rows_displayed": report["candidate_rows_displayed"],
        "privacy_mode": (
            "sanitized_samples" if report["privacy"]["include_samples"] else "responses_hidden"
        ),
        "config": report["config"],
        "limits": report["limits"],
        "environment": {
            "platform": platform.platform(),
            "python_for_harness": sys.version.split()[0],
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "processor": platform.processor(),
            "physical_memory_bytes": _physical_memory_bytes(),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"records={payload['records']} wall={elapsed:.4f}s "
        f"throughput={payload['throughput_records_per_second']:.1f}/s "
        f"peak_ws={payload['peak_working_set_mib']:.2f} MiB "
        f"temp_disk={payload['temporary_disk_peak_bytes']} "
        f"html={payload['html_bytes']} bytes json={payload['json_bytes']} bytes"
    )
    return 0


def _physical_memory_bytes() -> int | None:
    if os.name != "nt":
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            pages = os.sysconf("SC_PHYS_PAGES")
            return int(page * pages)
        except (AttributeError, ValueError, OSError):
            return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys)


if __name__ == "__main__":
    raise SystemExit(main())
