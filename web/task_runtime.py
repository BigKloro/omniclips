"""Stdlib process-tree and worker-thread cancellation helpers for the web bridge."""

from __future__ import annotations

import ctypes
import logging
import os
import signal
import subprocess
import threading
import time
from collections import defaultdict, deque
from typing import Any, Sequence

logger = logging.getLogger("omniclips.web.task_runtime")

MAX_PATH = 260
TH32CS_SNAPPROCESS = 0x00000002
PROCESS_TERMINATE = 0x0001
SYNCHRONIZE = 0x00100000


class TaskCancelledError(BaseException):
    """Raised asynchronously inside worker threads when a task is killed by the user."""


_TASK_CONTEXT = threading.local()
_TASK_PROCESSES_LOCK = threading.Lock()
_TASK_PROCESSES: dict[str, set[subprocess.Popen[Any]]] = defaultdict(set)


def set_current_task_id(task_id: str | None) -> None:
    """Bind the current worker thread to `task_id` for subprocess tracking."""
    _TASK_CONTEXT.task_id = task_id


def get_current_task_id() -> str | None:
    """Return the active `task_id` bound to the current worker thread, if any."""
    return getattr(_TASK_CONTEXT, "task_id", None)


def register_task_process(proc: subprocess.Popen[Any], task_id: str | None = None) -> None:
    """Register a running subprocess under `task_id` (or the current thread's task)."""
    tid = task_id or get_current_task_id()
    if not tid:
        return
    with _TASK_PROCESSES_LOCK:
        _TASK_PROCESSES[tid].add(proc)


def unregister_task_process(proc: subprocess.Popen[Any], task_id: str | None = None) -> None:
    """Remove a finished subprocess from task tracking."""
    tid = task_id or get_current_task_id()
    if not tid:
        with _TASK_PROCESSES_LOCK:
            for bucket in _TASK_PROCESSES.values():
                bucket.discard(proc)
        return
    with _TASK_PROCESSES_LOCK:
        bucket = _TASK_PROCESSES.get(tid)
        if bucket is not None:
            bucket.discard(proc)
            if not bucket:
                _TASK_PROCESSES.pop(tid, None)


def terminate_task_processes(task_id: str) -> list[int]:
    """Terminate all tracked subprocesses (and their descendants) for `task_id`."""
    with _TASK_PROCESSES_LOCK:
        procs = list(_TASK_PROCESSES.get(task_id, ()))
    if not procs:
        return []
    pids_to_kill: list[int] = []
    for proc in procs:
        pid = getattr(proc, "pid", None)
        if pid:
            pids_to_kill.append(int(pid))
            for desc in list_descendant_processes(root_pid=int(pid)):
                pids_to_kill.append(int(desc["pid"]))
    return terminate_process_tree(pids_to_kill)


def run_tracked_subprocess(
    cmd: Sequence[str],
    *,
    capture_output: bool = True,
    text: bool = True,
    encoding: str | None = "utf-8",
    errors: str | None = "replace",
    timeout: float | None = None,
    cwd: Any = None,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess via Popen and register it under the active task_id if present."""
    stdout_pipe = subprocess.PIPE if capture_output else None
    stderr_pipe = subprocess.PIPE if capture_output else None
    proc = subprocess.Popen(
        list(cmd),
        stdout=stdout_pipe,
        stderr=stderr_pipe,
        text=text,
        encoding=encoding if text else None,
        errors=errors if text else None,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
    )
    register_task_process(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except BaseException:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.communicate(timeout=2.0)
        except Exception:
            pass
        raise
    finally:
        unregister_task_process(proc)

    result = subprocess.CompletedProcess(
        args=list(cmd),
        returncode=int(proc.returncode or 0),
        stdout=stdout,
        stderr=stderr,
    )
    if check and result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            result.args,
            output=result.stdout,
            stderr=result.stderr,
        )
    return result


def _enumerate_windows_processes() -> list[tuple[int, int, str]]:
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * MAX_PATH),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    invalid_handle = wintypes.HANDLE(-1).value
    if not snap or snap == invalid_handle:
        return []

    entries: list[tuple[int, int, str]] = []
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = bool(kernel32.Process32FirstW(snap, ctypes.byref(pe)))
        while ok:
            entries.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID), str(pe.szExeFile or "")))
            ok = bool(kernel32.Process32NextW(snap, ctypes.byref(pe)))
    finally:
        kernel32.CloseHandle(snap)
    return entries


def _enumerate_posix_processes() -> list[tuple[int, int, str]]:
    proc = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,comm="],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3.0,
        check=False,
    )
    if proc.returncode != 0:
        return []
    entries: list[tuple[int, int, str]] = []
    for raw_line in (proc.stdout or "").splitlines():
        parts = raw_line.strip().split(None, 2)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        name = parts[2].strip() if len(parts) > 2 else ""
        entries.append((pid, ppid, name))
    return entries


def list_descendant_processes(root_pid: int | None = None) -> list[dict[str, Any]]:
    """Return BFS-ordered descendant processes spawned under `root_pid` (excluding `root_pid`)."""
    target_root = os.getpid() if root_pid is None else int(root_pid)
    try:
        raw_rows = _enumerate_windows_processes() if os.name == "nt" else _enumerate_posix_processes()
    except Exception as exc:
        logger.debug("Process enumeration failed: %s", exc)
        return []

    children_by_parent: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for pid, ppid, name in raw_rows:
        if pid > 0 and pid != ppid:
            children_by_parent[ppid].append((pid, ppid, name))

    descendants: list[dict[str, Any]] = []
    queue: deque[int] = deque([target_root])
    visited: set[int] = {target_root}

    while queue:
        parent = queue.popleft()
        for child_pid, child_ppid, name in children_by_parent.get(parent, ()):
            if child_pid in visited:
                continue
            visited.add(child_pid)
            descendants.append({"pid": child_pid, "parent_pid": child_ppid, "name": name})
            queue.append(child_pid)

    return descendants


def _terminate_windows_pid(pid: int) -> bool:
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, False, int(pid))
    if handle:
        try:
            if kernel32.TerminateProcess(handle, 1):
                kernel32.WaitForSingleObject(handle, 3000)
                return True
            if kernel32.WaitForSingleObject(handle, 100) == 0:
                return True
        finally:
            kernel32.CloseHandle(handle)

    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except OSError:
        return False


def _terminate_posix_pid(pid: int) -> bool:
    target = int(pid)
    try:
        os.kill(target, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except OSError:
        return False

    deadline = time.monotonic() + 0.05
    while time.monotonic() < deadline:
        try:
            os.kill(target, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return True
        time.sleep(0.01)

    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    try:
        os.kill(target, sigkill)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return True


def terminate_process_tree(
    pids: Sequence[int],
    *,
    exclude_pids: set[int] | None = None,
) -> list[int]:
    """Terminate descendant processes in reverse order, refusing self/parent/system PIDs."""
    protected = {0, 1, os.getpid(), os.getppid()}
    if exclude_pids:
        protected.update(int(p) for p in exclude_pids)

    seen: set[int] = set()
    ordered_targets: list[int] = []
    for raw_pid in reversed(list(pids)):
        pid = int(raw_pid)
        if pid <= 1 or pid in protected or pid in seen:
            continue
        seen.add(pid)
        ordered_targets.append(pid)

    killed: list[int] = []
    for pid in ordered_targets:
        ok = _terminate_windows_pid(pid) if os.name == "nt" else _terminate_posix_pid(pid)
        if ok:
            killed.append(pid)
    return killed


def inject_thread_exception(
    thread_id: int,
    exc_type: type[BaseException] = TaskCancelledError,
) -> bool:
    """Asynchronously inject `exc_type` into a Python worker thread via CPython API."""
    tid = int(thread_id)
    if tid <= 0 or tid == threading.get_ident():
        return False

    set_async_exc = ctypes.pythonapi.PyThreadState_SetAsyncExc
    set_async_exc.argtypes = [ctypes.c_ulong, ctypes.py_object]
    set_async_exc.restype = ctypes.c_int

    try:
        res = int(set_async_exc(ctypes.c_ulong(tid), ctypes.py_object(exc_type)))
        if res > 1:
            set_async_exc(ctypes.c_ulong(tid), ctypes.py_object())
            return False
        return res == 1
    except Exception as exc:
        logger.debug("PyThreadState_SetAsyncExc(%s) failed: %s", tid, exc)
        return False
