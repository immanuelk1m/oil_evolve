"""
Python interpreter for executing code snippets via subprocess.
- Executes code in a separate Python process (avoids CUDA/fork issues).
- Captures stdout/stderr, exceptions and stack traces, execution time limit.
- Supports multiple parallel slots (max_parallel_run) with CPU pinning.
- Each candidate runs in its own process group, so a timeout also stops the worker/GPU processes it started.
- The candidate writes its submission to $HARF_OUT_SUBMISSION (harf_runtime.finish), set per node here.
"""

import logging
import os
import re
import signal
import sys
import threading
import time
import traceback
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import Lock
from pathlib import Path

import humanize
from dataclasses_json import DataClassJsonMixin

logger = logging.getLogger("MLEvolve")

_TRACEBACK_FRAME = re.compile(r'File "([^"]+)", line (\d+)(?:, in (.+))?')


def _kill(proc: subprocess.Popen, first_signal: int = signal.SIGTERM, grace: float = 2.0) -> None:
    """Signal the candidate's whole process group (its CPU workers and GPU processes too), then SIGKILL it."""
    try:
        os.killpg(proc.pid, first_signal)
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def submission_file(workspace_dir: Path | str, node_id) -> Path:
    """Where a node's submission lives (written by the candidate, read by the result parser)."""
    return Path(workspace_dir) / "submission" / f"submission_{node_id}.csv"

@dataclass
class ExecutionResult(DataClassJsonMixin):
    """
    Result of executing a code snippet in the interpreter.
    Contains the output, execution time, and exception information.
    """

    term_out: list[str]
    exec_time: float
    exc_type: str | None
    exc_info: dict | None = None
    exc_stack: list[tuple] | None = None


def syntax_error_result(code: str) -> ExecutionResult | None:
    """ExecutionResult describing a compile error in `code` (as Python would report it), else None."""
    try:
        compile(code, "runfile.py", "exec")
    except (SyntaxError, ValueError) as exc:  # ValueError: source contains null bytes
        tb = "".join(traceback.format_exception_only(type(exc), exc))
        return ExecutionResult(
            term_out=[f"Traceback (most recent call last):\n{tb}"],
            exec_time=0.0,
            exc_type=type(exc).__name__,
            exc_info={"msg": str(exc), "lineno": getattr(exc, "lineno", None)},
            exc_stack=[],
        )
    return None


class Interpreter:
    def __init__(
        self,
        working_dir: Path | str,
        timeout: int = 3600,
        agent_file_name: str = "runfile.py",
        max_parallel_run: int = 3,
        cfg=None,
        **kwargs,
    ):
        """
        Executes Python code in subprocess(es). No fork/multiprocessing.Process to avoid CUDA issues.

        Args:
            working_dir: working directory of the agent
            timeout: timeout per code execution (seconds)
            agent_file_name: base name for runfile (actual names are runfile_0.py, ...)
            max_parallel_run: max concurrent execution slots
            cfg: config (cpu_number, agent.search.parallel_search_num)
        """
        self.working_dir = Path(working_dir).resolve()
        assert self.working_dir.exists(), f"Working directory {self.working_dir} does not exist"
        self.timeout = timeout
        self.max_parallel_run = (
            cfg.agent.search.parallel_search_num if (cfg and getattr(cfg.agent.search, "parallel_search_num", None)) else max_parallel_run
        )
        self.agent_file_name = [f"runfile_{i}.py" for i in range(self.max_parallel_run)]
        self.current_parallel_run = 0
        self.status_map = [0] * self.max_parallel_run
        self.cpu_number = int(cfg.cpu_number) if cfg else 1
        if self.cpu_number < self.max_parallel_run:
            raise ValueError(
                "The maximum level of parallelism exceeds the number of allocated CPU cores; "
                "ensure that each process has at least one CPU core."
            )
        self.lock = Lock()
        self._procs_lock = threading.Lock()
        self._active_procs: dict[int, subprocess.Popen] = {}

    def terminate_all_subprocesses(self) -> None:
        """Terminate all active subprocesses (for graceful Ctrl+C exit)."""
        with self._procs_lock:
            procs = list(self._active_procs.items())
            self._active_procs.clear()
        for slot_id, proc in procs:
            try:
                if proc.poll() is None:
                    _kill(proc)
            except Exception as e:
                logger.warning(f"Error terminating subprocess slot {slot_id}: {e}")

    def run(self, code: str, id, working_dir: str | None = None):
        """
        Execute the provided Python command in a subprocess and return its output.

        Parameters:
            code: Python code to execute.
            working_dir: Optional per-run working directory.

        Returns:
            ExecutionResult: output, exec_time, exc_type, exc_info, exc_stack.
        """
        compile_result = syntax_error_result(code)
        if compile_result is not None:
            logger.warning("Node %s failed to compile (%s); subprocess skipped", id, compile_result.exc_type)
            return compile_result
        return self._run_subprocess(code=code, id=id, working_dir=working_dir)

    def _claim_slot(self) -> int:
        with self.lock:
            slot = next((i for i, busy in enumerate(self.status_map) if not busy), None)
            if slot is None:
                raise RuntimeError("All execution slots are in use")
            self.status_map[slot] = 1
            self.current_parallel_run += 1
            return slot

    def _release_slot(self, slot: int) -> None:
        with self.lock:
            self.status_map[slot] = 0
            self.current_parallel_run -= 1

    def _slot_cores(self, slot: int, available: set[int]) -> set[int]:
        cores = sorted(available)[:self.cpu_number]
        share = max(1, len(cores) // self.max_parallel_run)
        start = slot * share
        return set(cores[start:start + share]) or {cores[slot % len(cores)]}

    @contextmanager
    def _slot_affinity(self, slot: int):
        available = os.sched_getaffinity(0)
        os.sched_setaffinity(0, self._slot_cores(slot, available))
        try:
            yield
        finally:
            os.sched_setaffinity(0, available)

    @contextmanager
    def probe_slot(self):
        """Reserve a search slot and let the probe subprocess inherit its CPU slice."""
        slot = self._claim_slot()
        try:
            with self._slot_affinity(slot):
                yield slot
        finally:
            self._release_slot(slot)

    def _run_subprocess(self, code: str, id, working_dir: str | None = None):
        """
        Execute code via subprocess (avoids CUDA fork issues).
        Aligned with multiprocessing mode for consistency.
        """
        logger.info("REPL is executing code via subprocess")
        logger.info(f"Current running process: {self.current_parallel_run}")
        process_id = self._claim_slot()

        start_time = time.time()
        runfile_path = None
        proc = None
        
        try:
            run_wd = Path(working_dir).resolve() if working_dir is not None else self.working_dir
            child_env = {**os.environ, "PYTHONUNBUFFERED": "1",
                         "HARF_OUT_SUBMISSION": str(submission_file(run_wd, id))}
            runfile_path = run_wd / self.agent_file_name[process_id]
            run_wd.mkdir(parents=True, exist_ok=True)
            with open(runfile_path, "w") as f:
                f.write(code)

            cmd = [sys.executable, str(runfile_path)]
            with self._slot_affinity(process_id):
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(run_wd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    env=child_env,
                    start_new_session=True,
                )
            with self._procs_lock:
                self._active_procs[process_id] = proc

            exc_type = None
            exc_info = {}
            exc_stack = []
            
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
                exec_time = time.time() - start_time
                
                if proc.returncode != 0:
                    exc_type = "RuntimeError"
                    exc_info = {}
                    exc_stack = []
                    
                    if stderr:
                        stderr_text = stderr
                        exc_patterns = [
                            ("KeyboardInterrupt", "KeyboardInterrupt"),
                            ("TimeoutError", "TimeoutError"),
                            ("CUDA", "RuntimeError"),
                            ("cuda", "RuntimeError"),
                            ("ValueError", "ValueError"),
                            ("TypeError", "TypeError"),
                            ("AttributeError", "AttributeError"),
                            ("KeyError", "KeyError"),
                            ("IndexError", "IndexError"),
                            ("FileNotFoundError", "FileNotFoundError"),
                            ("ImportError", "ImportError"),
                            ("AssertionError", "AssertionError"),
                            ("NameError", "NameError"),
                            ("RuntimeError", "RuntimeError"),
                        ]
                        
                        for pattern, exc_name in exc_patterns:
                            if pattern in stderr_text:
                                exc_type = exc_name
                                break
                        
                        stderr_lines = stderr_text.splitlines()
                        for frame in _TRACEBACK_FRAME.finditer(stderr_text):
                            filename, line_num, func_name = frame.groups()
                            exc_stack.append((os.path.basename(filename), int(line_num), (func_name or "").strip(), ""))

                        for line in reversed(stderr_lines):
                            line = line.strip()
                            if line and not line.startswith("File") and not line.startswith("Traceback"):
                                if ":" in line:
                                    parts = line.split(":", 1)
                                    if len(parts) == 2:
                                        exc_info["message"] = parts[1].strip()
                                    break
            except subprocess.TimeoutExpired:
                logger.warning("Subprocess timeout, sending SIGINT to its process group...")
                _kill(proc, signal.SIGINT)
                stdout, stderr = proc.communicate()
                
                exec_time = time.time() - start_time
                exc_type = "TimeoutError"
                exc_info = {}
                exc_stack = []
            
            output: list[str] = []
            if stdout:
                output.extend(stdout.splitlines(keepends=True))
            if stderr:
                output.extend(stderr.splitlines(keepends=True))
            if not output:
                output = [""]
            if output and output[-1] and not output[-1].endswith("\n"):
                output.append("\n")

            if exc_type == "TimeoutError":
                output.append(
                    f"Execution time: TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
                )
            else:
                output.append(
                    f"Execution time: {humanize.naturaldelta(exec_time)} seconds (time limit is {humanize.naturaldelta(self.timeout)})."
                )
            
            return ExecutionResult(output, exec_time, exc_type, exc_info, exc_stack)
            
        except Exception as e:
            logger.error(f"Error in _run_subprocess: {e}")
            error_trace = traceback.format_exc()
            logger.error(error_trace)
            
            exec_time = time.time() - start_time if start_time else 0
            return ExecutionResult(
                term_out=[f"Subprocess execution error: {str(e)}", error_trace],
                exec_time=exec_time,
                exc_type="RuntimeError",
                exc_info={"error": str(e)},
                exc_stack=[],
            )
        finally:
            if process_id is not None:
                with self._procs_lock:
                    self._active_procs.pop(process_id, None)
            if proc is not None:
                try:
                    if proc.poll() is None:
                        logger.warning(f"Subprocess {process_id} still running, terminating...")
                    # the candidate may have exited while its worker/GPU processes linger: clear the group
                    _kill(proc)
                except Exception as e:
                    logger.warning(f"Error cleaning up subprocess {process_id}: {e}")
            
            try:
                if runfile_path and runfile_path.exists():
                    os.remove(runfile_path)
            except Exception as e:
                logger.warning(f"Failed to remove runfile after subprocess execution: {e}")
            
            self._release_slot(process_id)


