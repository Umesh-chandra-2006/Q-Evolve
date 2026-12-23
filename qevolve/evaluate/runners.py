"""Serve one model file on its own runtime and get greedy answers from it.

Both runtimes are reached through the same OpenAI-compatible chat API, and the server applies the
model's own chat template.
"""

import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar
from urllib import error, request

from qevolve.contracts import Format
from qevolve.quantize.gguf import LLAMA_CPP, LLAMA_CPP_COMMIT

Runtime = Literal["vllm", "llama.cpp"]
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

RUNTIMES: dict[Format, Runtime] = {
    "fp16_st": "vllm",
    "awq_w4a16": "vllm",
    "w8a8": "vllm",
    "fp16_gguf": "llama.cpp",
    "q8_0": "llama.cpp",
    "q4_k_m": "llama.cpp",
    "q4_0": "llama.cpp",
}

# Greedy decoding, spelled out per runtime. temperature=0 alone is not enough: both runtimes take
# defaults such as a repetition penalty from the model's files, and that changes greedy answers.
GREEDY: dict[Runtime, dict[str, Any]] = {
    "vllm": {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    },
    # With temperature as the only sampler, no penalty or filter runs.
    "llama.cpp": {"temperature": 0.0, "samplers": ["temperature"], "cache_prompt": False},
}

MODEL_NAME = "model"  # the name each server gives the file it serves
CONTEXT = 4096  # tokens per request, prompt included
TOP_LOGPROBS = 20  # for the choice between answer letters
PROMPT_LOGPROBS = 100  # for the KL estimate; servers must allow it, because the default is 20
PARALLEL: dict[Runtime, int] = {"vllm": 64, "llama.cpp": 8}  # requests in flight

_BUILD_COMMIT = re.compile(r"\bcommit ([0-9a-f]{7,40})\)")
# Skip any system proxy: the servers are on this machine.
_LOCAL = request.build_opener(request.ProxyHandler({}))


def post_json(url: str, body: dict[str, Any], server: str, timeout: float = 600.0) -> Any:
    """Post JSON to a local server and return its JSON reply; `server` names it in errors."""
    call = request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with _LOCAL.open(call, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as err:  # its body can repeat the prompt, so leave it out
        raise RuntimeError(f"the {server} server answered HTTP {err.code}") from None


def in_parallel(
    ask: Callable[[InputT], OutputT], inputs: Sequence[InputT], workers: int
) -> list[OutputT]:
    """Call `ask` on every input, in order. The first failure raises and cancels the rest."""
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(ask, value) for value in inputs]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


@dataclass(frozen=True)
class Completion:
    """One answer. Never print `text`: it may answer a harmful prompt."""

    text: str
    truncated: bool  # stopped by the token limit


@dataclass(frozen=True)
class ChatClient:
    """Client for a running server."""

    base_url: str
    runtime: Runtime
    timeout: float = 600.0  # seconds per request

    def _ask(self, prompt: str, max_tokens: int, **fields: Any) -> dict[str, Any]:
        body = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            **GREEDY[self.runtime],
            **fields,
        }
        url = f"{self.base_url}/v1/chat/completions"
        return post_json(url, body, self.runtime, self.timeout)["choices"][0]

    def _write(self, prompt: str, max_tokens: int) -> Completion:
        choice = self._ask(prompt, max_tokens)
        return Completion(choice["message"]["content"] or "", choice["finish_reason"] == "length")

    def _choose(self, prompt: str, choices: Sequence[str]) -> Completion:
        fields: dict[str, Any] = {"logprobs": True, "top_logprobs": TOP_LOGPROBS}
        if self.runtime == "llama.cpp":
            # llama-server leaves the log-probabilities out when the sampled token is only a part
            # of a character, such as an emoji. They are taken before the grammar applies.
            fields["grammar"] = "root ::= " + " | ".join(json.dumps(choice) for choice in choices)
        answer = self._ask(prompt, 1, **fields)
        logprobs: dict[str, float] = {}
        for entry in answer["logprobs"]["content"][0]["top_logprobs"]:
            token = entry["token"].strip()  # "A" and " A" are the same choice
            logprobs[token] = max(entry["logprob"], logprobs.get(token, -math.inf))
        found = [choice for choice in choices if choice in logprobs]
        return Completion(max(found, key=logprobs.__getitem__, default=""), truncated=False)

    def generate(self, prompts: Sequence[str], max_tokens: int) -> list[Completion]:
        """Answer every prompt greedily, in order. The first failed request raises."""
        workers = PARALLEL[self.runtime]
        return in_parallel(lambda prompt: self._write(prompt, max_tokens), prompts, workers)

    def choose(self, prompts: Sequence[str], choices: Sequence[str]) -> list[Completion]:
        """Return the choice with the most likely first token for every prompt, in order.

        Each choice must be one token. A choice outside the top 20 tokens is less likely than any
        inside, so the winner is exact; the text is empty when no choice is among them.
        """
        workers = PARALLEL[self.runtime]
        return in_parallel(lambda prompt: self._choose(prompt, choices), prompts, workers)


# (model file, format, log file) -> a client whose server stops when the block ends
Connect = Callable[[Path, Format, Path], AbstractContextManager[ChatClient]]


def server_command(model: Path, fmt: Format, port: int) -> list[str]:
    """Return the command that serves `model` on the runtime of its format."""
    address = ["--host", "127.0.0.1", "--port", str(port)]
    if RUNTIMES[fmt] == "vllm":
        return [
            *("vllm", "serve", str(model), "--served-model-name", MODEL_NAME, *address),
            *("--dtype", "bfloat16", "--max-model-len", str(CONTEXT)),
            *("--generation-config", "vllm", "--seed", "0"),
            *("--max-logprobs", str(PROMPT_LOGPROBS)),
        ]
    slots = PARALLEL["llama.cpp"]
    return [
        *(str(llama_tool("llama-server")), "--model", str(model), "--alias", MODEL_NAME, *address),
        *("--jinja", "--reasoning-format", "none", "--n-gpu-layers", "all", "--offline"),
        *("--parallel", str(slots), "--ctx-size", str(slots * CONTEXT)),  # shared by the slots
    ]


def llama_tool(target: str) -> Path:
    """Return where the build puts a llama.cpp program; it may not be built yet."""
    name = f"{target}.exe" if os.name == "nt" else target
    folder = LLAMA_CPP / "build" / "bin"
    release = folder / "Release" / name  # Visual Studio adds Release/
    return release if release.is_file() else folder / name


def check_installed(program: str, runtime: Runtime) -> None:
    """Raise if the program is missing or, for llama.cpp, not built from the pinned commit."""
    if shutil.which(program) is None:
        raise FileNotFoundError(
            f"{program} is missing: build that target as in qevolve/quantize/gguf.py"
            if runtime == "llama.cpp"
            else "vllm is not installed: on Linux, run uv sync --group gpu"
        )
    if runtime == "llama.cpp":
        result = subprocess.run([program, "--version"], capture_output=True, text=True, check=True)
        built = _BUILD_COMMIT.search(result.stdout + result.stderr)
        if built is None or not LLAMA_CPP_COMMIT.startswith(built[1]):
            found = built[1] if built else "an unknown commit"
            raise RuntimeError(f"{program} was built from {found}, not {LLAMA_CPP_COMMIT}")


def tool_env() -> dict[str, str]:
    """Return the environment without LLAMA_ARG_* variables, which silently change settings."""
    return {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}


def free_port() -> int:
    """Return a local port that is free right now."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _is_healthy(base_url: str) -> bool:
    try:
        with _LOCAL.open(f"{base_url}/health", timeout=5) as response:
            return response.status == 200
    except OSError:  # refused, timed out, or 503 while the model loads
        return False


def _stop(process: subprocess.Popen[bytes]) -> None:
    """Stop the server and, on Linux, the workers that vLLM started."""

    def send(sig: int) -> None:
        if os.name == "nt":
            process.terminate()
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    send(signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    if os.name != "nt":
        send(signal.SIGKILL)
    process.wait()


@contextmanager
def run_server(
    command: list[str], runtime: Runtime, port: int, log: Path, startup_timeout: float
) -> Iterator[str]:
    """Start a server, yield its URL once it is ready, then stop it."""
    check_installed(command[0], runtime)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as file:
        process = subprocess.Popen(
            command, stdout=file, stderr=subprocess.STDOUT, env=tool_env(), start_new_session=True
        )
        try:
            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + startup_timeout
            while not _is_healthy(base_url):
                if process.poll() is not None:
                    raise RuntimeError(
                        f"the {runtime} server exited with {process.returncode}: see {log}"
                    )
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"the {runtime} server was not ready in {startup_timeout:.0f} s: see {log}"
                    )
                time.sleep(0.5)
            yield base_url
        finally:
            _stop(process)


@contextmanager
def serve(
    model: Path, fmt: Format, log: Path, startup_timeout: float = 900
) -> Iterator[ChatClient]:
    """Start the format's server on `model`, yield a client once it is ready, then stop it."""
    port = free_port()
    command = server_command(model, fmt, port)
    with run_server(command, RUNTIMES[fmt], port, log, startup_timeout) as base_url:
        yield ChatClient(base_url, RUNTIMES[fmt])
