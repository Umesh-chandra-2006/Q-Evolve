"""A stand-in model server for tests and dry runs. Its answers are made up."""

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

# Gets the request body; returns (answer, finish_reason), the log-probabilities of the top first
# tokens, or an HTTP error code
Reply = Callable[[dict[str, Any]], tuple[str, str] | dict[str, float] | int]


# Gets the request body; returns the whole JSON reply
Route = Callable[[dict[str, Any]], dict[str, Any]]


@contextmanager
def stub_server(reply: Reply, routes: Mapping[str, Route] | None = None) -> Iterator[str]:
    """Serve /health and /v1/chat/completions on a free local port; yield the base URL.

    `routes` adds more paths.
    """

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._send(200 if self.path == "/health" else 404, {})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if routes and self.path in routes:
                self._send(200, routes[self.path](body))
                return
            answer = reply(body) if self.path == "/v1/chat/completions" else 404
            if isinstance(answer, int):
                self._send(answer, {"error": body})  # real servers may repeat the prompt too
                return
            choice: dict[str, Any] = {}
            if isinstance(answer, dict):
                top = [{"token": token, "logprob": value} for token, value in answer.items()]
                choice["logprobs"] = {"content": [{"top_logprobs": top}]}
                answer = max(answer, key=answer.__getitem__), "length"
            text, choice["finish_reason"] = answer
            choice["message"] = {"role": "assistant", "content": text}
            self._send(200, {"choices": [choice]})

        def log_message(self, *args: Any) -> None:
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 128  # the client opens many connections at once

    server = Server(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
