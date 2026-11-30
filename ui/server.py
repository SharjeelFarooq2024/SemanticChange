"""Local threaded HTTP server and JSON API for the SemEval-SV Research Workbench."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.data_service import ProjectDataService

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BYTES = 65_536

mimetypes.add_type("application/javascript; charset=utf-8", ".js")
mimetypes.add_type("text/css; charset=utf-8", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


class WorkbenchHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared lazy-loaded ProjectDataService."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: ProjectDataService | None = None,
        *,
        quiet: bool = False,
    ) -> None:
        self.service = service or ProjectDataService(ROOT)
        self.quiet = quiet
        super().__init__(server_address, WorkbenchHandler)


def _json_response(status: int, payload: Any) -> tuple[int, str, bytes]:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return status, "application/json; charset=utf-8", raw


def resolve_static_asset(rel_path: str) -> tuple[int, str, bytes]:
    """Safely resolve a file under STATIC_DIR, blocking directory traversal."""
    cleaned = rel_path.lstrip("/")
    if cleaned in ("", "index.html"):
        target = STATIC_DIR / "index.html"
    else:
        if cleaned.startswith("static/"):
            cleaned = cleaned[len("static/") :]
        target = (STATIC_DIR / cleaned).resolve()
    static_root = STATIC_DIR.resolve()
    if not target.is_relative_to(static_root) or not target.is_file():
        return _json_response(HTTPStatus.NOT_FOUND, {"error": "Asset not found"})
    mime, _ = mimetypes.guess_type(str(target))
    content_type = mime or "application/octet-stream"
    if content_type.startswith("text/") and "charset=" not in content_type:
        content_type += "; charset=utf-8"
    return HTTPStatus.OK, content_type, target.read_bytes()


def dispatch_get(svc: ProjectDataService, raw_path: str) -> tuple[int, str, bytes]:
    """Dispatch an HTTP GET request to static assets or JSON endpoints."""
    parsed = urlparse(raw_path)
    path = parsed.path
    params = parse_qs(parsed.query)

    if not path.startswith("/api/"):
        return resolve_static_asset(path)

    try:
        if path == "/api/health":
            return _json_response(HTTPStatus.OK, svc.health())
        if path == "/api/overview":
            return _json_response(HTTPStatus.OK, svc.get_overview())
        if path == "/api/ablations":
            return _json_response(HTTPStatus.OK, svc.get_ablations())
        if path == "/api/tasks":
            word = params.get("word", [""])[0]
            return _json_response(HTTPStatus.OK, svc.get_task_detail(word) if word else svc.get_tasks_summary())
        if path == "/api/export":
            mime, raw = svc.export_artifact(params.get("name", [""])[0])
            return HTTPStatus.OK, mime, raw
        if path == "/api/word":
            word = params.get("name", [""])[0]
            return _json_response(HTTPStatus.OK, svc.get_word_detail(word))
        if path == "/api/usages":
            fold_str = params.get("fold", [""])[0].strip()
            fold = int(fold_str) if fold_str and fold_str != "all" else None
            offset = int(params.get("offset", ["0"])[0])
            limit = int(params.get("limit", ["25"])[0])
            result = svc.filter_usages(
                word=params.get("word", ["all"])[0],
                period=params.get("period", ["all"])[0],
                outcome=params.get("outcome", ["all"])[0],
                fold=fold,
                query=params.get("q", [""])[0],
                offset=offset,
                limit=limit,
            )
            return _json_response(HTTPStatus.OK, result)
        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
    except ValueError as exc:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except FileNotFoundError as exc:
        return _json_response(HTTPStatus.NOT_FOUND, {"error": str(exc)})
    except Exception as exc:  # pragma: no cover - defensive server boundary
        return _json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"})


def dispatch_post(svc: ProjectDataService, raw_path: str, raw_body: bytes) -> tuple[int, str, bytes]:
    """Dispatch an HTTP POST request with strict size and JSON validation."""
    path = urlparse(raw_path).path
    try:
        if not raw_body:
            raise ValueError("Empty JSON request body")
        if len(raw_body) > MAX_REQUEST_BYTES:
            raise OverflowError("Request payload exceeds 64 KB limit")
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Malformed JSON payload") from exc
        if not isinstance(body, dict):
            raise ValueError("JSON payload must be an object")

        if path == "/api/predict":
            result = svc.predict_live(
                word=str(body.get("word", "")),
                text=body.get("text", ""),
                start=body.get("start"),
                end=body.get("end"),
            )
            return _json_response(HTTPStatus.OK, result)
        if path == "/api/retrieval":
            definition = body.get("definition")
            if isinstance(definition, str) and not definition.strip():
                definition = None
            result = svc.run_retrieval(
                word=str(body.get("word", "")),
                system=str(body.get("system", "hybrid")),
                mode=str(body.get("mode", "saved")),
                definition=definition,
                top_k=int(body.get("top_k", 8)),
            )
            return _json_response(HTTPStatus.OK, result)
        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
    except OverflowError as exc:
        return _json_response(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
    except ValueError as exc:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except FileNotFoundError as exc:
        return _json_response(HTTPStatus.NOT_FOUND, {"error": str(exc)})
    except Exception as exc:  # pragma: no cover - defensive server boundary
        return _json_response(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Server error: {exc}"})


class WorkbenchHandler(BaseHTTPRequestHandler):
    """Serves static UI assets and validated JSON API endpoints."""

    server: WorkbenchHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        status, content_type, body = dispatch_get(self.server.service, self.path)
        self._send_bytes(status, content_type, body)

    def do_POST(self) -> None:  # noqa: N802
        length_raw = self.headers.get("Content-Length", "0")
        try:
            length = int(length_raw)
        except ValueError:
            status, content_type, body = _json_response(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            self._send_bytes(status, content_type, body)
            return
        if length > MAX_REQUEST_BYTES:
            status, content_type, body = _json_response(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Request payload exceeds 64 KB limit"}
            )
            self._send_bytes(status, content_type, body)
            return
        raw_body = self.rfile.read(max(0, length))
        status, content_type, body = dispatch_post(self.server.service, self.path, raw_body)
        self._send_bytes(status, content_type, body)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    service: ProjectDataService | None = None,
    *,
    quiet: bool = False,
) -> WorkbenchHTTPServer:
    """Create a configured WorkbenchHTTPServer instance."""
    return WorkbenchHTTPServer((host, port), service=service, quiet=quiet)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Start the SemEval-SV interactive web workbench.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true", help="Open the UI in the default browser.")
    parser.add_argument("--quiet", action="store_true", help="Suppress HTTP request logging.")
    args = parser.parse_args(argv)

    server = create_server(args.host, args.port, quiet=args.quiet)
    # Warm cached JSON tables immediately so first page load is instantaneous.
    health = server.service.health()
    url = f"http://{server.server_address[0]}:{server.server_address[1]}/"
    print(
        f"SemEval-SV Workbench running at {url} "
        f"(rows={health['rows']}, words={health['words']}, "
        f"offline_xlmr={'ready' if health['offline_encoder_ready'] else 'missing'})",
        flush=True,
    )
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
