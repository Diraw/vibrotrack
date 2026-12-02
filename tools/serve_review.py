"""Serve the review editor and one explicitly selected local batch or queue."""

import argparse
import json
import mimetypes
import os
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


def review_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or any(
        not part or part in (".", "..") or any(ch in part for ch in "\\:\x00")
        for part in relative.split("/")
    ):
        raise ValueError(f"Invalid review path: {relative!r}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Review path escapes its directory: {relative!r}")
    return path


def review_routes(manifest: Path, batch: bool) -> dict[str, Path]:
    prefix = "/review-data/"
    routes = {"/review_editor.html": Path(__file__).with_name("review_editor.html")}
    root = manifest.parent.resolve()
    if batch:
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        dirs = data.get("packages")
        if data.get("schema") != "review-batch/v1" or not isinstance(dirs, list) or not dirs:
            raise ValueError("Expected a review-batch/v1 manifest with packages")
        routes[prefix + "review_batch.json"] = manifest
        queues = {}
        for directory in dirs:
            if not isinstance(directory, str) or directory + "/" in queues:
                raise ValueError(f"Invalid or duplicate review package: {directory!r}")
            queues[directory + "/"] = review_path(root, directory + "/review_queue.json")
    else:
        queues = {"": manifest}

    for directory, queue in queues.items():
        data = json.loads(queue.read_text(encoding="utf-8-sig"))
        if data.get("schema") != "review-queue/v1" or not isinstance(data.get("frames"), list):
            raise ValueError(f"Invalid review queue: {queue}")
        base = prefix + directory
        routes[base + "review_queue.json"] = queue
        routes[base + "review_actions.json"] = review_path(queue.parent, "review_actions.json")
        image_paths = [frame.get("image") for frame in data["frames"]] + data.get("reference_images", [])
        for relative in image_paths:
            if not relative:
                continue
            image = review_path(queue.parent, relative)
            if image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}:
                raise ValueError(f"Unsupported frame image: {relative!r}")
            routes[base + relative] = image
    return routes


def serve(routes: dict[str, Path], port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def reply(self, send_body: bool) -> None:
            if self.headers.get("Host") not in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            ):
                self.send_error(403)
                return
            try:
                request_path = unquote(urlsplit(self.path).path, errors="strict")
                path = routes[request_path]
                if request_path != "/review_editor.html" and self.headers.get("Sec-Fetch-Site") not in (
                    None, "none", "same-origin",
                ):
                    self.send_error(403)
                    return
                stream = path.open("rb")
            except (KeyError, OSError, ValueError):
                self.send_error(404)
                return
            with stream:
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if send_body:
                    shutil.copyfileobj(stream, self.wfile)

        def do_GET(self) -> None:
            self.reply(send_body=True)

        def do_HEAD(self) -> None:
            self.reply(send_body=False)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        param = "batch" if "/review-data/review_batch.json" in routes else "queue"
        print(f"http://127.0.0.1:{server.server_port}/review_editor.html?{param}=/review-data/review_{param}.json", flush=True)
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--batch", type=Path, metavar="REVIEW_BATCH_JSON")
    selected.add_argument("--queue", type=Path, metavar="REVIEW_QUEUE_JSON")
    parser.add_argument("--port", type=int, default=4258)
    args = parser.parse_args()
    try:
        routes = review_routes((args.batch or args.queue).resolve(), batch=args.batch is not None)
    except (AttributeError, OSError, ValueError) as error:
        parser.error(str(error))
    serve(routes, args.port)


if __name__ == "__main__":
    main()
