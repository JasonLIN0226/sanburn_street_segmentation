"""User-invoked, local-only Mac launcher. Do not open a browser until the server is ready."""

from __future__ import annotations

import os
import socket
import threading
import time
import webbrowser
from contextlib import closing

import uvicorn

from streetops.api import create_app
from streetops.cli import WEB_PORT
from streetops.config import Settings, default_data


def main():
    os.umask(0o077)
    with closing(socket.socket()) as sock:
        try:
            sock.bind(("127.0.0.1", WEB_PORT))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/"
        app = create_app(Settings(default_data(), live=False, port=port), seed=True)
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
        )

        def ready():
            deadline = time.monotonic() + 90
            while not server.started and not server.should_exit and time.monotonic() < deadline:
                time.sleep(0.1)
            if server.started and not server.should_exit:
                webbrowser.open_new_tab(url)

        print(
            f"StreetOps   {url}\nOffline mode. Press Control+C here to stop the service.",
            flush=True,
        )
        threading.Thread(target=ready, daemon=True).start()
        try:
            server.run(sockets=[sock])
        except KeyboardInterrupt:
            # Uvicorn re-raises SIGINT after orderly shutdown on recent versions.
            print("StreetOps stopped.", flush=True)


if __name__ == "__main__":
    main()
