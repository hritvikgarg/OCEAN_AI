#!/usr/bin/env python3
"""ForgeAI web UI: build, inspect and chat with agents in the browser.

  python ui.py                 # opens http://127.0.0.1:8765
  python ui.py --port 9000 --no-browser

Standard library only. The server listens on this computer only (127.0.0.1).
"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from forgeai.webui import make_server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ForgeAI web UI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args(argv)
    try:
        server = make_server(args.port)
    except OSError as exc:
        print(f"ERROR: cannot use port {args.port} ({exc}). Try: python ui.py --port {args.port + 1}", file=sys.stderr)
        return 2
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"ForgeAI UI: {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.app.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
