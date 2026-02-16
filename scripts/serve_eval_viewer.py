#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve evaluation artifacts (including interactive 3D HTML plots) over HTTP."
    )
    parser.add_argument("--dir", type=str, required=True, help="Evaluation output directory to serve.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--default-path",
        type=str,
        default="plots/umap3d_interactive_by_group.html",
        help="Relative path to suggest as the first page to open.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    os.chdir(root)

    default_url = f"http://localhost:{args.port}/{args.default_path.lstrip('/')}"
    print("[viewer] serving directory:", root)
    print("[viewer] suggested page:", default_url)
    print()

    pod = os.environ.get("HOSTNAME")
    namespace = os.environ.get("POD_NAMESPACE", "<namespace>")
    if pod:
        print("[viewer] if running in Kubernetes, port-forward from your local machine:")
        print(f"kubectl port-forward pod/{pod} {args.port}:{args.port} -n {namespace}")
        print(f"Then open: {default_url}")
        print()

    server = ThreadingHTTPServer((args.host, args.port), SimpleHTTPRequestHandler)
    print(f"[viewer] listening on http://{args.host}:{args.port}")
    print("[viewer] press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viewer] stopped")


if __name__ == "__main__":
    main()
