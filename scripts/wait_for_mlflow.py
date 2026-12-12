"""Utility script to wait until the MLflow Tracking Server is healthy and reachable."""

import argparse
import os
import sys
import time
import urllib.error
import urllib.request


def wait_for_mlflow(tracking_uri: str, timeout: int = 60, interval: float = 2.0) -> bool:
    """Poll MLflow /health endpoint until it returns HTTP 200 or timeout expires."""
    health_url = f"{tracking_uri.rstrip('/')}/health"
    deadline = time.monotonic() + timeout
    attempt = 0

    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    print(f"MLflow server is ready at {tracking_uri} (attempt {attempt}).")
                    return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"Waiting for MLflow at {health_url} (attempt {attempt}): {exc}")
        time.sleep(interval)

    print(f"Timed out after {timeout}s waiting for MLflow at {health_url}.", file=sys.stderr)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Wait for MLflow Tracking Server readiness.")
    parser.add_argument(
        "--uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking URI to poll.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Maximum seconds to wait.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between health checks.",
    )
    args = parser.parse_args()
    return 0 if wait_for_mlflow(args.uri, timeout=args.timeout, interval=args.interval) else 1


if __name__ == "__main__":
    raise SystemExit(main())
