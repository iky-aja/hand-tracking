"""Entry point for the Real-Time AI Hand Tracking Interactive Effects application."""

from __future__ import annotations

import argparse
import sys

from src.app import HandTrackingApp
from src.config import AppConfig, CameraConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Real-Time AI Hand Tracking Interactive Effects "
            "(Rain, Finger Heart, Disco, Fireworks)"
        )
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width (default: 1280)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height (default: 720)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal webcam mirroring",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AppConfig(
        camera=CameraConfig(
            device_index=args.camera,
            width=args.width,
            height=args.height,
            mirror=not args.no_mirror,
        )
    )
    app = HandTrackingApp(config=config)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
