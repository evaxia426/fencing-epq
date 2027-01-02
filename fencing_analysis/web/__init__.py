"""The website: upload a video in the browser, and see the analysis there."""

from .server import create_app, serve

__all__ = ["create_app", "serve"]
