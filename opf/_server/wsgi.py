"""WSGI entrypoint used by gunicorn."""

from .app import create_app

app = create_app()
