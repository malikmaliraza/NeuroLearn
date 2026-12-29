"""Start the app for the online version (used by the Dockerfile).

Vercel limits a response to 4.5 MB and Streamlit sends its chart library
(4.7 million bytes) uncompressed, so this turns compression on for it.
"""
import os
import sys
from pathlib import Path

from streamlit.web import cli
from streamlit.web.server.starlette import starlette_gzip_middleware as gz

_bypass = gz._should_bypass_gzip


def _should_bypass_gzip(path: str, base_url: str = "") -> bool:
    if path.endswith((".js", ".css")):
        return False
    return _bypass(path, base_url)


gz._should_bypass_gzip = _should_bypass_gzip

if __name__ == "__main__":
    app = Path(__file__).with_name("streamlit_app.py")
    sys.argv = ["streamlit", "run", str(app), "--server.address=0.0.0.0",
                f"--server.port={os.getenv('PORT') or '80'}", *sys.argv[1:]]
    sys.exit(cli.main())
