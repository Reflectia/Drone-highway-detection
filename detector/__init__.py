import os
from pathlib import Path

# Corporate-proxy fix: use the exported Windows CA bundle for HuggingFace/timm downloads.
_ca = Path(__file__).resolve().parent.parent / ".venv" / "win-ca.pem"
if _ca.exists():
    os.environ.setdefault("REQUESTS_CA_BUNDLE", str(_ca))
    os.environ.setdefault("SSL_CERT_FILE", str(_ca))
