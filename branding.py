"""Shared logo for the dashboard and research memos."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image

with Image.open(Path(__file__).parent / "assets" / "logo.png") as source:
    # Ignore faint alpha noise in the transparent margins.
    bounds = source.getchannel("A").point(lambda a: 255 if a > 10 else 0).getbbox()
    logo = source.crop(bounds)

logo.thumbnail((108, 96), Image.Resampling.LANCZOS)
buffer = BytesIO()
logo.save(buffer, format="PNG")
LOGO_PNG = buffer.getvalue()
LOGO_URI = "data:image/png;base64," + b64encode(LOGO_PNG).decode("ascii")
