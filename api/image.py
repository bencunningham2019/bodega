import base64
import mimetypes
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from xai_sdk import Client
from xai_sdk.chat import image, user


def sniff_image_mime(data: bytes, fallback: str = "image/jpeg") -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return fallback or "image/jpeg"


def bytes_to_data_url(data: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def to_data_url(path: str) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"  # e.g. image/jpeg
    return bytes_to_data_url(p.read_bytes(), mime)


def main() -> None:
    load_dotenv()
    model = os.getenv("GROK_MODEL", "grok-4.7")
    photo = sys.argv[1] if len(sys.argv) > 1 else "photos/shelfTest1.jpg"
    client = Client(api_key=os.getenv("XAI_API_KEY"), timeout=3600)
    chat = client.chat.create(model=model)
    chat.append(
        user(
            "List every beverage you can see in this deli cooler: brand, product, flavor, size.",
            image(to_data_url(photo), detail="high"),
        )
    )
    response = chat.sample()
    print(response.content)


if __name__ == "__main__":
    main()
