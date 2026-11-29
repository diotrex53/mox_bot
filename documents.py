"""Чтение документов и веб-страниц для «Мудрого Мха».

Модуль ничего не знает про Telegram и aiogram: принимает байты/URL и
возвращает текст. Так его легко тестировать отдельно от бота.
"""

from __future__ import annotations

import asyncio
import io
import ipaddress
import logging
import os
import re
import socket
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

MAX_DOC_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 15_000
MAX_PDF_PAGES = 100
OCR_MAX_PAGES = 3
MAX_LINK_BYTES = 4 * 1024 * 1024
LINK_TIMEOUT = 15.0
MAX_LINK_REDIRECTS = 3
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 MokhBot/1.0"
)

PDF_MIME = "application/pdf"
DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)

TEXT_EXTENSIONS = {
    ".py", ".pyw", ".txt", ".md", ".markdown", ".json", ".jsonl", ".csv",
    ".tsv", ".log", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".xml", ".sql", ".js", ".mjs", ".ts", ".tsx", ".jsx", ".css", ".scss",
    ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs", ".rs", ".go",
    ".rb", ".php", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".env.example",
}

# Расширения, которые считаем «текстовыми» даже без MIME.
SUPPORTED_HINT = ".py, .pdf, .docx, .txt, .md, .json, .csv, .log, .html"


class DocumentError(Exception):
    """Понятная пользователю ошибка чтения файла/ссылки."""


@dataclass
class ExtractedText:
    text: str
    title: str = ""
    pages: int = 0
    truncated: bool = False
    needs_ocr: bool = False
    note: str = ""

    @property
    def chars(self) -> int:
        return len(self.text or "")


def extension_of(filename: str, mime: str = "") -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext:
        return ext
    mime = (mime or "").lower().split(";")[0].strip()
    if mime == PDF_MIME:
        return ".pdf"
    if mime == DOCX_MIME:
        return ".docx"
    if mime.startswith("text/"):
        return ".txt"
    return ""


def is_supported(filename: str, mime: str = "") -> bool:
    ext = extension_of(filename, mime)
    return ext in TEXT_EXTENSIONS or ext in {".pdf", ".docx", ".html", ".htm"}


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _truncate(text: str, limit: int = MAX_TEXT_CHARS) -> tuple[str, bool]:
    text = (text or "").strip()
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    # Обрезаем по границе абзаца, если она не слишком далеко от лимита.
    stop = cut.rfind("\n\n")
    if stop > int(limit * 0.7):
        cut = cut[:stop]
    return cut.rstrip() + "\n\n[…текст обрезан]", True


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = archive.read("word/document.xml")
    except KeyError:
        raise DocumentError("В DOCX не найден основной текст.")
    except Exception as e:
        raise DocumentError(f"Не удалось открыть DOCX: {e}")

    try:
        root = ET.fromstring(xml)
    except Exception as e:
        raise DocumentError(f"Повреждённый DOCX: {e}")

    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    lines: list[str] = []
    for paragraph in root.iter(ns + "p"):
        parts = [node.text or "" for node in paragraph.iter(ns + "t")]
        line = "".join(parts).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def _extract_pdf(data: bytes, limit: int = MAX_TEXT_CHARS) -> ExtractedText:
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as e:
        raise DocumentError(f"Не удалось открыть PDF: {e}")

    if reader.is_encrypted:
        try:
            if reader.decrypt("") == 0:
                raise DocumentError("PDF защищён паролем.")
        except DocumentError:
            raise
        except Exception:
            raise DocumentError("PDF защищён паролем.")

    pages = len(reader.pages)
    if pages == 0:
        raise DocumentError("В PDF нет страниц.")

    parts: list[str] = []
    extracted_chars = 0
    for index in range(min(pages, MAX_PDF_PAGES)):
        try:
            page_text = reader.pages[index].extract_text() or ""
        except Exception as e:
            logging.warning("PDF page %s failed: %s", index + 1, e)
            page_text = ""
        if page_text.strip():
            extracted_chars += len(page_text.strip())
            parts.append(f"[Страница {index + 1}]\n{page_text.strip()}")

    text = "\n\n".join(parts).strip()
    # Скан отличается тем, что текстового слоя почти нет: считаем символы на
    # страницу, а не общий размер (иначе короткая текстовая PDF уйдёт в OCR).
    avg_chars = extracted_chars / pages if pages else 0
    needs_ocr = extracted_chars == 0 or avg_chars < 10
    text, truncated = _truncate(text, limit)

    note = ""
    if pages > MAX_PDF_PAGES:
        note = f"Прочитаны первые {MAX_PDF_PAGES} страниц из {pages}."

    return ExtractedText(
        text=text,
        pages=pages,
        truncated=truncated,
        needs_ocr=needs_ocr,
        note=note,
    )


def _parse_html(data: bytes, url: str = "", limit: int = MAX_TEXT_CHARS) -> ExtractedText:
    html = _decode_text(data)
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    description = ""
    for attrs in ({"name": "description"}, {"property": "og:description"}):
        tag = soup.find("meta", attrs=attrs)
        if tag and tag.get("content"):
            description = str(tag["content"]).strip()
            break

    for tag in soup(
        ["script", "style", "noscript", "nav", "header", "footer", "aside",
         "form", "svg", "iframe", "template"]
    ):
        tag.decompose()

    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = main.get_text("\n", strip=True)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    header = "\n\n".join(part for part in (title, description) if part)
    if header and header not in text:
        text = f"{header}\n\n{text}"

    text, truncated = _truncate(text, limit)
    return ExtractedText(
        text=text, title=title or url, truncated=truncated
    )


def extract_document(
    data: bytes,
    filename: str,
    mime: str = "",
    *,
    limit: int = MAX_TEXT_CHARS,
) -> ExtractedText:
    """Извлекает текст из байтов документа. Бросает DocumentError."""
    if len(data) > MAX_DOC_BYTES:
        raise DocumentError(
            f"Файл больше {MAX_DOC_BYTES // (1024 * 1024)} МБ — не смогу прочитать."
        )

    ext = extension_of(filename, mime)
    if ext == ".pdf":
        return _extract_pdf(data, limit)
    if ext == ".docx":
        text, truncated = _truncate(_extract_docx(data), limit)
        return ExtractedText(text=text, truncated=truncated)
    if ext in {".html", ".htm"}:
        return _parse_html(data, limit=limit)
    if ext in TEXT_EXTENSIONS:
        text, truncated = _truncate(_decode_text(data), limit)
        return ExtractedText(text=text, truncated=truncated)

    raise DocumentError(
        f"Пока не читаю такой формат. Поддерживаю: {SUPPORTED_HINT}."
    )


async def _ensure_public(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise DocumentError("Ссылка должна начинаться с http:// или https://")
    host = parsed.hostname
    if not host:
        raise DocumentError("В ссылке нет домена.")

    host_l = host.lower()
    if (
        host_l in {"localhost", "localhost.localdomain"}
        or host_l.endswith(".local")
        or host_l.endswith(".internal")
    ):
        raise DocumentError("Локальные адреса запрещены.")

    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, None, type=socket.SOCK_STREAM
        )
    except socket.gaierror as e:
        raise DocumentError(f"Не удалось найти сайт: {e}")

    for info in infos:
        address = str(info[4][0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise DocumentError("Локальные адреса запрещены.")


async def fetch_link(url: str, client: httpx.AsyncClient) -> ExtractedText:
    """Скачивает страницу и возвращает её текст. Только публичные http(s)."""
    current = (url or "").strip()
    if not current:
        raise DocumentError("Пустая ссылка.")

    response: httpx.Response | None = None
    for _ in range(MAX_LINK_REDIRECTS + 1):
        await _ensure_public(current)
        try:
            response = await client.get(
                current,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/pdf,text/plain;q=0.9,*/*;q=0.8",
                    "Accept-Language": "ru,en;q=0.8",
                },
                timeout=LINK_TIMEOUT,
                follow_redirects=False,
            )
        except httpx.HTTPError as e:
            raise DocumentError(f"Не удалось открыть ссылку: {e}")

        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("location")
            if not location:
                raise DocumentError("Сайт перенаправил в никуда.")
            current = str(httpx.URL(current).join(location))
            continue

        if response.status_code >= 400:
            raise DocumentError(f"Сайт ответил кодом {response.status_code}.")
        break
    else:
        raise DocumentError("Слишком много перенаправлений.")

    if response is None:
        raise DocumentError("Не удалось получить ответ от сайта.")
    if len(response.content) > MAX_LINK_BYTES:
        raise DocumentError("Страница слишком большая — не смогу прочитать.")

    ctype = (response.headers.get("content-type") or "").lower()
    if ctype.startswith(("image/", "audio/", "video/")):
        raise DocumentError("По ссылке медиафайл, а не текстовая страница.")
    if "application/pdf" in ctype:
        extracted = await asyncio.to_thread(_extract_pdf, response.content)
        extracted.title = extracted.title or current
        return extracted
    if ctype.startswith("text/plain"):
        text, truncated = await asyncio.to_thread(
            _truncate, _decode_text(response.content)
        )
        return ExtractedText(text=text, title=current, truncated=truncated)

    extracted = await asyncio.to_thread(
        _parse_html, response.content, current
    )
    if len(extracted.text) < 40:
        raise DocumentError(
            "На странице почти нет текста (возможно, JS, paywall или защита)."
        )
    return extracted


def _png_from_bitmap(bitmap) -> bytes:
    """PNG из растрового буфера pypdfium2 без зависимости от Pillow."""
    width = int(bitmap.width)
    height = int(bitmap.height)
    stride = int(bitmap.stride)
    channels = int(bitmap.n_channels)
    mode = str(getattr(bitmap, "mode", "")).upper()
    raw_bytes = bytes(bitmap.buffer)
    swap = "BGR" in mode

    rows: list[bytes] = []
    for y in range(height):
        start = y * stride
        if channels == 4:
            row = bytearray(raw_bytes[start:start + width * 4])
            if swap:
                row[0::4], row[2::4] = row[2::4], row[0::4]
        else:
            row = bytearray(raw_bytes[start:start + width * 3])
            if swap:
                row[0::3], row[2::3] = row[2::3], row[0::3]
        rows.append(b"\x00" + bytes(row))
    payload = zlib.compress(b"".join(rows), 6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(
        ">IIBBBBB", width, height, 8, 6 if channels == 4 else 2, 0, 0, 0
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", payload)
        + chunk(b"IEND", b"")
    )


def render_pdf_pages(
    data: bytes, max_pages: int = OCR_MAX_PAGES
) -> list[bytes]:
    """Рендерит первые страницы PDF в PNG для vision-распознавания."""
    try:
        import pypdfium2 as pdfium
    except Exception as e:  # pragma: no cover - защита от отсутствия зависимости
        raise DocumentError(f"Распознавание сканов недоступно: {e}")

    try:
        pdf = pdfium.PdfDocument(io.BytesIO(data))
    except Exception as e:
        raise DocumentError(f"Не удалось открыть PDF для распознавания: {e}")

    images: list[bytes] = []
    try:
        for index in range(min(len(pdf), max_pages)):
            page = pdf[index]
            bitmap = None
            try:
                bitmap = page.render(scale=2.0)
                try:
                    image = bitmap.to_pil()
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                    images.append(buffer.getvalue())
                except Exception:
                    # Pillow может отсутствовать — пишем PNG сами.
                    images.append(_png_from_bitmap(bitmap))
            finally:
                if bitmap is not None:
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                page.close()
    finally:
        pdf.close()
    return images