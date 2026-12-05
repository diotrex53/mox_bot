import asyncio
import base64
import hashlib
import html
import inspect
import json
import logging
import os
import random
import re
import secrets
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlsplit

import httpx

try:
    from aiohttp import web
except Exception:  # aiohttp есть в requirements, но падать из-за него нельзя
    web = None

from aiogram import BaseMiddleware, Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction, ChatType
from aiogram.filters import Command, CommandStart
from aiogram.types import (
    BotCommand,
    BotCommandScopeAllPrivateChats,
    BotCommandScopeChat,
    BotCommandScopeDefault,
    BufferedInputFile,
    BusinessConnection,
    CallbackQuery,
    ChatMemberUpdated,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InlineQuery,
    InlineQueryResultArticle,
    InputChecklist,
    InputChecklistTask,
    InputRichMessage,
    InputTextMessageContent,
    LinkPreviewOptions,
    MenuButtonCommands,
    Message,
)
from openai import AsyncOpenAI

from deepseek_client import ChatResult, DeepSeekClient
from prompts import (
    AGENT_INSTRUCTIONS,
    APP_AGENT_INSTRUCTIONS,
    APP_CORE,
    APP_EXAMPLE,
    APP_FORMAT,
    APP_STYLE,
    CLASSIC_FORMAT,
    IMPROVE_FORMAT_PROMPT,
    LENGTH_HINTS,
    LENGTH_INSTRUCTIONS,
    OCR_PROMPT,
    PLAIN_FORMAT,
    RICH_FORMAT,
    SYSTEM_PROMPT_BASE,
    TASK_INSTRUCTIONS,
    TASK_INSTRUCTIONS_HTML,
    VISION_PROMPT,
)
from storage import DB_LIMIT_BYTES, MSK, _mask_secrets, storage
import premium
import studio

# documents.py отвечает за чтение файлов и сайтов. Если зависимости ещё не
# установлены, бот продолжит работать и просто честно скажет об этом.
try:
    import documents as docs_reader

    DOCUMENTS_SUPPORTED = True
except Exception:  # pragma: no cover - защита от отсутствия зависимостей
    docs_reader = None
    DOCUMENTS_SUPPORTED = False
    logging.exception("documents.py не загружен: чтение документов и ссылок отключено")

# widgets.py — новый файл. Если его забыли загрузить, бот продолжит работать,
# а виджеты просто будут отдавать текстовый фолбэк вместо падения на старте.
WIDGETS_MODULE = True
try:
    from widgets import (
        WidgetError,
        dashboard_text,
        render_checklist,
        render_dashboard,
        render_widget,
    )
    from widgets import text_version as widget_text_version
except Exception:  # pragma: no cover
    WIDGETS_MODULE = False
    logging.exception("widgets.py не загружен: виджеты отключены")

    class WidgetError(ValueError):
        pass

    def _widgets_missing(*_args, **_kwargs):
        raise WidgetError("модуль widgets.py не загружен на сервер")

    render_checklist = render_dashboard = render_widget = _widgets_missing
    dashboard_text = _widgets_missing

    def widget_text_version(_kind, _spec):
        return "Виджеты временно недоступны."

# ============================================================
# НАСТРОЙКИ
# ============================================================

BOT_TOKEN = os.environ.get("BOT_TOKEN", "")

GROQ_API_KEY = os.environ.get("GROQ_API", "")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "llama-3.1-8b-instant"
WHISPER_MODEL = "whisper-large-v3-turbo"

GEMINI_API_KEY = os.environ.get("GEMINI_API", "")
# ВАЖНО: для AQ.-ключей в Google Cloud Console у ключа должно стоять
# ограничение "Generative Language API" (не "Gemini API"), иначе будет 401.
# Мы используем нативный REST-эндпоинт, т.к. AQ.-ключи не работают
# на OpenAI-совместимом маршруте /v1beta/openai.
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
VISION_MODEL = "gemini-3.5-flash-lite"
# Запасная модель на случай, если Gemini недоступен (например, ключ AQ. отклонён).
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"

TAVILY_API_KEY = os.environ.get("TAVIL_API", "")

# ---- Универсальный шлюз ------------------------------------------------
# Ключи и клиенты студии живут в studio.py; здесь остаются алиасы для
# совместимости со старым кодом статистики и баланса.
GATEWAY_API_KEY = studio.GATEWAY_API_KEY
GATEWAY_BASE_URL = studio.GATEWAY_BASE_URL
GATEWAY_BALANCE_URL = os.environ.get(
    "GATEWAY_BALANCE_URL", "https://api.aikeysforyou.com/v1/balance"
)
DEFAULT_GATEWAY_MODEL = studio.DEFAULT_GATEWAY_MODEL

# Дневные пулы токенов: free 300к и paid 150к. Владелец — безлимит.
DAILY_TOKEN_LIMIT = studio.POOL_LIMITS[studio.FREE]
PAID_TOKEN_LIMIT = studio.POOL_LIMITS[studio.PAID]

# Каталог заполняется при первом импорте fallback-списком, затем
# refresh_catalog() подтягивает живые списки провайдеров.
MODEL_REGISTRY: dict[str, dict] = {}
MODEL_SHORT: dict[str, str] = {}
MODEL_SHORT_BY_KEY: dict[str, str] = {}
MODEL_ALIASES: dict[str, str] = {}


def rebuild_model_registry(catalog: dict[str, list[dict]] | None = None) -> None:
    """Пересобирает реестр моделей и короткие callback-коды."""
    global MODEL_REGISTRY, MODEL_SHORT, MODEL_SHORT_BY_KEY, MODEL_ALIASES
    global GATEWAY_MODELS, GROQ_MODELS, ALL_MODELS, APILSIN_MODELS
    global OCTAVA_MODELS, ZEXKORA_MODELS, TOKENWAVE_MODELS

    data = catalog if catalog is not None else studio.get_catalog()
    registry: dict[str, dict] = {}
    for family in studio.FAMILY_ORDER[studio.PAID] + studio.FAMILY_ORDER[studio.FREE]:
        for spec in data.get(family) or []:
            registry[spec["key"]] = dict(spec)

    MODEL_REGISTRY = registry
    MODEL_SHORT = {}
    MODEL_SHORT_BY_KEY = {}
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    for index, key in enumerate(registry.keys()):
        code = ""
        value = index
        while True:
            code = alphabet[value % len(alphabet)] + code
            value //= len(alphabet)
            if value <= 0:
                break
        code = f"m{code}"
        MODEL_SHORT[code] = key
        MODEL_SHORT_BY_KEY[key] = code

    aliases: dict[str, str] = {}
    for key, spec in registry.items():
        model = spec.get("model") or ""
        aliases.setdefault(key, key)
        aliases.setdefault(model, key)
        aliases.setdefault(spec.get("label") or model, key)
    aliases.setdefault("deepseek", studio.DEFAULT_PAID_MODEL)
    aliases.setdefault("groq", studio.DEFAULT_FREE_MODEL)
    aliases.setdefault("gemini", "gemini@gemini-3.5-flash-lite")
    aliases.setdefault("openai/gpt-oss-120b", "groq@openai/gpt-oss-120b")
    MODEL_ALIASES = aliases
    GATEWAY_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "deepseek"
    ]
    APILSIN_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "apilsin"
    ]
    OCTAVA_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "octava"
    ]
    ZEXKORA_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "zexkora"
    ]
    TOKENWAVE_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "tokenwave"
    ]
    GROQ_MODELS = [
        spec["model"] for spec in registry.values() if spec["family"] == "groq"
    ]
    ALL_MODELS = [spec["model"] for spec in registry.values()]


rebuild_model_registry()

PREMIUM_MODELS = list(
    dict.fromkeys(
        list(GATEWAY_MODELS)
        + list(APILSIN_MODELS)
        + list(OCTAVA_MODELS)
        + list(ZEXKORA_MODELS)
        + list(TOKENWAVE_MODELS)
    )
)
PROVIDER_NAMES = {
    "gateway": "Aikeysforyou",
    "apilsin": "Apilsin",
    "octava": "Octav",
    "zexkora": "Zexkora",
    "tokenwave": "TokenWave",
    "pollinations_free": "Pollinations Free",
    "groq": "Groq",
    "gemini": "Gemini",
    "cloudflare": "Cloudflare Workers AI",
    "cloudflare_image": "Cloudflare Workers AI",
    "openrouter": "OpenRouter",
}

# Думают, но не показывают мысли текстом — честно предупреждаем.
# Среди двух рабочих моделей таких нет, механизм оставлен на будущее.
SILENT_REASONING_MODELS: set[str] = set()
# Модели, которые думают всегда: переключатель размышлений им не нужен.
# Сейчас таких в каталоге нет, но механизм оставлен на будущее.
ALWAYS_REASONING_MODELS: set[str] = set()

PREMIUM_HISTORY_CHARS_LIMIT = 60000
PREMIUM_MAX_TOKENS = 32000
PREMIUM_MAX_TOKENS_CAP = 32000
APILSIN_FREE_MIN_TOKENS = 1500
# Reasoning-модели делят max_tokens между мыслями и ответом. Маленький
# лимит (600/2000) уходит целиком на reasoning_content, а content
# приходит пустым с finish_reason="length".
REASONING_MIN_TOKENS = 6000
REASONING_HIGH_MIN_TOKENS = 8000
# Сколько tool-вызовов разрешаем за один ответ (повторы не считаются).
MAX_TOOL_CALLS_PER_TURN = 10
# Повторный поиск с теми же аргументами не выполняем заново.
DEDUP_TOOL_NAMES = {"web_search"}
USD_RUB = studio.USD_RUB
APILSIN_USD_PER_REQUEST = studio.APILSIN_USD_PER_REQUEST
PHOTO_LIMIT = 10

# Octav не отдаёт баланс по API: считаем остаток локально.
try:
    OCTAVA_BALANCE_START = int(
        os.environ.get("OCTAVA_BALANCE_START", "548907946")
    )
except ValueError:
    OCTAVA_BALANCE_START = 548_907_946
OCTAVA_SPENT_PROVIDER = "pool_octava"

LENGTH_LABELS = {
    "auto": "авто",
    "short": "кратко",
    "normal": "обычно",
    "long": "подробно",
    "max": "максимально",
}
LENGTH_ORDER = ["auto", "short", "normal", "long", "max"]
LENGTH_TOKENS = {
    "auto": 32000,
    "short": 600,
    "normal": 2000,
    "long": 6000,
    "max": 32000,
}
EFFORT_LABELS = {"off": "не думать", "medium": "думать", "high": "думать долго"}
EFFORT_ORDER = ["off", "medium", "high"]


def plural_ru(count: int, one: str, few: str, many: str) -> str:
    """Русское склонение по числу: 1 модель, 2 модели, 5 моделей."""
    count = abs(int(count))
    if count % 10 == 1 and count % 100 != 11:
        return one
    if 2 <= count % 10 <= 4 and count % 100 not in (12, 13, 14):
        return few
    return many

OWNER_ID = 6101597477
OWNER_USERNAME = "Diotrex"
ALLOWED_GROUPS: set[int] = {-1002495961136}
# Белый список ЛС. Пустое множество = только владелец.
ALLOWED_USERS: set[int] = set()

HISTORY_LIMIT = 50
HISTORY_STORE_CHARS_LIMIT = 60000
HISTORY_CHARS_LIMIT = 14000
MAX_REPLY_LENGTH = 4000
# Telegram сворачивает сообщения длиннее ~8000 символов под «Показать ещё».
# Держим куски заметно ниже этого порога, чтобы ответ читался прямо в чате.
MAX_RICH_REPLY_LENGTH = 7000
# Сколько символов размышлений показываем в раскрытом блоке. Мысли идут в
# одном сообщении с ответом, поэтому их надо держать заметно короче лимита.
REASONING_PREVIEW_CHARS = 1200
CHAT_MAX_TOKENS = 4000
COOLDOWN_SECONDS = 2
AI_TIMEOUT = 180.0
# Для DeepSeek/Qwen: быстро падаем, если хост недоступен, и не держим
# пользователя в тишине минутами при обрыве соединения.
PREMIUM_TIMEOUT = httpx.Timeout(90.0, connect=12.0, write=30.0, pool=12.0)
# Zexkora: reasoning-модели на «Максимально» пишут долго (gpt-6.1-sol
# упирался в 90с), поэтому даём вдвое больше времени.
ZEXKORA_TIMEOUT = httpx.Timeout(180.0, connect=12.0, write=30.0, pool=12.0)
TYPING_INTERVAL = 4.0
FALLBACK_COOLDOWN = 600
PHOTO_SESSION_DELAY = 2.0
MAX_ALBUM_PHOTOS = PHOTO_LIMIT
ADMIN_PAGE_SIZE = 6
STATS_PEOPLE_PAGE_SIZE = 6
BLOCK_REPLY_COOLDOWN = 5.0
RICH_DRAFT_INTERVAL = 1.1
# Живой статус: не чаще одной правки в секунду, чтобы не ловить лимиты Telegram.
STATUS_MIN_INTERVAL = 1.0
# Документ в контексте держим в пределах первого экрана текста: модель
# получает начало файла, а в ответе честно помечается обрезка.
DOC_TEXT_LIMIT = 15000
DOC_CACHE_TTL = 30 * 60
MAX_LINKS_PER_MESSAGE = 2
BALANCE_REFRESH_SECONDS = 3600
BALANCE_ALERT_PERCENT = 20

# Если запускаешь локально и нужен SOCKS-прокси — впиши сюда,
# например "socks5://127.0.0.1:10808". На Render оставь пустым.
PROXY_URL = os.environ.get("PROXY_URL", "")

TRIGGER_ROOTS = ("мох", "mox", "moh")
FALLBACK_TEXT = "Чтобы добавить меня в чат, напишите владельцу @Diotrex."

START_TIME = time.time()

# ============================================================
# ЛОГИ
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("duckduckgo_search").setLevel(logging.WARNING)

# ============================================================
# КЛИЕНТЫ
# ============================================================

bot = Bot(
    token=BOT_TOKEN,
    session=premium.PremiumSession(),
    default=DefaultBotProperties(
        parse_mode="HTML",
        # Ссылки не должны разворачиваться в предпросмотр нигде.
        link_preview=LinkPreviewOptions(is_disabled=True),
    ),
)
dp = Dispatcher()

# Видно в логах Render: по этой строке понятно, что задеплоена свежая версия.
APP_BUILD = "2026-12-05 tokenwave-gemini-vision + aiohttp-middleware"

# Rich Message API появился в свежих aiogram. Если на сервере старая версия,
# честно отключаем «статьи» вместо тихих ошибок на каждом ответе.
RICH_SUPPORTED = hasattr(bot, "send_rich_message") and hasattr(
    bot, "send_rich_message_draft"
)
WIDGET_SUPPORTED = WIDGETS_MODULE and hasattr(bot, "send_widget")
CHECKLIST_SUPPORTED = hasattr(bot, "send_checklist")
if not RICH_SUPPORTED:
    logging.warning(
        "Rich messages недоступны: нужен aiogram>=3.33. "
        "Обновите зависимости и перезапустите сервис."
    )
if not WIDGET_SUPPORTED:
    logging.warning(
        "HTML-виджеты недоступны: нужен aiogram>=3.33 и файл widgets.py."
    )

http_client = httpx.AsyncClient(timeout=AI_TIMEOUT, proxy=PROXY_URL or None)

ai_client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url=GROQ_BASE_URL,
    http_client=http_client,
    max_retries=0,
    timeout=AI_TIMEOUT,
)

studio.configure(
    http_client,
    ai_timeout=AI_TIMEOUT,
    premium_timeout=PREMIUM_TIMEOUT,
    zexkora_timeout=ZEXKORA_TIMEOUT,
)
gateway_client = studio.gateway_client

PROVIDER_CLIENTS: dict[str, DeepSeekClient] = {
    "gateway": gateway_client,
    "apilsin": studio.apilsin_client,
    "octava": studio.octava_client,
    "zexkora": studio.zexkora_client,
    "tokenwave": studio.tokenwave_client,
    "pollinations_free": studio.pollinations_free_client,
    "cloudflare": studio.cloudflare_client,
    "openrouter": studio.openrouter_client,
}

BOT_ID: int | None = None
BOT_USERNAME = ""

_history: dict[int, list[dict]] = {}
_stats: dict[int, int] = {}
_last_request: dict[int, float] = {}
_typing_last: dict[int, float] = {}
_fallback_last: dict[int, float] = {}
_media_cache: dict[tuple[int, int], str] = {}
# Прочитанные документы/страницы: (chat_id, message_id или "last") ->
# (время, подпись, готовый текстовый блок для модели).
_doc_cache: dict[tuple[int, str], tuple[float, str, str]] = {}
_locks: dict[int, asyncio.Lock] = {}
_search_cache: dict[str, tuple[float, list[dict]]] = {}

# Фото-сессии: все подряд идущие фото одного пользователя склеиваются в одну пачку.
_photo_sessions: dict[tuple[int, int], list[Message]] = {}
_photo_tasks: dict[tuple[int, int], asyncio.Task] = {}
_photo_generation: dict[tuple[int, int], int] = {}

# Настройки пользователей и доступы живут в Postgres, здесь — кэш.
_user_settings: dict[int, dict] = {}
_grants: dict[tuple[int, str], dict] = {}
_dm_blacklist: dict[int, dict] = {}
_allowed_users_cache: dict[int, dict] = {}
_groups_cache: dict[int, dict] = {}
_limit_notified: set[tuple[int, str, str]] = set()
_block_reply_last: dict[int, float] = {}
_balance: dict[str, dict] = {}
_balance_alerted: set[str] = set()
_model_blocked: dict[str, str] = {}
# Чек-листы Telegram можно слать только через business-подключение.
_business_connection_id: str | None = None

# Состояние админ-панели
_admin_input: dict[int, dict] = {}
_admin_filter: dict[int, dict] = {}
_db_size_cache = 0
_today_usage_cache: dict[tuple[int, str], int] = {}

GROUP_TYPES = (ChatType.GROUP, ChatType.SUPERGROUP)

# ============================================================
# РЕТРАЙ
# ============================================================


def _parse_duration(value: str) -> float | None:
    """Парсит '9.7875s', '665ms', '1m30s' в секунды."""
    if not value:
        return None
    value = str(value).strip().lower()
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", value)
    if not matches:
        return None
    total = 0.0
    for number, unit in matches:
        amount = float(number)
        if unit == "ms":
            total += amount / 1000.0
        elif unit == "m":
            total += amount * 60.0
        elif unit == "h":
            total += amount * 3600.0
        else:
            total += amount
    return total or None


def retry_after_seconds(error: Exception) -> float | None:
    """Достаёт паузу из Retry-After или текста ошибки Groq."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        for key in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            raw = headers.get(key)
            if raw:
                wait = _parse_duration(raw)
                if wait:
                    return wait

    match = re.search(
        r"try again in\s+([\d.]+\s*(?:ms|s|m|h)?)",
        str(error),
        flags=re.IGNORECASE,
    )
    if match:
        return _parse_duration(match.group(1))
    return None


def is_retryable_error(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 425, 429, 500, 502, 503, 504)

    err = str(error).lower()
    markers = (
        "rate limit",
        "too many requests",
        "temporarily",
        "connect",
        "timed out",
        "timeout",
        "unavailable",
        "high demand",
        "overloaded",
        "service unavailable",
        "internal server error",
    )
    return any(marker in err for marker in markers)


async def with_retry(coro_fn, *args, retries=3, base_wait=2.0, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            return await coro_fn(*args, **kwargs)
        except asyncio.TimeoutError as e:
            last_err = e
            if attempt + 1 >= retries:
                break
            wait = base_wait * (attempt + 1)
            logging.warning(f"Timeout, retry {attempt + 1}/{retries} in {wait}s")
            await asyncio.sleep(wait)
        except Exception as e:
            last_err = e
            if is_retryable_error(e):
                if attempt + 1 >= retries:
                    raise
                wait = base_wait * (attempt + 1)
                # Groq в 429 обычно сам говорит, сколько ждать. Игнорировать
                # это нельзя: 2-4 секунды недостаточно, и все ретраи сгорят.
                retry_after = retry_after_seconds(e)
                if retry_after:
                    wait = max(wait, retry_after + 0.5)
                wait = min(wait, 60.0)
                logging.warning(f"Retry {attempt + 1}/{retries} in {wait:.1f}s: {e}")
                await asyncio.sleep(wait)
                continue
            raise
    raise last_err


def friendly_ai_error(error: Exception) -> str:
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    if status == 429:
        wait = retry_after_seconds(error)
        seconds = int(wait) + 1 if wait else 10
        return f"Слишком много запросов к AI. Подожди примерно {seconds} с и повтори."
    if status in (502, 503, 504):
        return (
            "Провайдер модели временно недоступен. "
            "Попробуй другую модель или повтори позже."
        )
    return str(error)


# ============================================================
# HTML
# ============================================================

FORBIDDEN_TAGS = [
    "ul", "ol", "li", "p", "br", "div", "span", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "tr", "td", "th", "thead", "tbody",
    "img", "video", "audio", "iframe", "section", "article",
]


def placeholder_key(i: int) -> str:
    return f"\x00TAG{i}\x00"


def sanitize_html(text: str) -> str:
    if not text:
        return ""
    for tag in FORBIDDEN_TAGS:
        text = re.sub(rf"</?{tag}\b[^>]*>", "", text, flags=re.IGNORECASE)

    allowed_pattern = re.compile(
        r"</?(?:b|i|u|s|code|pre|blockquote|tg-spoiler|a)(?:\s+[^>]*)?>",
        re.IGNORECASE,
    )
    placeholders: dict[str, str] = {}

    def _hide(match):
        key = placeholder_key(len(placeholders))
        placeholders[key] = match.group(0)
        return key

    text = allowed_pattern.sub(_hide, text)
    text = re.sub(r"&(?!(?:amp|lt|gt|quot|#\d+|#x[0-9a-f]+);)", "&amp;", text, flags=re.I)
    text = text.replace("<", "&lt;").replace(">", "&gt;")

    for key, tag in placeholders.items():
        text = text.replace(key, tag)

    return text


def esc(text) -> str:
    return html.escape(str(text), quote=False)


def plain_text(text) -> str:
    """Убирает HTML-теги: callback-ответы Telegram показываются без разметки."""
    return html.unescape(re.sub(r"<[^>]+>", "", str(text or ""))).strip()


MAX_FILE_BYTES = 1024 * 1024
_FILE_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,12}$")


def safe_filename(name: str) -> str:
    """Санитизирует имя файла: без путей, управляющих символов и пустых имён."""
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    base = re.sub(r"[^\w.\- ()\[\]]+", "_", base, flags=re.UNICODE).strip(" .")
    if not base:
        base = "file.txt"
    stem, dot, ext = base.rpartition(".")
    if not dot or not _FILE_EXT_RE.match(ext):
        if not base.lower().endswith(".txt"):
            base += ".txt"
    return base[:120] or "file.txt"


# ============================================================
# ИМЕНА ПОЛЬЗОВАТЕЛЕЙ
# ============================================================

# В статистике мало одного ID: владельцу нужно видеть, кто это.
# Кэш заполняется из входящих сообщений, а для старых записей — через get_chat.
_user_names: dict[int, dict] = {}
# Все, кто писал боту: имена и ники хранятся в БД и переживают рестарт.
_known_users: dict[int, dict] = {}


async def remember_user(user) -> None:
    """Запоминает имя и ник из входящего сообщения и пишет их в БД."""
    if user is None:
        return
    uid = getattr(user, "id", None)
    if not uid:
        return
    full_name = " ".join(
        part
        for part in (
            getattr(user, "first_name", "") or "",
            getattr(user, "last_name", "") or "",
        )
        if part
    ).strip()
    uid = int(uid)
    info = {
        "user_id": uid,
        "username": getattr(user, "username", "") or "",
        "full_name": full_name or getattr(user, "full_name", "") or "",
    }
    _user_names[uid] = info
    old = _known_users.get(uid) or {}
    _known_users[uid] = info
    if old.get("username") == info["username"] and old.get("full_name") == info["full_name"]:
        return
    await storage.save_known_user(uid, info["username"], info["full_name"])


def cached_user_name(user_id) -> tuple[str, str]:
    uid = int(user_id)
    item = _user_names.get(uid) or _known_users.get(uid) or {}
    if not item:
        # Пользователь мог писать в группу до перезапуска: имена уже
        # лежат в списках доступа/блокировок, берём их оттуда.
        item = (_allowed_users_cache.get(uid) or _dm_blacklist.get(uid) or {})
    if not item:
        for (grant_uid, _provider), grant in _grants.items():
            if int(grant_uid) == uid:
                item = grant
                break
    if item:
        _user_names[uid] = {
            "username": item.get("username") or "",
            "full_name": item.get("full_name") or "",
        }
    return item.get("username") or "", item.get("full_name") or ""


async def resolve_user_name(user_id) -> tuple[str, str]:
    """Достаёт ник и имя через Telegram, если их ещё нет в кэше."""
    uid = int(user_id)
    item = _user_names.get(uid) or _known_users.get(uid) or {}
    if item.get("username") or item.get("full_name"):
        _user_names[uid] = item
        return item.get("username") or "", item.get("full_name") or ""
    username = full_name = ""
    try:
        chat = await bot.get_chat(uid)
        username = getattr(chat, "username", "") or ""
        full_name = " ".join(
            part
            for part in (
                getattr(chat, "first_name", "") or "",
                getattr(chat, "last_name", "") or "",
            )
            if part
        ).strip()
        if not full_name:
            full_name = getattr(chat, "title", "") or ""
    except Exception as e:
        logging.info(f"get_chat({uid}) skipped: {e}")
    if username or full_name:
        info = {"user_id": uid, "username": username, "full_name": full_name}
        _user_names[uid] = info
        _known_users[uid] = info
        await storage.save_known_user(uid, username, full_name)
    else:
        # Не нашли — запоминаем пустышку, чтобы не дёргать Telegram повторно.
        _user_names[uid] = {"username": "", "full_name": ""}
    return username, full_name


async def resolve_user_names(user_ids) -> None:
    """Подтягивает имена для списка ID, не больше 30 за раз."""
    missing = [
        int(uid)
        for uid in dict.fromkeys(user_ids)
        if uid and int(uid) not in _user_names
    ]
    if not missing:
        return
    await asyncio.gather(
        *(resolve_user_name(uid) for uid in missing[:30]),
        return_exceptions=True,
    )


def user_tag(user_id, username: str = "", full_name: str = "") -> str:
    """HTML-подпись «Имя @ник · id» — чтобы в статистике было понятно, кто это."""
    cached_username, cached_full_name = cached_user_name(user_id)
    username = (username or cached_username or "").strip()
    full_name = (full_name or cached_full_name or "").strip()
    parts: list[str] = []
    if full_name:
        parts.append(f"<b>{esc(full_name)}</b>")
    if username:
        parts.append(f"@{esc(username)}")
    label = " ".join(parts)
    if label:
        return f"{label} · <code>{user_id}</code>"
    return f"<code>{user_id}</code>"


def user_plain(user_id, username: str = "", full_name: str = "") -> str:
    """Текстовая подпись для виджетов и списков."""
    cached_username, cached_full_name = cached_user_name(user_id)
    username = (username or cached_username or "").strip()
    full_name = (full_name or cached_full_name or "").strip()
    parts: list[str] = []
    if full_name:
        parts.append(full_name)
    if username:
        parts.append(f"@{username}")
    label = " ".join(parts)
    return f"{label} · {user_id}" if label else str(user_id)


# ============================================================
# КОНТЕКСТ
# ============================================================


def _trim_history(
    history: list[dict], chars_limit: int = HISTORY_STORE_CHARS_LIMIT
) -> list[dict]:
    """Обрезает историю по лимитам и возвращает выброшенные сообщения."""
    dropped: list[dict] = []
    while len(history) > HISTORY_LIMIT:
        dropped.append(history.pop(0))
    total = sum(len(str(m.get("content") or "")) for m in history)
    while len(history) > 1 and total > chars_limit:
        total -= len(str(history[0].get("content") or ""))
        dropped.append(history.pop(0))
    return dropped


async def add_to_history(chat_id: int, role: str, content: str) -> None:
    if not content:
        return
    if chat_id > 0 and not user_context(chat_id):
        return
    history = _history.setdefault(chat_id, [])
    history.append({"role": role, "content": content})
    dropped = _trim_history(history)
    if dropped and chat_id > 0:
        # Выброшенные реплики не теряем: сжимаем их в rolling summary,
        # чтобы модель помнила начало длинного разговора.
        try:
            previous = await storage.get_summary(chat_id, "telegram")
            merged = _extractive_summary(
                dropped, str(previous.get("summary") or "")
            )
            await storage.save_summary(chat_id, "telegram", merged)
        except Exception:
            logging.warning("telegram summary failed")
    await storage.save_context(chat_id, history)


def history_for_model(chat_id: int, model: str) -> list[dict]:
    if chat_id > 0 and not user_context(chat_id):
        return []
    limit = HISTORY_CHARS_LIMIT if model == "groq" else PREMIUM_HISTORY_CHARS_LIMIT
    source = list(_history.get(chat_id, []))
    total = sum(len(str(m.get("content") or "")) for m in source)
    while len(source) > 1 and total > limit:
        total -= len(str(source[0].get("content") or ""))
        source.pop(0)
    return source


async def build_chat_messages(
    chat_id: int,
    model_key: str,
    system_text: str,
    history_entry: str = "",
    extra_entries: list[str] | None = None,
) -> list[dict]:
    """Собирает сообщения для модели.

    При выключенном контексте history_for_model пуст, поэтому текущий
    запрос добавляем сами — модель должна видеть хотя бы его.
    При включённом контексте запись уже в истории и не дублируется.
    ``extra_entries`` — прочитанные документы/страницы: они нужны, когда
    контекст выключен или пользователь отвечает на файл спустя время.
    """
    messages: list[dict] = [{"role": "system", "content": system_text}]
    if chat_id > 0:
        # Сжатая история длинного Telegram-чата: старые сообщения не пропадают.
        try:
            summary = await storage.get_summary(chat_id, "telegram")
        except Exception:
            summary = {}
        summary_text = str(summary.get("summary") or "").strip()
        if summary_text:
            messages.append(
                {
                    "role": "system",
                    "content": "Сжатая история этого чата (старые сообщения):\n"
                    + summary_text,
                }
            )
    messages += [dict(m) for m in history_for_model(chat_id, model_key)]
    existing = {
        str(m.get("content") or "")
        for m in messages[1:]
        if m.get("role") == "user"
    }
    existing_text = "\n".join(existing)
    for entry in extra_entries or []:
        entry = (entry or "").strip()
        if not entry or entry in existing_text:
            continue
        messages.append({"role": "user", "content": entry})
        existing_text = f"{existing_text}\n{entry}"
    if history_entry and history_entry not in existing:
        messages.append({"role": "user", "content": history_entry})
    return messages


async def reset_history(chat_id: int) -> None:
    _history.pop(chat_id, None)
    await storage.delete_context(chat_id)


def get_history_size(chat_id: int) -> int:
    return len(_history.get(chat_id, []))


def chat_lock(chat_id: int) -> asyncio.Lock:
    return _locks.setdefault(chat_id, asyncio.Lock())


def clear_media_cache(chat_id: int) -> None:
    for key in list(_media_cache.keys()):
        if key[0] == chat_id:
            _media_cache.pop(key, None)


def cache_source(chat_id: int, message_id: int | None, label: str, block: str) -> None:
    """Запоминает прочитанный документ/страницу для следующих вопросов."""
    if not block:
        return
    now = time.monotonic()
    value = (now, label, block)
    if message_id:
        _doc_cache[(chat_id, str(message_id))] = value
    _doc_cache[(chat_id, "last")] = value
    # Не даём кэшу расти бесконечно.
    if len(_doc_cache) > 200:
        for key in list(_doc_cache.keys())[:50]:
            _doc_cache.pop(key, None)


def get_cached_source(chat_id: int, message_id: int | None = None):
    key = (chat_id, str(message_id) if message_id else "last")
    item = _doc_cache.get(key)
    if not item:
        return None
    saved_at, label, block = item
    if time.monotonic() - saved_at > DOC_CACHE_TTL:
        _doc_cache.pop(key, None)
        return None
    return label, block


def clear_doc_cache(chat_id: int) -> None:
    for key in list(_doc_cache.keys()):
        if key[0] == chat_id:
            _doc_cache.pop(key, None)


def cancel_photo_sessions(chat_id: int) -> None:
    for key in list(_photo_sessions.keys()):
        if key[0] == chat_id:
            _photo_sessions.pop(key, None)
            _photo_generation[key] = _photo_generation.get(key, 0) + 1
            task = _photo_tasks.pop(key, None)
            if task and not task.done():
                task.cancel()


async def clear_chat_context(chat_id: int) -> None:
    await reset_history(chat_id)
    clear_media_cache(chat_id)
    clear_doc_cache(chat_id)
    cancel_photo_sessions(chat_id)


# ============================================================
# ПРОВЕРКИ
# ============================================================


def is_whitelisted(chat_id: int) -> bool:
    return chat_id in ALLOWED_GROUPS


def is_private(message: Message) -> bool:
    return message.chat.type == ChatType.PRIVATE


def is_reply_to_bot(message: Message) -> bool:
    reply = message.reply_to_message
    if not reply or not reply.from_user:
        return False
    return BOT_ID is not None and reply.from_user.id == BOT_ID


def is_on_cooldown(message: Message) -> bool:
    user = message.from_user
    if not user:
        return False
    now = time.time()
    last = _last_request.get(user.id, 0)
    if now - last < COOLDOWN_SECONDS:
        return True
    _last_request[user.id] = now
    return False


def can_send_fallback(chat_id: int) -> bool:
    now = time.time()
    if now - _fallback_last.get(chat_id, 0) < FALLBACK_COOLDOWN:
        return False
    _fallback_last[chat_id] = now
    return True


# ============================================================
# МОДЕЛИ, ДОСТУП И НАСТРОЙКИ
# ============================================================


DEFAULT_SETTINGS = {
    "model": "groq",
    "rich": True,
    "deepthink": "off",
    "search": "on",
    "length": "normal",
    "agent": False,
    "format": True,
    "model_free": "",
    "model_paid": "",
    "model_section": studio.FREE,
    "context": True,
    "footer": True,
    "footer_parts": "",
    "temperature": 0.7,
    "custom_prompt": "",
    # Зрение: auto — нативное у модели, иначе выбранная внешняя;
    # native — только нативное; external — всегда внешняя.
    "vision_mode": "auto",
    "vision_model": "groq_qwen38",
}

# Внешние модели распознавания фото. Ключи стабильные: их присылают клиенты.
VISION_MODEL_LABELS = {
    "groq_qwen38": "Groq Qwen 3.8 27B",
    "gemini_35_pro": "Gemini 3.5 Pro",
    "gemini_35_flash": "Gemini 3.5 Flash",
    "tokenwave_neon": "Gemini 4 Neon · TokenWave",
    "tokenwave_argon": "Gemini 4 Argon · TokenWave",
    "tokenwave_hydrogen": "Gemini 4 Hydrogen · TokenWave",
    "tokenwave_38_flash": "Gemini 3.8 Flash · TokenWave",
    "tokenwave_36_flash": "Gemini 3.6 Flash · TokenWave",
    "tokenwave_25_flash": "Gemini 2.5 Flash · TokenWave",
}
VISION_MODES = ("auto", "native", "external")
VISION_GEMINI_MODELS = {
    "gemini_35_pro": "gemini-3.5-pro",
    "gemini_35_flash": "gemini-3.5-flash",
}
VISION_TOKENWAVE_MODELS = {
    "tokenwave_neon": "gemini-4-neon",
    "tokenwave_argon": "gemini-4-argon",
    "tokenwave_hydrogen": "gemini-4-hydrogen",
    "tokenwave_38_flash": "gemini-3.8-flash",
    "tokenwave_36_flash": "gemini-3.6-flash",
    "tokenwave_25_flash": "gemini-2.5-flash",
}


# Пункты подписи под ответом: у каждого своя кнопка в /profile.
FOOTER_PARTS: tuple[tuple[str, str], ...] = (
    ("model", "Модель"),
    ("tokens", "Токены"),
    ("speed", "Скорость"),
    ("time", "Время"),
    ("price", "Цена"),
    ("charge", "Списание"),
    ("photo", "Фото"),
    ("voice", "Голос"),
    ("search", "Поиск"),
    ("action", "Действие"),
)
FOOTER_PARTS_ALL = {key: True for key, _label in FOOTER_PARTS}


def footer_parts(user_id: int | None) -> dict[str, bool]:
    """Какие пункты показывать в подписи. По умолчанию — все."""
    parts = dict(FOOTER_PARTS_ALL)
    if user_id is None:
        return parts
    raw = user_settings(user_id).get("footer_parts") or ""
    if not raw:
        return parts
    try:
        saved = json.loads(raw)
    except Exception:
        return parts
    if not isinstance(saved, dict):
        return parts
    for key in parts:
        if key in saved:
            parts[key] = bool(saved[key])
    # Старая настройка «Цена/списание» управляла обоими пунктами.
    if "charge" not in saved and "price" in saved:
        parts["charge"] = bool(saved["price"])
    return parts


async def save_footer_parts(user_id: int, parts: dict[str, bool]) -> None:
    """Сохраняет набор пунктов подписи в настройках."""
    payload = {key: bool(parts.get(key, True)) for key, _label in FOOTER_PARTS}
    await save_toggle(user_id, "footer_parts", json.dumps(payload))


def normalize_model_key(key: str | None) -> str:
    """Приводит старые ключи (deepseek, groq, qwen) к ключам каталога."""
    raw = str(key or "").strip()
    return MODEL_ALIASES.get(raw, raw)


def is_owner(user_id: int | None) -> bool:
    return user_id is not None and int(user_id) == OWNER_ID


def default_model_for_section(section: str) -> str:
    """Рабочая модель по умолчанию для раздела free/paid."""
    preferred = (
        studio.DEFAULT_PAID_MODEL if section == studio.PAID else studio.DEFAULT_FREE_MODEL
    )
    if preferred and preferred in MODEL_REGISTRY:
        return preferred
    for spec in studio.all_specs(section):
        if spec.get("key") in MODEL_REGISTRY and not spec.get("unavailable"):
            return spec["key"]
    for key, info in MODEL_REGISTRY.items():
        if info.get("section") == section and not info.get("unavailable"):
            return key
    return next(iter(MODEL_REGISTRY), preferred)


def user_settings(user_id: int | None) -> dict:
    if user_id is None:
        return dict(DEFAULT_SETTINGS)
    settings = _user_settings.setdefault(int(user_id), dict(DEFAULT_SETTINGS))
    # Мягко переносим настройки из старых версий.
    if settings.get("deepthink") == "low":
        settings["deepthink"] = "medium"
    if settings.get("search") in ("auto", "always"):
        settings["search"] = "on"
    if settings.get("length") not in LENGTH_ORDER:
        settings["length"] = "normal"
    if settings.get("model_section") not in (studio.FREE, studio.PAID):
        settings["model_section"] = studio.FREE
    # Проверяем сохранённые ключи моделей по живому каталогу.
    for section, field_name in ((studio.FREE, "model_free"), (studio.PAID, "model_paid")):
        key = normalize_model_key(settings.get(field_name) or "")
        if key not in MODEL_REGISTRY or MODEL_REGISTRY[key].get("unavailable"):
            key = default_model_for_section(section)
        settings[field_name] = key
    return settings


def provider_of(model_key: str) -> str:
    info = MODEL_REGISTRY.get(normalize_model_key(model_key)) or {}
    return info.get("provider", "groq")


def usage_requests_only(usage: dict) -> int:
    """Сумма запросов из usage_daily без строк пулов (pool_* хранят токены)."""
    return sum(
        int(value or 0)
        for (_uid, provider), value in (usage or {}).items()
        if not str(provider).startswith("pool_")
    )


def usage_people_only(usage: dict) -> int:
    return len(
        {
            uid
            for (uid, provider), value in (usage or {}).items()
            if not str(provider).startswith("pool_") and int(value or 0) > 0
        }
    )


def user_section(user_id: int | None) -> str:
    if user_id is None:
        return studio.FREE
    section = user_settings(user_id).get("model_section", studio.FREE)
    return section if section in (studio.FREE, studio.PAID) else studio.FREE


def section_model(user_id: int | None, section: str) -> str:
    if user_id is None:
        return default_model_for_section(section)
    settings = user_settings(user_id)
    field = "model_paid" if section == studio.PAID else "model_free"
    key = normalize_model_key(settings.get(field) or "")
    if key not in MODEL_REGISTRY or MODEL_REGISTRY[key].get("unavailable"):
        key = default_model_for_section(section)
    return key


def selected_model(user_id: int | None) -> str:
    """Выбранная модель текущего раздела пользователя."""
    return section_model(user_id, user_section(user_id))


def model_label(model_key: str) -> str:
    info = MODEL_REGISTRY.get(normalize_model_key(model_key))
    return info["label"] if info else str(model_key)


# ------------------------------------------------------------------
# Дневные пулы токенов: free 300к, paid 150к. Владелец — безлимит.
# ------------------------------------------------------------------


async def pool_used(user_id: int | None, section: str) -> int:
    if user_id is None:
        return 0
    return await storage.get_usage(int(user_id), f"pool_{section}", msk_today())


async def pool_remaining(user_id: int | None, section: str) -> int:
    limit = studio.pool_limit(section)
    if is_owner(user_id):
        return limit
    used = await pool_used(user_id, section)
    return max(0, limit - used)


async def pool_used_raw(user_id: int | None, section: str) -> int:
    """Реальные токены за день, без коэффициентов."""
    if user_id is None:
        return 0
    return await storage.get_usage(int(user_id), f"pool_{section}_raw", msk_today())


def charged_tokens(model_key: str, tokens: int) -> int:
    """Сколько токенов реально списывается с баланса провайдера.

    Octav списывает usage × коэффициент модели, поэтому в
    дневной лимит идёт именно списанное, а не «сырое» количество токенов.
    """
    try:
        raw = int(tokens or 0)
    except Exception:
        return 0
    if raw <= 0:
        return 0
    info = MODEL_REGISTRY.get(normalize_model_key(model_key)) or {}
    coefficient = float(info.get("coefficient") or 1.0)
    return max(0, int(round(raw * coefficient)))


async def pool_add(user_id: int | None, section: str, tokens: int) -> None:
    if user_id is None or tokens is None or int(tokens) <= 0:
        return
    if is_owner(user_id):
        return
    await storage.add_tokens(int(user_id), section, msk_today(), int(tokens))


async def pool_add_raw(user_id: int | None, section: str, tokens: int) -> None:
    if user_id is None or tokens is None or int(tokens) <= 0:
        return
    if is_owner(user_id):
        return
    await storage.add_tokens(int(user_id), f"{section}_raw", msk_today(), int(tokens))


async def pool_charge(
    user_id: int | None, section: str, model_key: str, tokens: int
) -> None:
    """Пишет в лимит списанные токены и отдельно — реальные."""
    try:
        raw = int(tokens or 0)
    except Exception:
        return
    if raw <= 0:
        return
    charged = charged_tokens(model_key, raw)
    provider = provider_of(model_key)
    try:
        # Отдельно от токенов пула: сколько запросов прошло через шлюз.
        await storage.inc_usage(int(user_id or 0), provider, msk_today())
    except Exception:
        logging.exception("usage counter failed")
    if provider == "octava":
        # Расход реального баланса шлюза: пишем даже для владельца.
        await storage.add_tokens(
            int(user_id or 0), provider, msk_today(), charged
        )
    await pool_add(user_id, section, charged)
    await pool_add_raw(user_id, section, raw)


# Раньше один апстрим приходил под разными id и статистика их склеивала.
# Теперь id в каталоге различаются, поэтому склейка пустая: в статистике
# видно ровно ту модель, что выбрана. Префикс «provider/» по-прежнему
# отрезается в canonical_model_name().
MODEL_DISPLAY_ALIASES: dict[str, str] = {}


def canonical_model_name(name: str) -> str:
    raw = str(name or "").strip()
    if not raw:
        return ""
    if raw in MODEL_DISPLAY_ALIASES:
        return MODEL_DISPLAY_ALIASES[raw]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    return MODEL_DISPLAY_ALIASES.get(raw, raw)


def merge_stats_models(rows, limit: int = 8) -> list[dict]:
    """Склеивает строки статистики по каноническому имени модели."""
    merged: dict[str, dict] = {}
    for row in rows or []:
        name = canonical_model_name(row.get("model")) or "?"
        item = merged.setdefault(
            name,
            {
                "model": name,
                "provider": row.get("provider") or "",
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
                "credit": 0.0,
            },
        )
        provider = row.get("provider") or ""
        if provider and provider not in item["provider"].split("/"):
            item["provider"] = (item["provider"] + "/" + provider).strip("/")
        item["calls"] += int(row.get("calls") or 0)
        for token_field in (
            "prompt_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "cached_tokens",
            "total_tokens",
        ):
            item[token_field] += int(row.get(token_field) or 0)
        item["credit"] += float(row.get("credit") or 0)
    return sorted(
        merged.values(),
        key=lambda r: (r["total_tokens"], r["calls"]),
        reverse=True,
    )[:limit]


def is_blacklisted(user_id: int | None) -> bool:
    return user_id is not None and int(user_id) in _dm_blacklist


def is_allowed_user(user_id: int | None) -> bool:
    """Белый список ЛС: владелец и добавленные пользователи."""
    if user_id is None:
        return False
    if int(user_id) == OWNER_ID:
        return True
    return int(user_id) in ALLOWED_USERS


def msk_now() -> datetime:
    return datetime.now(MSK)


def msk_today() -> date:
    return msk_now().date()


def msk_day_start(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=MSK).astimezone(timezone.utc)


async def notify_pool_exhausted(message: Message, section: str | None = None) -> None:
    """Дневной пул токенов исчерпан: показываем ошибку и кнопку другого раздела."""
    section = section or studio.FREE
    other = studio.PAID if section == studio.FREE else studio.FREE
    limit = studio.pool_limit(section)
    text = (
        f"⚠️ Дневной пул {studio.SECTION_LABELS.get(section, section)} исчерпан "
        f"({fmt_int(limit)} токенов). Сброс в 00:00 МСК.\n\n"
        f"Можно перейти в {studio.SECTION_LABELS.get(other, other)}."
    )
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"Перейти в {studio.SECTION_LABELS.get(other, other)}",
                    callback_data=f"models:sec:{other}",
                )
            ]
        ]
    )
    try:
        await message.reply(text, reply_markup=kb)
    except Exception:
        try:
            await message.answer(text, reply_markup=kb)
        except Exception:
            pass


async def resolve_model(user_id: int | None, private: bool) -> str:
    """Возвращает модель для запроса.

    В группах — только бесплатный раздел. Пустая строка означает, что
    дневной пул раздела исчерпан: вызывающий код показывает ошибку.
    """
    if not private:
        key = section_model(user_id, studio.FREE)
        if key not in MODEL_REGISTRY:
            key = default_model_for_section(studio.FREE)
        if not is_owner(user_id) and await pool_remaining(user_id, studio.FREE) <= 0:
            return ""
        return key
    if user_id is None:
        return default_model_for_section(studio.FREE)
    section = user_section(user_id)
    key = section_model(user_id, section)
    if not is_owner(user_id) and await pool_remaining(user_id, section) <= 0:
        return ""
    return key


async def set_model_for_user(user_id: int, model_key: str) -> tuple[bool, str]:
    """Переключает модель. Контекст и кэш фото сохраняются."""
    model_key = normalize_model_key(model_key)
    if model_key not in MODEL_REGISTRY:
        return False, "Неизвестная модель."
    unavailable = MODEL_REGISTRY[model_key].get("unavailable")
    if unavailable:
        reason = MODEL_REGISTRY[model_key].get("status") or "недоступна"
        return False, f"Модель {model_label(model_key)} сейчас {reason}."
    if model_key in _model_blocked:
        return False, f"Модель {model_label(model_key)} сейчас недоступна."
    info = MODEL_REGISTRY[model_key]
    section = info.get("section", studio.FREE)
    field = "model_paid" if section == studio.PAID else "model_free"
    settings = user_settings(user_id)
    if settings.get(field) == model_key and settings.get("model_section") == section:
        return True, f"Уже выбрана модель {model_label(model_key)}."
    settings[field] = model_key
    settings["model_section"] = section
    settings["model"] = model_key
    await storage.save_user_settings(
        int(user_id),
        **{field: model_key, "model_section": section, "model": model_key},
    )
    note = ""
    if not is_owner(user_id):
        left = await pool_remaining(user_id, section)
        note = (
            f"\nОсталось сегодня: {fmt_int(left)} ток."
            if left > 0
            else "\nПул этого раздела на сегодня исчерпан."
        )
    return (
        True,
        f"Модель переключена на {model_label(model_key)}. Контекст сохранён.{note}",
    )


async def save_toggle(user_id: int, field: str, value) -> None:
    settings = user_settings(user_id)
    settings[field] = value
    await storage.save_user_settings(int(user_id), **{field: value})


async def activate_section(user_id: int, section: str) -> None:
    """Переключает раздел Free/Paid сразу вместе с его моделью."""
    if section not in (studio.FREE, studio.PAID):
        section = studio.FREE
    model_key = section_model(user_id, section)
    field = "model_paid" if section == studio.PAID else "model_free"
    settings = user_settings(user_id)
    settings["model_section"] = section
    settings[field] = model_key
    settings["model"] = model_key
    await storage.save_user_settings(
        int(user_id),
        model_section=section,
        **{field: model_key, "model": model_key},
    )


def user_rich(user_id: int | None) -> bool:
    return bool(user_settings(user_id).get("rich", True))


def user_formatting(user_id: int | None) -> bool:
    return bool(user_settings(user_id).get("format", True))


def user_effort(user_id: int | None) -> str:
    level = user_settings(user_id).get("deepthink", "off")
    if level == "low":
        level = "medium"
    return level if level in EFFORT_ORDER else "off"


def user_search_on(user_id: int | None) -> bool:
    return user_settings(user_id).get("search", "on") != "off"


def user_length(user_id: int | None) -> str:
    length = user_settings(user_id).get("length", "normal")
    return length if length in LENGTH_ORDER else "normal"


def user_agent(user_id: int | None) -> bool:
    return bool(user_settings(user_id).get("agent", False))


def user_context(user_id: int | None) -> bool:
    if user_id is None:
        return True
    return bool(user_settings(user_id).get("context", True))


def user_temperature(user_id: int | None) -> float:
    """Температура ответа: 0 — строго, 2 — максимально творчески."""
    raw = user_settings(user_id).get("temperature", 0.7)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.7
    return max(0.0, min(2.0, value))


def user_custom_prompt(user_id: int | None) -> str:
    """Свой системный промпт пользователя (может быть пустым)."""
    if user_id is None:
        return ""
    return str(user_settings(user_id).get("custom_prompt") or "").strip()


def user_vision_mode(user_id: int | None) -> str:
    """Как обрабатывать фото: auto | native | external."""
    mode = str(user_settings(user_id).get("vision_mode") or "auto").strip().lower()
    return mode if mode in VISION_MODES else "auto"


def user_vision_model(user_id: int | None) -> str:
    """Какая внешняя модель распознаёт фото."""
    key = str(user_settings(user_id).get("vision_model") or "").strip()
    if key not in VISION_MODEL_LABELS:
        return "groq_qwen38"
    # Платное зрение TokenWave доступно только в платном разделе.
    if key in VISION_TOKENWAVE_MODELS and user_section(user_id) != studio.PAID:
        return "groq_qwen38"
    return key


def user_footer(user_id: int | None) -> bool:
    if user_id is None:
        return True
    return bool(user_settings(user_id).get("footer", True))


async def safe_typing(chat_id: int) -> None:
    now = time.time()
    if now - _typing_last.get(chat_id, 0) < TYPING_INTERVAL:
        return
    _typing_last[chat_id] = now
    try:
        await bot.send_chat_action(chat_id, ChatAction.TYPING)
    except Exception:
        pass


async def keep_typing(chat_id: int) -> None:
    """Держит «печатает…», пока модель отвечает, чтобы бот не выглядел зависшим."""
    try:
        while True:
            await safe_typing(chat_id)
            await asyncio.sleep(TYPING_INTERVAL)
    except asyncio.CancelledError:
        raise


# ============================================================
# ИМЕНА И ТРИГГЕРЫ
# ============================================================


def display_user(user) -> str:
    if user is None:
        return "Аноним"
    name = (user.first_name or user.username or f"id{user.id}").strip()
    return f"{name} ({user.id})"


def username_of(user) -> str:
    if user is None:
        return ""
    return user.username or user.full_name or str(user.id)


@dataclass
class Track:
    request_id: int | None
    user_id: int | None
    chat_id: int | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    kind: str = ""
    prompt: str = ""
    model_key: str = ""
    external: dict[str, int] = field(default_factory=dict)
    elapsed: float = 0.0
    search_calls: int = 0
    cost_usd: float = 0.0

    def add_external(self, name: str, tokens: int) -> None:
        if tokens is None or int(tokens) <= 0:
            return
        self.external[name] = self.external.get(name, 0) + int(tokens)


async def begin_request(
    message: Message,
    *,
    kind: str,
    prompt: str,
    model: str | None,
    is_request: bool = True,
) -> Track:
    user = message.from_user
    request_id = await storage.create_request(
        user_id=user.id if user else None,
        username=username_of(user),
        chat_id=message.chat.id,
        chat_type=str(message.chat.type),
        kind=kind,
        is_request=is_request,
        model=model,
        prompt_preview=prompt or "",
    )
    return Track(
        request_id=request_id,
        user_id=user.id if user else None,
        chat_id=message.chat.id,
        kind=kind,
        prompt=prompt or "",
        model_key=normalize_model_key(model or ""),
    )


async def finish_track(
    track: Track | None,
    *,
    status: str = "ok",
    error: str = "",
    latency_ms: int | None = None,
    model: str | None = None,
    tools: str = "",
) -> None:
    if track is None:
        return
    await storage.finish_request(
        track.request_id,
        status=status,
        error=error,
        latency_ms=latency_ms,
        model=model,
        tools=tools,
    )
    username, full_name = cached_user_name(track.user_id) if track.user_id else ("", "")
    await storage.add_event(
        kind=track.kind or "request",
        user_id=track.user_id,
        username=username or full_name,
        chat_id=track.chat_id,
        model=model or track.model_key,
        text=track.prompt,
        tokens=int(track.total_tokens or 0),
        latency_ms=latency_ms,
        status=status,
        error=error,
    )


async def log_group_event(message: Message, text: str, kind: str = "group_message") -> None:
    """Пишет сообщение группы только в журнал событий.

    В «Запросы» попадают лишь обращения к боту, на которые он отвечает.
    Обычные сообщения нужны как контекст и для статистики, поэтому строку
    запроса для них больше не создаём.
    """
    user = message.from_user
    await storage.add_event(
        kind=kind,
        user_id=user.id if user else None,
        username=username_of(user),
        chat_id=message.chat.id,
        text=text or media_placeholder(message),
        status="logged",
    )


async def record_blocked(message: Message) -> None:
    await log_group_event(message, message.text or message.caption or "", kind="blocked_dm")


def first_word(text: str) -> str:
    m = re.match(r"[\w@]+", (text or "").lstrip())
    return m.group(0) if m else ""


def is_trigger_word(word: str) -> bool:
    w = (word or "").lstrip("@").lower()
    if not w:
        return False
    return any(w.startswith(root) for root in TRIGGER_ROOTS)


def starts_with_trigger(text: str) -> bool:
    return bool(text) and is_trigger_word(first_word(text))


def mentions_bot(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    if "@m0xaibot" in lowered:
        return True
    if BOT_USERNAME and f"@{BOT_USERNAME.lower()}" in lowered:
        return True
    return False


def strip_triggers(text: str) -> str:
    t = (text or "").strip()
    word = first_word(t)
    if word and is_trigger_word(word):
        t = t[t.find(word) + len(word):]
    if BOT_USERNAME:
        t = re.sub(rf"@{re.escape(BOT_USERNAME)}\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"@m0xaibot\b", " ", t, flags=re.IGNORECASE)
    return t.strip(" \t\n,.:;!?—-")


def is_addressed(message: Message, text: str | None) -> bool:
    if is_private(message):
        return True
    if is_reply_to_bot(message):
        return True
    if text and (starts_with_trigger(text) or mentions_bot(text)):
        return True
    return False


# ============================================================
# РАЗНОЕ
# ============================================================

SEARCH_VERBS = (
    "поищи", "поищи-ка", "найди", "загугли", "погугли", "search",
    "проверь в интернете", "посмотри в интернете", "глянь в интернете",
)


def has_search_verb(text: str) -> bool:
    lowered = (text or "").lower()
    return any(v in lowered for v in SEARCH_VERBS)


def format_uptime() -> str:
    delta = int(time.time() - START_TIME)
    hours = delta // 3600
    minutes = (delta % 3600) // 60
    seconds = delta % 60
    if hours > 0:
        return f"{hours}ч {minutes}м {seconds}с"
    if minutes > 0:
        return f"{minutes}м {seconds}с"
    return f"{seconds}с"


def media_placeholder(message: Message) -> str:
    if message.photo:
        return "[фото]"
    if message.voice:
        return "[голосовое]"
    if message.audio:
        return "[аудио]"
    if message.sticker:
        return "[стикер]"
    if message.animation:
        return "[гиф]"
    if message.video:
        return "[видео]"
    if message.video_note:
        return "[кружок]"
    if message.document:
        return "[документ]"
    if message.location:
        return "[гео]"
    if message.contact:
        return "[контакт]"
    if message.poll:
        return "[опрос]"
    if message.dice:
        return "[кубик]"
    return ""

# ============================================================
# СИСТЕМНЫЙ ПРОМПТ
# ============================================================

# Промпты вынесены в prompts.py — их можно редактировать отдельно.


def system_prompt(
    spec: dict | None = None,
    *,
    rich: bool = False,
    length: str = "normal",
    agent: bool = False,
    formatting: bool = True,
    app: bool = False,
    custom_prompt: str = "",
    task: str = "",
) -> str:
    if app:
        fmt = APP_FORMAT
    elif rich:
        fmt = RICH_FORMAT
    elif formatting:
        fmt = CLASSIC_FORMAT
    else:
        fmt = PLAIN_FORMAT
    length_block = LENGTH_INSTRUCTIONS.get(length) or LENGTH_INSTRUCTIONS["normal"]
    parts = [APP_CORE if app else SYSTEM_PROMPT_BASE]
    if custom_prompt:
        # Личные пожелания пользователя важнее общих правил стиля.
        parts.append(
            "Пожелания пользователя по стилю ответов (соблюдай их):\n"
            + custom_prompt.strip()
        )
    if agent:
        parts.append(APP_AGENT_INSTRUCTIONS if app else AGENT_INSTRUCTIONS)
    parts.append(fmt)
    if app:
        parts.append(APP_STYLE)
        # Эталон формы и микро-инструкция под тип задачи. Без них модели
        # скатываются в «простыню» или индented-списки вместо Markdown.
        parts.append(APP_EXAMPLE)
        task_block = TASK_INSTRUCTIONS.get(task or "")
        if task_block:
            parts.append(task_block)
    elif rich or formatting:
        # Telegram: те же микро-инструкции, но с HTML-разметкой канала.
        # В PLAIN-режиме (без разметки) теги показывались бы как текст.
        task_block = TASK_INSTRUCTIONS_HTML.get(task or "")
        if task_block:
            parts.append(task_block)
    parts.append(length_block)
    parts.append(f"Сегодня: {date.today().isoformat()}.")
    return "\n\n".join(parts)


def with_length_hint(
    messages: list[dict], length: str, *, style: bool = False
) -> list[dict]:
    """Повторяет выбранную длину в последнем сообщении пользователя.

    Длину из system-промпта модели часто не слушают: Claude Opus на вопрос
    «что такое X» отвечает одним абзацем даже в режиме «Максимально», хотя
    тот же вопрос с припиской «подробно» разворачивает на лист. max_tokens
    здесь не помогает — это только потолок, а не просьба писать больше.
    Поэтому дублируем длину там, где она весит больше всего. Историю не
    трогаем: возвращаем копию списка с новым последним user-сообщением.

    ``style=True`` добавляет к подсказке короткое напоминание о структуре:
    в приложении и на сайте ответы должны выглядеть как у DeepSeek/Qwen.
    """
    hint = LENGTH_HINTS.get(length) or LENGTH_HINTS["normal"]
    if style:
        hint += (
            "\nОформи ответ структурно: короткое вступление, 3–6 пунктов с "
            "**жирными** ключевыми словами, при необходимости короткий итог."
        )
    result = list(messages)
    for index in range(len(result) - 1, -1, -1):
        message = result[index]
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            result[index] = {
                **message,
                "content": content.rstrip() + "\n\n" + hint,
            }
        elif isinstance(content, list):
            # Мультимодальное сообщение: текстовая часть идёт первой.
            parts = [dict(p) if isinstance(p, dict) else p for p in content]
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "text":
                    part["text"] = str(part.get("text") or "").rstrip() + "\n\n" + hint
                    break
            else:
                parts.append({"type": "text", "text": hint})
            result[index] = {**message, "content": parts}
        break
    return result


# ============================================================
# ТИП ЗАДАЧИ: СТИЛЬ, ТЕМПЕРАТУРА, ЧИСТКА ФОРМАТА
# ============================================================

_TASK_CODE_RE = re.compile(
    r"```|(?:^|\s)(?:def|class|function|import|from|const|let|var|public|"
    r"private|async|await)\s|"
    r"\b(?:python|javascript|typescript|java|kotlin|swift|golang|rust|c\+\+|"
    r"c#|php|sql|html|css|dart|flutter|react|vue|node\.js)\b|"
    r"напиши\w*\s+(?:код|функци|скрипт|программ)|"
    r"исправ\w*\s+ошибк|debug|traceback|stack trace",
    re.IGNORECASE,
)
_TASK_MATH_RE = re.compile(
    r"\b(?:реш\w*|посчита\w*|вычисл\w*|уравнени\w*|пример\w*|процент\w*|"
    r"сколько будет|производн\w*|интеграл\w*|найди x)\b|"
    r"\d+\s*[+\-*/^=]\s*\d+",
    re.IGNORECASE,
)
_TASK_TRANSLATE_RE = re.compile(
    r"\b(?:перевед\w*|перевод\w*|на английск\w*|на русск\w*|на немецк\w*|"
    r"на французск\w*|translation|translate)\b",
    re.IGNORECASE,
)
_TASK_SUMMARY_RE = re.compile(
    r"\b(?:сократ\w*|кратко перескаж\w*|перескаж\w* кратко|суть|тезисно|"
    r"выдели главное|сделай выжимку|summary)\b",
    re.IGNORECASE,
)
_TASK_COMPARE_RE = re.compile(
    r"\b(?:сравн\w*|разниц\w*|чем отлича\w*|что лучше)\b",
    re.IGNORECASE,
)
_TASK_HOWTO_RE = re.compile(
    r"\b(?:как\s+(?:настро|сдела|установ|подключ|созда|исправ|научи)\w*|"
    r"инструкци\w*|пошагов\w*|шаги|гайд|туториал)\b",
    re.IGNORECASE,
)
_TASK_CREATIVE_RE = re.compile(
    r"\b(?:напиши|сочини|придумай)\s+(?:рассказ\w*|стих\w*|сказк\w*|"
    r"поздравлен\w*|песн\w*|шутк\w*|анекдот\w*|сценар\w*|письмо|пост\w*|"
    r"текст для)\b|"
    r"\b(?:стихотворени\w*|рассказ\w*|сказк\w*)\b",
    re.IGNORECASE,
)
_TASK_FACTUAL_RE = re.compile(
    r"\b(?:что такое|кто такой|что значит|объясн\w*|расскаж\w*|почему|"
    r"зачем|как работает|определени\w*)\b",
    re.IGNORECASE,
)
_TASK_CHAT_RE = re.compile(
    r"^(?:привет|здравствуй|хай|добрый день|добрый вечер|спасибо|спс|"
    r"ок|хорошо|как дела|что делаешь)[!.? ]*$",
    re.IGNORECASE,
)

# Базовая температура под тип задачи. None — берём личную настройку.
_TASK_TEMPERATURE = {
    "code": 0.2,
    "math": 0.15,
    "translate": 0.2,
    "summary": 0.3,
    "compare": 0.4,
    "howto": 0.4,
    "factual": 0.5,
    "creative": 0.9,
    "chat": None,
}


def classify_task(text: str) -> str:
    """Определяет тип задачи по последнему сообщению пользователя.

    Нужен, чтобы код и расчёты не «фантазировали», а творческие тексты не
    становились сухими. Это дешёвая эвристика без вызова модели.
    """
    raw = " ".join(str(text or "").split())
    if not raw:
        return "chat"
    if _TASK_CHAT_RE.match(raw):
        return "chat"
    if _TASK_CODE_RE.search(raw):
        return "code"
    if _TASK_MATH_RE.search(raw):
        return "math"
    if _TASK_TRANSLATE_RE.search(raw):
        return "translate"
    if _TASK_SUMMARY_RE.search(raw):
        return "summary"
    if _TASK_COMPARE_RE.search(raw):
        return "compare"
    if _TASK_HOWTO_RE.search(raw):
        return "howto"
    if _TASK_CREATIVE_RE.search(raw):
        return "creative"
    if "?" in raw or _TASK_FACTUAL_RE.search(raw):
        return "factual"
    return "chat"


def task_temperature(task: str, user_temp: float = 0.7) -> float:
    """Температура с учётом задачи и личной настройки пользователя.

    Для точных задач настройка может только уменьшить свободу, для
    творческих — только увеличить. Так пользователь сохраняет контроль,
    но код и расчёты по умолчанию не «плывут».
    """
    base = _TASK_TEMPERATURE.get(task or "")
    user = max(0.0, min(2.0, float(user_temp)))
    if base is None:
        return user
    if task == "creative":
        return max(user, base)
    return min(user, base)


# Невидимые и управляющие символы, которые часто приносит веб-поиск.
# FE0E/FE0F не трогаем: это законные селекторы стиля эмодзи.
_ZERO_WIDTH_RE = re.compile(
    r"[\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    r"\ufe00-\ufe0d\ufeff]"
)
_INDENTED_BULLET_RE = re.compile(r"^[ \t]{2,}[-*][ \t]+")
_INDENTED_NUM_RE = re.compile(r"^[ \t]{2,}(\d{1,3})[.)][ \t]+")
_LEADING_BULLET_RE = re.compile(r"^[ \t]*[•·▪◦‣][ \t]+")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_INDENTED_LINE_RE = re.compile(r"^ {4,}\S")
_CODEISH_RE = re.compile(
    r"[{}]|^\s*(?:def|class|function|import|from|const|let|var|"
    r"#include|<\?php|SELECT|INSERT|UPDATE|return|if|for|while|"
    r"print|console\.log|public|private|static|void|async|await)\b|"
    r"\w+\s*=\s*[^=]",
    re.IGNORECASE,
)
_LIST_LINE_RE = re.compile(r"^(?:[-*+]|\d{1,3}[.)])\s+\S")
_HEADING_RE = re.compile(r"^#{1,6}\s")
# Приложение и сайт рисуют заголовки только до ####. Уровни 5–6 и хвостовые
# решётки («## Заголовок ##») показывались бы как обычный текст.
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_QUOTE_RE = re.compile(r"^>\s?")
# Вступления, которые модели любят добавлять перед сутью. Убираем только
# когда это отдельная первая строка, а не часть творческого текста.
_OPENER_RE = re.compile(
    r"^(?:конечно|разумеется|безусловно|отличный вопрос|хороший вопрос|"
    r"интересный вопрос|с удовольствием|давай(?:те)? разбер[её]мся)"
    r"[!,.:… ]*$",
    re.IGNORECASE,
)


def _dedupe_repeated_lines(lines: list[str]) -> list[str]:
    """Убирает подряд идущие одинаковые строки (частый сбой моделей)."""
    out: list[str] = []
    in_fence = False
    last = ""
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            last = ""
            continue
        if in_fence:
            out.append(line)
            continue
        key = " ".join(line.split())
        if key and key == last:
            continue
        out.append(line)
        last = key
    return out


def _normalize_list_spacing(lines: list[str]) -> list[str]:
    """Ставит пустую строку перед списком после абзаца.

    Без неё многие Markdown-рендереры (в том числе приложение и сайт)
    склеивают список с текстом и показывают его как обычную строку.
    """
    out: list[str] = []
    in_fence = False
    prev_kind = "blank"
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            prev_kind = "fence"
            continue
        if in_fence:
            out.append(line)
            prev_kind = "code"
            continue
        if not stripped:
            out.append("")
            prev_kind = "blank"
            continue
        is_list = bool(_LIST_LINE_RE.match(line))
        if is_list and prev_kind == "text":
            out.append("")
        out.append(line)
        if is_list:
            prev_kind = "list"
        elif _HEADING_RE.match(line):
            prev_kind = "heading"
        elif _QUOTE_RE.match(line):
            prev_kind = "quote"
        else:
            prev_kind = "text"
    return out


# Таблицы модели часто присылают без крайних «|»: тогда сайт не узнаёт
# таблицу и показывает её как обычный текст с палками. Приводим строки к
# виду «| a | b |» и гарантируем строку-разделитель.
_TABLE_SEP_RE = re.compile(
    r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$"
)


def _table_cells(line: str) -> list[str]:
    """Ячейки строки таблицы; экранированный «\\|» разделителем не считается."""
    text = line.strip()
    cells: list[str] = []
    buf: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] == "|":
            buf.append("|")
            index += 2
            continue
        if char == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
        index += 1
    cells.append("".join(buf).strip())
    # Крайние пустые ячейки — это обрамляющие «|», а не данные.
    if cells and cells[0] == "":
        cells.pop(0)
    if cells and cells[-1] == "":
        cells.pop()
    return cells


def _table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _normalize_tables(lines: list[str]) -> list[str]:
    """Приводит Markdown-таблицы к единому виду и отделяет их пустой строкой."""
    out: list[str] = []
    index = 0
    in_fence = False
    while index < len(lines):
        line = lines[index]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            index += 1
            continue
        if in_fence:
            out.append(line)
            index += 1
            continue

        cells = _table_cells(line)
        next_cells = (
            _table_cells(lines[index + 1]) if index + 1 < len(lines) else []
        )
        is_table = (
            "|" in line
            and len(cells) >= 2
            and index + 1 < len(lines)
            and bool(_TABLE_SEP_RE.match(lines[index + 1]))
            and len(next_cells) >= 2
        )
        if not is_table:
            out.append(line)
            index += 1
            continue

        if out and out[-1].strip():
            out.append("")
        out.append(_table_row(cells))
        sep_cells = list(next_cells)
        if len(sep_cells) < len(cells):
            sep_cells += ["---"] * (len(cells) - len(sep_cells))
        out.append(_table_row(sep_cells[: len(cells)]))
        index += 2
        while index < len(lines) and "|" in lines[index]:
            row = _table_cells(lines[index])
            if len(row) < 2:
                break
            if len(row) < len(cells):
                row += [""] * (len(cells) - len(row))
            out.append(_table_row(row[: len(cells)]))
            index += 1
    return out


def _tighten_lists(lines: list[str]) -> list[str]:
    """Убирает пустые строки между пунктами одного списка.

    Модели часто разделяют пункты пустой строкой. Markdown считает такой
    список «рыхлым», а сайт и приложение разрывают его на отдельные списки —
    получаются дыры между пунктами. Склеиваем только пункты одного типа:
    «- » не должен слипнуться с «1. ».
    """
    out: list[str] = []
    in_fence = False
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            index += 1
            continue
        if in_fence:
            out.append(line)
            index += 1
            continue
        if line.strip():
            out.append(line)
            index += 1
            continue

        prev = out[-1] if out else ""
        next_index = index
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        nxt = lines[next_index] if next_index < len(lines) else ""
        if _LIST_LINE_RE.match(prev) and _LIST_LINE_RE.match(nxt):
            prev_ordered = prev.lstrip()[:1].isdigit()
            next_ordered = nxt.lstrip()[:1].isdigit()
            if prev_ordered == next_ordered:
                index = next_index
                continue
        out.append("")
        index = next_index
    return out


def _strip_opener_lines(lines: list[str]) -> list[str]:
    """Срезает первое «Конечно!» / «Отличный вопрос!», если оно отдельной строкой."""
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index < len(lines) and _OPENER_RE.match(lines[index].strip()):
        index += 1
        while index < len(lines) and not lines[index].strip():
            index += 1
        return lines[index:]
    return lines


def _unindent_blocks(lines: list[str]) -> list[str]:
    """Превращает блоки строк с отступом в 4+ пробела в список «- ».

    Так модели иногда оформляют перечисления без маркеров: Markdown считает
    такой блок кодом и показывает моноширинным. Не трогаем код: блоки с
    признаками кода и всё внутри ```...``` остаются как есть.
    """
    out: list[str] = []
    index = 0
    in_fence = False
    while index < len(lines):
        line = lines[index]
        if line.strip().startswith("```"):
            in_fence = not in_fence
            out.append(line)
            index += 1
            continue
        if in_fence:
            out.append(line)
            index += 1
            continue
        if _INDENTED_LINE_RE.match(line):
            end = index
            block: list[str] = []
            while end < len(lines):
                if _INDENTED_LINE_RE.match(lines[end]):
                    block.append(lines[end].strip())
                    end += 1
                    continue
                if not lines[end].strip():
                    # Пустая строка внутри блока — если дальше снова отступ.
                    look = end
                    while look < len(lines) and not lines[look].strip():
                        look += 1
                    if look < len(lines) and _INDENTED_LINE_RE.match(lines[look]):
                        end = look
                        continue
                break
            previous = out[-1].strip() if out else ""
            looks_like_code = any(_CODEISH_RE.search(item) for item in block)
            single_long = len(block) == 1 and len(block[0]) >= 40
            if (
                (len(block) >= 2 or single_long)
                and not looks_like_code
                and (not previous or previous.endswith(":"))
            ):
                out.extend("- " + item for item in block)
                index = end
                continue
        out.append(line)
        index += 1
    return out


def clean_answer_format(
    text: str,
    *,
    strip_openers: bool = False,
    dedupe: bool = True,
) -> str:
    """Приводит ответ к нормальному Markdown.

    Убирает невидимые символы (частый побочный эффект поиска), заменяет
    отступные списки на «- » и нумерованные на «1. », не трогая код в
    блоках ```...```, схлопывает лишние пустые строки и повторяющиеся
    строки. ``strip_openers`` дополнительно срезает вступление «Конечно!» —
    его включают для фактических задач, но не для творческих текстов.
    ``dedupe`` отключают для творческих текстов, где повторы бывают частью
    замысла.
    """
    if not text:
        return ""
    out = str(text).replace("\r\n", "\n").replace("\r", "\n")
    out = _ZERO_WIDTH_RE.sub("", out)
    out = (
        out.replace("\u00a0", " ")
        .replace("\u202f", " ")
        .replace("\u2009", " ")
    )
    result: list[str] = []
    in_fence = False
    for line in out.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            result.append(line.rstrip())
            continue
        if in_fence:
            # Внутри кода отступы значимы — не переформатируем.
            result.append(line.rstrip())
            continue
        match = _INDENTED_BULLET_RE.match(line)
        if match:
            result.append("- " + line[match.end():].rstrip())
            continue
        match = _INDENTED_NUM_RE.match(line)
        if match:
            result.append(f"{match.group(1)}. " + line[match.end():].rstrip())
            continue
        match = _LEADING_BULLET_RE.match(line)
        if match:
            result.append("- " + line[match.end():].rstrip())
            continue
        match = _HEADING_LINE_RE.match(line)
        if match:
            level = min(len(match.group(1)), 4)
            result.append("#" * level + " " + match.group(2).rstrip())
            continue
        result.append(line.rstrip())
    result = _unindent_blocks(result)
    if dedupe:
        result = _dedupe_repeated_lines(result)
    result = _tighten_lists(result)
    result = _normalize_tables(result)
    result = _normalize_list_spacing(result)
    if strip_openers:
        result = _strip_opener_lines(result)
    out = "\n".join(result)
    out = _MULTI_BLANK_RE.sub("\n\n", out)
    return out.strip()


# Для этих задач вступление «Конечно!» — только шум. В творческом тексте
# оно может быть частью замысла, поэтому там не трогаем.
_OPENER_SAFE_TASKS = {
    "code",
    "math",
    "translate",
    "summary",
    "compare",
    "howto",
    "factual",
}


def clean_task_answer(text: str, task: str = "") -> str:
    """Очистка ответа с учётом типа задачи."""
    return clean_answer_format(
        text,
        strip_openers=task in _OPENER_SAFE_TASKS,
        dedupe=task != "creative",
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Поиск в интернете. Используй для свежих данных: новости, погода, курсы, "
                "цены, версии, события, актуальные факты. Не используй для общих знаний."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Поисковый запрос"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_widget",
            "description": (
                "Показать интерактивную карточку-виджет в личном чате. Используй, когда "
                "просят график, диаграмму, сравнительную таблицу, тест/квиз или трекер "
                "прогресса. Не используй для обычного текста и простых ответов."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["chart", "table", "quiz", "progress"],
                        "description": "Тип виджета",
                    },
                    "title": {"type": "string", "description": "Заголовок карточки"},
                    "spec": {
                        "type": "object",
                        "description": (
                            "chart: {labels:[...], series:[{name, values:[...]}], "
                            "chart_type:'line'|'bar', unit}. "
                            "table: {columns:[...], rows:[[...]]}. "
                            "quiz: {question, options:[...], correct: индекс с нуля, "
                            "explanation}. progress: {items:[{label, value, max}]}"
                        ),
                    },
                },
                "required": ["kind", "spec"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "make_checklist",
            "description": (
                "Отправить настоящий чек-лист Telegram с галочками. Используй для планов, "
                "списков покупок, подготовки к экзамену, чек-листа деплоя и любых задач "
                "из 3+ пунктов, которые пользователь будет отмечать."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Название чек-листа"},
                    "tasks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Пункты чек-листа, максимум 30",
                    },
                },
                "required": ["title", "tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_file",
            "description": (
                "Отправить текстовый файл пользователю в личный чат (до 1 МБ). "
                "Используй, когда просят сохранить текст, код, список или результат в файл."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Имя файла с расширением, например notes.md",
                    },
                    "content": {
                        "type": "string",
                        "description": "Содержимое файла",
                    },
                },
                "required": ["filename", "content"],
            },
        },
    },
]

SEARCH_TOOLS = [TOOLS[0]]


# ============================================================
# GROQ
# ============================================================

# Groq по умолчанию отдаёт рассуждения прямо в content (reasoning_format=raw).
# parsed отделяет их в reasoning_content, чтобы не показывать в ответе.
_GROQ_REASONING_RE = re.compile(r"(qwen3|qwq|gpt-oss|deepseek|reason|think|(?:^|[/_-])r1(?:$|[/_-]))", re.I)


def _groq_reasoning_extra(model_id: str) -> dict:
    return (
        {"reasoning_format": "parsed"}
        if _GROQ_REASONING_RE.search(model_id or "")
        else {}
    )


async def groq_chat(
    messages,
    tools=None,
    tool_choice="auto",
    max_tokens: int | None = None,
    model: str | None = None,
    temperature: float = 0.7,
):
    async def _do():
        kwargs = {
            "model": model or CHAT_MODEL,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens or CHAT_MAX_TOKENS),
        }
        extra = _groq_reasoning_extra(kwargs["model"])
        if extra:
            kwargs["extra_body"] = extra
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        return await asyncio.wait_for(
            ai_client.chat.completions.create(**kwargs),
            timeout=AI_TIMEOUT,
        )

    return await with_retry(_do, retries=3)


def openai_to_chat_result(response, provider: str, model: str) -> ChatResult:
    message = response.choices[0].message
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    reasoning_tokens = 0
    cached_tokens = 0
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    if details is not None:
        reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
    prompt_details = getattr(usage, "prompt_tokens_details", None) if usage else None
    if prompt_details is not None:
        cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)

    calls = []
    for tc in (getattr(message, "tool_calls", None) or []):
        calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
        )

    return ChatResult(
        content=(message.content or "").strip(),
        reasoning_content=(getattr(message, "reasoning_content", "") or "").strip(),
        tool_calls=calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_tokens=cached_tokens,
        total_tokens=total_tokens or prompt_tokens + completion_tokens,
        model=model,
        finish_reason=response.choices[0].finish_reason or "",
    )


async def groq_stream(
    messages,
    tools=None,
    tool_choice="auto",
    max_tokens: int | None = None,
    on_delta=None,
    model: str | None = None,
    temperature: float = 0.7,
) -> ChatResult:
    """Стриминг Groq с накоплением текста, мыслей и tool-call'ов."""
    base = {
        "model": model or CHAT_MODEL,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens or CHAT_MAX_TOKENS),
        "stream": True,
    }
    extra = _groq_reasoning_extra(base["model"])
    if extra:
        base["extra_body"] = extra
    if tools:
        base["tools"] = tools
        base["tool_choice"] = tool_choice or "auto"

    async def _open(with_usage: bool):
        kwargs = dict(base)
        if with_usage:
            kwargs["stream_options"] = {"include_usage": True}
        return await asyncio.wait_for(
            ai_client.chat.completions.create(**kwargs), timeout=AI_TIMEOUT
        )

    try:
        stream = await _open(True)
    except Exception:
        stream = await _open(False)

    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    finish = ""
    usage = None

    async def emit(kind: str, piece: str) -> None:
        if not piece or on_delta is None:
            return
        try:
            result = on_delta(kind, piece)
            if inspect.isawaitable(result):
                await result
        except Exception as e:
            logging.warning(f"Groq on_delta failed: {e}")

    async for chunk in stream:
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            usage = chunk_usage
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        choice = choices[0]
        if getattr(choice, "finish_reason", None):
            finish = choice.finish_reason
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue
        piece = getattr(delta, "content", None)
        if piece:
            content.append(piece)
            await emit("content", piece)
        rpiece = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
        if rpiece:
            reasoning.append(rpiece)
            await emit("reasoning", rpiece)
        for tc in (getattr(delta, "tool_calls", None) or []):
            idx = getattr(tc, "index", 0) or 0
            slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if getattr(tc, "id", None):
                slot["id"] = tc.id
            function = getattr(tc, "function", None)
            if function is not None:
                if getattr(function, "name", None):
                    slot["name"] = function.name
                if getattr(function, "arguments", None):
                    slot["arguments"] += function.arguments

    tool_calls = [
        {
            "id": slot["id"] or f"call_{idx}",
            "type": "function",
            "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"},
        }
        for idx, slot in sorted(calls.items())
        if slot["name"]
    ]

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    reasoning_tokens = 0
    cached_tokens = 0
    if usage is not None:
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
        prompt_details = getattr(usage, "prompt_tokens_details", None)
        if prompt_details is not None:
            cached_tokens = int(getattr(prompt_details, "cached_tokens", 0) or 0)

    return ChatResult(
        content="".join(content).strip(),
        reasoning_content="".join(reasoning).strip(),
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_tokens=cached_tokens,
        total_tokens=total_tokens or prompt_tokens + completion_tokens,
        model=model or CHAT_MODEL,
        finish_reason=finish or "",
    )


def _log_tag(track: Track | None) -> str:
    if track is None:
        return "chat=- req=-"
    return f"chat={track.chat_id} req={track.request_id}"


def reasoning_token_budget(
    spec: dict | None, effort: str, max_tokens: int | None
) -> int:
    """Бюджет max_tokens с запасом под мысли reasoning-модели.

    У таких моделей reasoning_content и content делят один лимит. Если
    лимит маленький, модель тратит его на мысли и отдаёт пустой content
    с finish_reason="length". Держим пол: 6000 для medium и 8000 для
    high, но не выше max_output модели.
    """
    budget = int(max_tokens or 0)
    if spec and spec.get("reasoning"):
        floor = REASONING_HIGH_MIN_TOKENS if effort == "high" else REASONING_MIN_TOKENS
        budget = max(budget, floor)
    try:
        max_output = int((spec or {}).get("max_output") or 0)
    except (TypeError, ValueError):
        max_output = 0
    if max_output > 0:
        budget = min(budget, max_output)
    return budget


async def _noop_delta(kind: str, piece: str) -> None:
    """Пустой обработчик дельт: нужен сам стриминг, а не показ текста."""


async def call_model(
    provider: str,
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = "auto",
    track: Track | None = None,
    effort: str = "low",
    max_tokens: int | None = None,
    model: str | None = None,
    model_key: str | None = None,
    on_delta=None,
    reset_cb=None,
    temperature: float | None = None,
) -> ChatResult:
    started = time.perf_counter()
    # Температура — личная настройка пользователя. Если её не передали
    # явно, берём из профиля по track.user_id.
    if temperature is None:
        temperature = (
            user_temperature(track.user_id) if track is not None else 0.7
        )
    status = "ok"
    error_text = ""
    result: ChatResult | None = None
    spec = MODEL_REGISTRY.get(model_key) if model_key else None
    if spec is None and model:
        for candidate in MODEL_REGISTRY.values():
            if candidate.get("model") == model and candidate.get("provider") == provider:
                spec = candidate
                break
    # Честный уровень размышлений: не-reasoning модель не получает
    # reasoning_effort, а модель без поддержки "none" — минимум (medium).
    effective_effort = effort
    if spec is not None:
        if not spec.get("reasoning"):
            effective_effort = "off"
        elif spec.get("reasoning_locked"):
            # Провайдер думает сам: глубину не меняем, параметры не шлём.
            # Именно «не шлём»: GLM 5.3 на reasoning_effort="none" отвечает
            # ошибкой вместо ответа. "auto" в _payload означает молчание.
            effective_effort = "auto"
        elif not spec.get("can_disable_reasoning") and effective_effort == "off":
            effective_effort = "medium"
    client = PROVIDER_CLIENTS.get(provider)
    model_name = model or (spec.get("model") if spec else None) or (
        CHAT_MODEL if provider == "groq" else (client.model if client else provider)
    )
    default_max = CHAT_MAX_TOKENS if provider == "groq" else PREMIUM_MAX_TOKENS
    # Reasoning-моделям нужен запас: мысли и ответ делят один max_tokens.
    max_tokens = reasoning_token_budget(
        spec, effective_effort, max_tokens or default_max
    )
    if provider == "apilsin" and model_name == "openrouter:free":
        max_tokens = max(int(max_tokens or 0), APILSIN_FREE_MIN_TOKENS)
    try:
        if provider == "groq":
            if on_delta is not None:
                result = await groq_stream(
                    messages,
                    tools,
                    tool_choice or "auto",
                    max_tokens or default_max,
                    on_delta,
                    model=model_name,
                    temperature=temperature,
                )
            else:
                response = await groq_chat(
                    messages,
                    tools,
                    tool_choice or "auto",
                    max_tokens or default_max,
                    model=model_name,
                    temperature=temperature,
                )
                result = openai_to_chat_result(response, provider, model_name)
        elif provider == "pollinations_free":
            if spec is None:
                raise RuntimeError("Модель не найдена в каталоге студии.")
            result = await studio.pollinations_chat(
                spec,
                messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens or default_max,
                effort=effective_effort,
                on_delta=on_delta,
                temperature=temperature,
            )
        elif provider == "gemini":
            if spec is None:
                raise RuntimeError("Модель не найдена в каталоге студии.")
            result = await studio.gemini_chat(
                spec,
                messages,
                max_tokens=max_tokens or default_max,
                effort=effective_effort,
                temperature=temperature,
            )
        else:
            if client is None or not client.configured:
                raise RuntimeError(f"{PROVIDER_NAMES.get(provider, provider)} не настроен")

            # Zexkora обрывает небуферизованные ответы, которые пишутся
            # дольше пары минут («Server disconnected»), а в стриме держит
            # соединение живым и отдаёт тот же текст. Поэтому гоним её
            # потоком даже без Rich-режима — показывать дельты некому.
            stream_delta = on_delta
            if stream_delta is None and provider == "zexkora":
                stream_delta = _noop_delta

            def ask(stream: bool):
                return client.chat(
                    messages,
                    model=model_name,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=max_tokens or default_max,
                    effort=effective_effort,
                    on_delta=stream_delta if stream else None,
                    temperature=temperature,
                )

            fell_back = False
            try:
                result = await with_retry(
                    lambda: ask(True),
                    retries=1 if on_delta is not None else 2,
                )
            except Exception as e:
                # Стрим мог оборваться на полуслове. Повторяем без стрима,
                # предварительно очистив недописанный черновик.
                if on_delta is None and provider != "zexkora":
                    raise
                logging.warning(
                    f"{PROVIDER_NAMES.get(provider, provider)}: стрим упал ({e}), "
                    "повторяю без стриминга"
                )
                if reset_cb is not None:
                    reset_cb()
                result = await with_retry(lambda: ask(False), retries=1)
                fell_back = True
            if (
                not fell_back
                and provider == "zexkora"
                and not (result.content or "").strip()
                and not result.tool_calls
            ):
                # Некоторые модели (glm-5.3) в стриме отдают пустой content:
                # шлюз теряет финальный кусок. Один обычный запрос спасает.
                logging.warning(
                    f"{PROVIDER_NAMES.get(provider, provider)}: пустой стрим, "
                    "повторяю без стриминга"
                )
                if reset_cb is not None:
                    reset_cb()
                result = await with_retry(lambda: ask(False), retries=1)
        return result
    except Exception as e:
        status = "error"
        error_text = str(e)
        raise
    finally:
        latency = int((time.perf_counter() - started) * 1000)
        # Подробный лог каждого вызова: без него «модель подумала и
        # промолчала» невозможно отличить от обрыва и пустого content.
        if result is not None:
            logging.info(
                f"{_log_tag(track)} | AI call | provider={provider} | model={model_name} | "
                f"effort={effective_effort} | max_tokens={max_tokens} | "
                f"finish={result.finish_reason or '?'} | "
                f"prompt={result.prompt_tokens} | "
                f"completion={result.completion_tokens} | "
                f"reasoning={result.reasoning_tokens} | "
                f"total={result.total_tokens} | "
                f"tool_calls={len(result.tool_calls)} | "
                f"content_len={len(result.content or '')} | "
                f"reason_len={len(result.reasoning_content or '')} | "
                f"latency={latency}ms"
            )
            if not (result.content or "").strip():
                logging.warning(
                    f"{_log_tag(track)} | AI empty content | provider={provider} | "
                    f"model={model_name} | finish={result.finish_reason or '?'} | "
                    f"completion={result.completion_tokens} | "
                    f"reasoning_tokens={result.reasoning_tokens} | "
                    f"reason_chars={len(result.reasoning_content or '')} | "
                    f"tool_calls={len(result.tool_calls)} | "
                    f"effort={effective_effort} | max_tokens={max_tokens} | "
                    f"latency={latency}ms"
                )
        else:
            logging.warning(
                f"{_log_tag(track)} | AI call failed | provider={provider} | model={model_name} | "
                f"effort={effective_effort} | max_tokens={max_tokens} | "
                f"error={error_text} | latency={latency}ms"
            )
        if track is not None and result is not None:
            track.prompt_tokens += int(result.prompt_tokens or 0)
            track.completion_tokens += int(result.completion_tokens or 0)
            track.reasoning_tokens += int(result.reasoning_tokens or 0)
            track.total_tokens += int(
                result.total_tokens
                or (result.prompt_tokens + result.completion_tokens + result.reasoning_tokens)
            )
            track.cost_usd += float(result.cost or 0)
        if track is not None:
            await storage.add_call(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                provider=provider,
                model=(result.model if result else model_name),
                prompt_tokens=result.prompt_tokens if result else 0,
                completion_tokens=result.completion_tokens if result else 0,
                reasoning_tokens=result.reasoning_tokens if result else 0,
                cached_tokens=result.cached_tokens if result else 0,
                total_tokens=result.total_tokens if result else 0,
                credit=result.credit if result else 0,
                latency_ms=latency,
                status=status,
                error=error_text,
            )


# ============================================================
# РАСПОЗНАВАНИЕ ФОТО — Groq
# ============================================================


def image_mime(image_bytes: bytes, fallback: str | None = None) -> str:
    if fallback:
        return fallback
    if image_bytes.startswith(b"\x89PNG"):
        return "image/png"
    if image_bytes.startswith(b"GIF8"):
        return "image/gif"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


async def describe_image(
    image_bytes: bytes,
    mime: str | None = None,
    *,
    track: Track | None = None,
    section: str = studio.FREE,
    prompt: str | None = None,
    max_tokens: int = 800,
) -> str:
    """Распознавание фото только через Groq (бесплатный ключ)."""
    mime = image_mime(image_bytes, mime)
    started = time.perf_counter()
    try:
        text, response = await studio.describe_image(
            image_bytes,
            mime,
            section=section,
            prompt=prompt,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if track is not None:
            await storage.add_call(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                provider="groq",
                model=studio.GROQ_VISION_MODEL,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="error",
                error=str(e),
            )
            await storage.add_tool(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                tool="vision",
                provider="groq",
                model=studio.GROQ_VISION_MODEL,
                args_preview=(prompt or "распознавание фото"),
                status="error",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=str(e),
            )
        raise
    if track is not None:
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total = prompt_tokens + completion_tokens
        track.total_tokens += total
        track.add_external("фото", total)
        latency = int((time.perf_counter() - started) * 1000)
        await storage.add_call(
            request_id=track.request_id,
            user_id=track.user_id,
            chat_id=track.chat_id,
            provider="groq",
            model=studio.GROQ_VISION_MODEL,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            latency_ms=latency,
        )
        await storage.add_tool(
            request_id=track.request_id,
            user_id=track.user_id,
            chat_id=track.chat_id,
            tool="vision",
            provider="groq",
            model=studio.GROQ_VISION_MODEL,
            args_preview=(prompt or "распознавание фото"),
            status="ok",
            latency_ms=latency,
        )
    return text


async def describe_image_with(
    image_bytes: bytes,
    mime: str | None = None,
    *,
    model_key: str = "groq_qwen38",
    track: Track | None = None,
    section: str = studio.FREE,
    prompt: str | None = None,
    max_tokens: int = 1200,
) -> str:
    """Распознавание фото выбранной моделью: Groq или Gemini.

    Возвращает структурированную карточку (текст, UI, цвета, расположение).
    Ошибки логируются в статистику так же, как обычные вызовы моделей.
    """
    mime = image_mime(image_bytes, mime)
    if model_key in VISION_TOKENWAVE_MODELS:
        provider = "tokenwave"
    elif model_key.startswith("gemini"):
        provider = "gemini"
    else:
        provider = "groq"
    if provider == "tokenwave":
        model_name = VISION_TOKENWAVE_MODELS[model_key]
    elif provider == "gemini":
        model_name = VISION_GEMINI_MODELS.get(model_key, "gemini-3.5-flash")
    else:
        model_name = studio.GROQ_VISION_MODEL
    started = time.perf_counter()
    try:
        if provider in ("gemini", "tokenwave"):
            b64 = base64.b64encode(image_bytes).decode()
            card_messages = [
                {"role": "system", "content": VISION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (prompt or "Разбери изображение по инструкции."),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        },
                    ],
                },
            ]
            if provider == "tokenwave":
                client = studio.tokenwave_client
                if client is None or not client.configured:
                    raise RuntimeError("TokenWave не настроен")
                result = await client.chat(
                    card_messages,
                    max_tokens=max_tokens,
                    effort="off",
                    model=model_name,
                    temperature=0.2,
                )
            else:
                result = await studio.gemini_chat(
                    {"model": model_name, "provider": "gemini"},
                    card_messages,
                    max_tokens=max_tokens,
                    effort="off",
                    temperature=0.2,
                )
            text = (result.content or "").strip()
            prompt_tokens = int(result.prompt_tokens or 0)
            completion_tokens = int(result.completion_tokens or 0)
        else:
            text, response = await studio.describe_image(
                image_bytes,
                mime,
                section=section,
                prompt=prompt or VISION_PROMPT,
                max_tokens=max_tokens,
            )
            usage = getattr(response, "usage", None)
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    except Exception as e:
        if track is not None:
            latency = int((time.perf_counter() - started) * 1000)
            await storage.add_call(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                provider=provider,
                model=model_name,
                latency_ms=latency,
                status="error",
                error=str(e),
            )
            await storage.add_tool(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                tool="vision",
                provider=provider,
                model=model_name,
                args_preview=(prompt or "распознавание фото"),
                status="error",
                latency_ms=latency,
                error=str(e),
            )
        raise

    if track is not None:
        total = prompt_tokens + completion_tokens
        track.total_tokens += total
        track.add_external("фото", total)
        latency = int((time.perf_counter() - started) * 1000)
        await storage.add_call(
            request_id=track.request_id,
            user_id=track.user_id,
            chat_id=track.chat_id,
            provider=provider,
            model=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total,
            latency_ms=latency,
        )
        await storage.add_tool(
            request_id=track.request_id,
            user_id=track.user_id,
            chat_id=track.chat_id,
            tool="vision",
            provider=provider,
            model=model_name,
            args_preview=(prompt or "распознавание фото"),
            status="ok",
            latency_ms=latency,
        )
    return text

# Groq принимает только эти расширения. Важно: .oga (как у голосовых
# Telegram) в списке нет — его нужно отправлять как .ogg.
GROQ_AUDIO_EXTENSIONS = {
    ".flac", ".mp3", ".mp4", ".mpeg", ".m4a",
    ".ogg", ".opus", ".wav", ".webm",
}
AUDIO_MIME_BY_EXT = {
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".mp4": "audio/mp4",
    ".mpeg": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".wav": "audio/wav",
    ".webm": "audio/webm",
}
AUDIO_EXT_BY_MIME = {
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/ogg": ".ogg",
    "audio/opus": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
}


def audio_extension(media, file_path: str | None) -> str:
    """Подбирает расширение, которое примет Groq."""
    suffix = os.path.splitext(file_path or "")[1].lower()
    if suffix == ".oga":  # Telegram voice
        suffix = ".ogg"
    if suffix in GROQ_AUDIO_EXTENSIONS:
        return suffix
    mime = (getattr(media, "mime_type", "") or "").lower()
    return AUDIO_EXT_BY_MIME.get(mime, ".ogg")


async def transcribe_voice(
    file_path: str,
    *,
    track: Track | None = None,
    section: str = studio.FREE,
    user_id: int | None = None,
) -> str:
    started = time.perf_counter()
    try:
        text, estimate = await studio.transcribe_voice(file_path, section=section)
    except Exception as e:
        if track is not None:
            await storage.add_call(
                request_id=track.request_id,
                user_id=track.user_id,
                chat_id=track.chat_id,
                provider="groq",
                model=studio.GROQ_FALLBACK_VOICE_MODEL,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="error",
                error=str(e),
            )
        raise
    estimate = int(estimate or 0)
    if track is not None:
        track.total_tokens += estimate
        track.add_external("голос", estimate)
        await storage.add_call(
            request_id=track.request_id,
            user_id=track.user_id,
            chat_id=track.chat_id,
            provider="groq",
            model=studio.GROQ_FALLBACK_VOICE_MODEL,
            total_tokens=estimate,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
    elif user_id is not None:
        await pool_charge(user_id, section, "", estimate)
    return text


# ============================================================
# ПОИСК — TAVILY + запасной DuckDuckGo
# ============================================================


async def tavily_search(
    query: str, max_results: int = 5, *, section: str = studio.FREE
) -> list[dict]:
    api_key = studio.tavily_key(section)
    if not api_key:
        raise RuntimeError("Tavily: ключ не задан")

    async def _do():
        response = await http_client.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "api_key": api_key,
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
            },
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json().get("results", []) or []

    return await with_retry(_do, retries=2)


async def ddg_search(query: str, max_results: int = 5) -> list[dict]:
    def _sync():
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))

    try:
        return await asyncio.wait_for(asyncio.to_thread(_sync), timeout=25.0)
    except Exception as e:
        logging.warning(f"DDG fallback failed: {e}")
        return []


def normalize_results(results: list[dict]) -> list[dict]:
    normalized = []
    for item in results:
        title = (item.get("title") or "").strip()
        url = (item.get("url") or item.get("href") or "").strip()
        snippet = (item.get("content") or item.get("body") or "").strip()
        if not (title or snippet):
            continue
        normalized.append({"title": title, "url": url, "snippet": snippet})
    return normalized


async def search_web(
    query: str, max_results: int = 5, *, section: str = studio.FREE
) -> list[dict]:
    query = (query or "").strip()
    if not query:
        return []

    key = f"{section}:{query.lower()}"
    now = time.time()
    cached = _search_cache.get(key)
    if cached and now - cached[0] < 600:
        return cached[1]

    results: list[dict] = []
    try:
        results = normalize_results(
            await tavily_search(query, max_results, section=section)
        )
        logging.info(f"TAVILY '{query}' -> {len(results)} результатов")
    except Exception as e:
        logging.warning(f"Tavily failed: {e}")

    if not results:
        results = normalize_results(await ddg_search(query, max_results))
        logging.info(f"DDG '{query}' -> {len(results)} результатов")

    _search_cache[key] = (now, results)
    if len(_search_cache) > 300:
        for old_key in list(_search_cache.keys())[:100]:
            _search_cache.pop(old_key, None)
    return results


def render_results(results: list[dict]) -> str:
    if not results:
        return "Поиск не дал результатов."
    lines = []
    for i, r in enumerate(results[:4], 1):
        lines.append(
            f"{i}. {r['title']}\n{r['url']}\n{r['snippet'][:250]}"
        )
    return "\n\n".join(lines)


# ============================================================
# ОТПРАВКА И СТАТУСЫ
# ============================================================


@dataclass
class Status:
    message: Message
    msg: Message | None = None
    enabled: bool = True
    min_interval: float = STATUS_MIN_INTERVAL
    _last_at: float = field(default=0.0, init=False)

    async def show(self, text: str, *, force: bool = False) -> None:
        """Показывает/обновляет живой статус. В группах обычно выключен."""
        if not self.enabled:
            return
        if self.msg is not None and self.msg.text == text:
            return
        now = time.monotonic()
        if self.msg is not None and not force and now - self._last_at < self.min_interval:
            return
        if self.msg is None:
            try:
                self.msg = await self.message.answer(
                    text, disable_notification=True
                )
                self._last_at = now
            except Exception as e:
                logging.warning(f"Status send failed: {e}")
            return
        try:
            await self.msg.edit_text(text)
            self._last_at = now
        except Exception:
            pass

    async def clear(self) -> None:
        if self.msg is None:
            return
        try:
            await self.msg.delete()
        except Exception:
            pass
        self.msg = None


@dataclass
class Turn:
    message: Message
    chat_id: int
    is_private: bool
    user_text: str = ""
    # Текст текущего запроса в том виде, в каком он пишется в историю.
    # Нужен, чтобы даже при выключенном контексте модель видела сам вопрос.
    history_entry: str = ""
    # Прочитанные документы/ссылки, которые не попали в историю.
    extra_entries: list[str] = field(default_factory=list)
    model: str = "groq"
    section: str = studio.FREE
    track: Track | None = None
    tools_used: list[str] = field(default_factory=list)
    rich_allowed: bool = True
    search_allowed: bool = True
    status: Status = field(init=False)

    def __post_init__(self):
        # В личке статус показываем всегда, в группах — только для файлов
        # и ссылок: обработчики включают его вручную.
        self.status = Status(self.message, enabled=self.is_private)


def utf16_units(text: str) -> int:
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in text)


def truncate_utf16(text: str, limit: int) -> str:
    units = 0
    out = []
    for ch in text:
        u = 2 if ord(ch) > 0xFFFF else 1
        if units + u > limit:
            break
        out.append(ch)
        units += u
    return "".join(out)


def split_text(text: str) -> list[str]:
    if utf16_units(text) <= MAX_REPLY_LENGTH:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    units = 0
    for ch in text:
        u = 2 if ord(ch) > 0xFFFF else 1
        if units + u > MAX_REPLY_LENGTH and current:
            chunks.append("".join(current))
            current = []
            units = 0
        current.append(ch)
        units += u
    if current:
        chunks.append("".join(current))
    return chunks


async def send_text(turn: Turn, text: str) -> None:
    text = sanitize_html(text)
    if not text:
        return
    for chunk in split_text(text):
        try:
            if turn.is_private:
                await turn.message.answer(chunk)
            else:
                await turn.message.reply(chunk)
            continue
        except Exception as e:
            logging.error(f"send_text error: {e}")

        # Если Telegram не принял HTML (битый тег и т.п.) — отправляем как обычный текст.
        plain = html.unescape(re.sub(r"<[^>]+>", "", chunk)).strip()
        if not plain:
            continue
        try:
            if turn.is_private:
                await turn.message.answer(plain, parse_mode=None)
            else:
                await turn.message.reply(plain, parse_mode=None)
        except Exception as e2:
            logging.error(f"send_text plain fallback error: {e2}")


async def send_photo_result(
    turn: Turn, data: bytes, mime: str, caption: str
) -> bool:
    """Отправляет готовое изображение с подписью. Без смайлов и HTML."""
    filename = f"mokh-{int(time.time())}.{studio._image_ext(mime)}"
    file = BufferedInputFile(data, filename=filename)
    try:
        if turn.is_private:
            await turn.message.answer_photo(file, caption=caption)
        else:
            await turn.message.reply_photo(file, caption=caption)
        return True
    except Exception as e:
        logging.warning(f"send_photo failed: {e}; пробую документом")
    try:
        file = BufferedInputFile(data, filename=filename)
        if turn.is_private:
            await turn.message.answer_document(file, caption=caption)
        else:
            await turn.message.reply_document(file, caption=caption)
        return True
    except Exception as e:
        logging.error(f"send_document failed: {e}")
        return False


async def run_image_generation(
    turn: Turn,
    info: dict,
    *,
    edit_source: tuple[str, bytes] | None = None,
) -> None:
    """Генерация или редактирование изображения выбранной моделью.

    Модель не подменяется: если она не умеет редактировать, показываем
    ошибку. 2 500 токенов списываются только за успешный результат.
    """
    started = time.perf_counter()
    track = turn.track
    is_edit = edit_source is not None
    if track is not None:
        track.kind = "image_edit" if is_edit else "image"
        track.model_key = turn.model
        track.prompt = turn.user_text or ""
    status = "ok"
    error_text = ""
    charged = False
    image_tokens = studio.IMAGE_CHARGE
    try:
        await turn.status.show("🖌 Рисую…" if not is_edit else "🖌 Редактирую фото…")
        prompt = (turn.user_text or "").strip()
        if not prompt:
            prompt = (
                "Улучши это фото, сохрани содержание и композицию."
                if is_edit
                else "Красивая иллюстрация по мотивам запроса."
            )
        if is_edit:
            image_bytes, mime = await studio.edit_image(
                info, edit_source[1], edit_source[0], prompt
            )
        else:
            image_bytes, mime = await studio.generate_image(info, prompt)

        elapsed = time.perf_counter() - started
        label = info.get("label") or info.get("model") or turn.model
        caption = ""
        owner_id = turn.message.from_user.id if turn.message.from_user else None
        if user_footer(owner_id):
            parts_on = footer_parts(owner_id)
            caption_parts: list[str] = []
            if parts_on.get("model"):
                caption_parts.append(label)
            if parts_on.get("tokens"):
                caption_parts.append(f"{fmt_int(image_tokens)} tok.")
            if parts_on.get("time"):
                caption_parts.append(fmt_sec_en(elapsed))
            if parts_on.get("action"):
                caption_parts.append("photo edit" if is_edit else "generation")
            caption = " · ".join(caption_parts)
        if not await send_photo_result(turn, image_bytes, mime, caption):
            raise RuntimeError("Telegram не принял готовое изображение")
        charged = True
        if track is not None:
            track.elapsed = elapsed
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as e:
        status = "error"
        error_text = str(e)
        logging.exception("Image handling error")
        await send_text(turn, "⚠️ Ошибка: <code>" + esc(friendly_ai_error(e)) + "</code>")
    finally:
        elapsed = time.perf_counter() - started
        if track is not None:
            track.elapsed = elapsed
            track.total_tokens = image_tokens if charged else 0
            await finish_track(
                track,
                status=status,
                error=error_text,
                latency_ms=int(elapsed * 1000),
                model=turn.model,
            )
            if charged:
                await pool_charge(
                    track.user_id, turn.section, turn.model, image_tokens
                )
        owner_id = turn.message.from_user.id if turn.message.from_user else None
        await storage.add_tool(
            request_id=track.request_id if track is not None else None,
            user_id=track.user_id if track is not None else owner_id,
            chat_id=turn.chat_id,
            tool="image_edit" if is_edit else "image",
            provider=(info.get("provider") or info.get("family") or ""),
            model=(info.get("model") or turn.model),
            args_preview=(turn.user_text or "")[:300],
            status=status,
            latency_ms=int(elapsed * 1000),
            error=error_text,
        )
        await turn.status.clear()


RICH_ALLOWED_TAGS = (
    "h1|h2|h3|h4|h5|h6|p|ul|ol|li|blockquote|pre|code|b|i|u|s|a|mark|"
    "details|summary|table|thead|tbody|tr|td|th|tg-spoiler|footer|"
    "tg-math-block|tg-math"
)
RICH_DROP_TAGS = ("script", "style", "iframe", "svg", "object", "embed", "form", "video", "audio")

# Участки, внутри которых нельзя трогать LaTeX.
_MATH_PROTECTED_RE = re.compile(
    r"<tg-math-block\b[^>]*>.*?</tg-math-block>"
    r"|<tg-math\b[^>]*>.*?</tg-math>"
    r"|<pre\b[^>]*>.*?</pre>"
    r"|<code\b[^>]*>.*?</code>"
    r"|\$\$.*?\$\$"
    r"|\$[^$\n]{1,200}\$"
    r"|\\\(.*?\\\)"
    r"|\\\[.*?\\\]",
    re.IGNORECASE | re.DOTALL,
)
_FRAC_RE = re.compile(r"\\(?:d)?frac\s*")


def _balanced_group(text: str, start: int) -> int:
    """Возвращает индекс сразу после парной закрывающей скобки или -1."""
    if start >= len(text) or text[start] != "{":
        return -1
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def _wrap_fracs(segment: str) -> str:
    if "frac" not in segment:
        return segment
    out: list[str] = []
    i = 0
    while True:
        match = _FRAC_RE.search(segment, i)
        if not match:
            out.append(segment[i:])
            break
        out.append(segment[i : match.start()])
        pos = match.end()
        while pos < len(segment) and segment[pos].isspace():
            pos += 1
        first_end = _balanced_group(segment, pos)
        if first_end == -1:
            out.append(segment[match.start(): match.end()])
            i = match.end()
            continue
        pos = first_end
        while pos < len(segment) and segment[pos].isspace():
            pos += 1
        second_end = _balanced_group(segment, pos)
        if second_end == -1:
            out.append(segment[match.start(): first_end])
            i = first_end
            continue
        out.append(f"<tg-math>{segment[match.start():second_end]}</tg-math>")
        i = second_end
    return "".join(out)


def autowrap_frac(text: str) -> str:
    """Оборачивает голый \\frac{}{} в <tg-math>, чтобы дробь рисовалась чертой."""
    if not text or "frac" not in text:
        return text
    parts: list[str] = []
    last = 0
    for match in _MATH_PROTECTED_RE.finditer(text):
        parts.append(_wrap_fracs(text[last : match.start()]))
        parts.append(match.group(0))
        last = match.end()
    parts.append(_wrap_fracs(text[last:]))
    return "".join(parts)


def sanitize_rich(text: str) -> str:
    """Чистит HTML от опасных тегов, оставляя разметку Rich Message."""
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    for tag in RICH_DROP_TAGS:
        text = re.sub(
            rf"<{tag}\b[^>]*>.*?</{tag}>", "", text, flags=re.IGNORECASE | re.DOTALL
        )
        text = re.sub(rf"</?{tag}\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<img\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = autowrap_frac(text)

    # LaTeX внутри <tg-math> трогать нельзя: экранирование сломает формулу.
    math_elements: dict[str, str] = {}

    def _hide_math(match):
        key = f"\x00MATH{len(math_elements)}\x00"
        math_elements[key] = match.group(0)
        return key

    text = re.sub(
        r"<tg-math-block\b[^>]*>.*?</tg-math-block>|<tg-math\b[^>]*>.*?</tg-math>",
        _hide_math,
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    allowed_pattern = re.compile(
        rf"</?(?:{RICH_ALLOWED_TAGS})(?:\s+[^>]*)?>", re.IGNORECASE
    )
    placeholders: dict[str, str] = {}

    def _hide(match):
        key = placeholder_key(len(placeholders))
        placeholders[key] = match.group(0)
        return key

    text = allowed_pattern.sub(_hide, text)
    text = re.sub(
        r"&(?!(?:amp|lt|gt|quot|#\d+|#x[0-9a-f]+);)", "&amp;", text, flags=re.IGNORECASE
    )
    text = text.replace("<", "&lt;").replace(">", "&gt;")
    for key, tag in placeholders.items():
        text = text.replace(key, tag)
    for key, tag in math_elements.items():
        text = text.replace(key, tag)
    return text


TEX_SIMPLE = (
    (r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)"),
    (r"\\dfrac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)"),
    (r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)"),
    (r"\\cdot", "·"),
    (r"\\times", "×"),
    (r"\\div", "÷"),
    (r"\\pm", "±"),
    (r"\\le", "≤"),
    (r"\\ge", "≥"),
    (r"\\neq", "≠"),
    (r"\\approx", "≈"),
    (r"\\infty", "∞"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\gamma", "γ"),
    (r"\\pi", "π"),
)


def tex_to_plain(text: str) -> str:
    """Упрощает LaTeX для режимов без поддержки формул."""
    if not text:
        return text
    for pattern, repl in TEX_SIMPLE:
        text = re.sub(pattern, repl, text)
    text = text.replace("{", "").replace("}", "")
    return text


_THINK_BLOCK_RE = re.compile(
    r"<(?:thinking|thought|reasoning|analysis)\b[^>]*>.*?</(?:thinking|thought|reasoning|analysis)>",
    re.IGNORECASE | re.DOTALL,
)
_THINK_OPEN_RE = re.compile(
    r"<(?:thinking|thought|reasoning|analysis)\b[^>]*>.*$",
    re.IGNORECASE | re.DOTALL,
)


def strip_think_tags(text: str) -> str:
    """Убирает теги рассуждений, если провайдер положил их в видимый content."""
    if not text:
        return ""
    text = _THINK_BLOCK_RE.sub("", text)
    text = _THINK_OPEN_RE.sub("", text)
    return text.strip()


_MD_BLOCK_RE = re.compile(
    r"<(?:p|h[1-6]|ul|ol|li|blockquote|pre|details|table|thead|tbody|tr|th|td|footer)\b",
    re.IGNORECASE,
)


def _md_emphasis(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"~~(.+?)~~", r"<s>\1</s>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)", r"<i>\1</i>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    return text


def _md_inline(text: str) -> str:
    parts = re.split(r"(`[^`]+`)", text)
    out: list[str] = []
    for part in parts:
        if len(part) > 2 and part.startswith("`") and part.endswith("`"):
            out.append(f"<code>{part[1:-1]}</code>")
        else:
            out.append(_md_emphasis(part))
    return "".join(out)


def _md_table_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def markdown_to_rich(text: str) -> str:
    """Сырой Markdown → HTML для Rich Message."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return ""
    if _MD_BLOCK_RE.search(text):
        return text

    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            out.append(
                "<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>"
            )
            continue
        if not stripped:
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1))
            out.append(
                f"<h{level}>{_md_inline(heading.group(2).strip())}</h{level}>"
            )
            i += 1
            continue
        if stripped.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(re.sub(r"^\s*>\s?", "", lines[i]).strip())
                i += 1
            out.append(
                "<blockquote>"
                + _md_inline(" ".join(q for q in quote if q))
                + "</blockquote>"
            )
            continue
        if (
            "|" in stripped
            and i + 1 < n
            and re.match(r"^\s*\|?\s*:?-{2,}", lines[i + 1])
        ):
            header = _md_table_cells(stripped)
            i += 2
            body: list[list[str]] = []
            while i < n and "|" in lines[i] and lines[i].strip():
                body.append(_md_table_cells(lines[i]))
                i += 1
            thead = "<thead><tr>" + "".join(
                f"<th>{_md_inline(c)}</th>" for c in header
            ) + "</tr></thead>"
            tbody = "<tbody>" + "".join(
                "<tr>" + "".join(f"<td>{_md_inline(c)}</td>" for c in row) + "</tr>"
                for row in body
            ) + "</tbody>"
            out.append(f"<table>{thead}{tbody}</table>")
            continue
        unordered = re.match(r"^\s*[-*+]\s+(.*)$", line)
        if unordered:
            items: list[str] = []
            while i < n:
                m = re.match(r"^\s*[-*+]\s+(.*)$", lines[i])
                if not m:
                    break
                items.append(m.group(1))
                i += 1
            out.append(
                "<ul>" + "".join(f"<li>{_md_inline(it)}</li>" for it in items) + "</ul>"
            )
            continue
        ordered = re.match(r"^\s*\d+[.)]\s+(.*)$", line)
        if ordered:
            items = []
            while i < n:
                m = re.match(r"^\s*\d+[.)]\s+(.*)$", lines[i])
                if not m:
                    break
                items.append(m.group(1))
                i += 1
            out.append(
                "<ol>" + "".join(f"<li>{_md_inline(it)}</li>" for it in items) + "</ol>"
            )
            continue
        para = [stripped]
        i += 1
        while i < n and lines[i].strip() and not re.match(
            r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|```)", lines[i]
        ):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _md_inline(" ".join(para)) + "</p>")

    return "\n".join(out)


RICH_BLOCK_RE = re.compile(
    r"(<details\b[^>]*>.*?</details>|<h[1-6]\b[^>]*>.*?</h[1-6]>|"
    r"<p\b[^>]*>.*?</p>|<ul\b[^>]*>.*?</ul>|<ol\b[^>]*>.*?</ol>|"
    r"<blockquote\b[^>]*>.*?</blockquote>|<pre\b[^>]*>.*?</pre>|"
    r"<footer\b[^>]*>.*?</footer>|"
    r"<table\b[^>]*>.*?</table>|<tg-math-block\b[^>]*>.*?</tg-math-block>)",
    re.IGNORECASE | re.DOTALL,
)
RICH_TAG_RE = re.compile(
    rf"<(/?)({RICH_ALLOWED_TAGS})(?:\s[^>]*)?>", re.IGNORECASE
)


def _open_rich_tags(text: str) -> list[tuple[str, str]]:
    stack: list[tuple[str, str]] = []
    for match in RICH_TAG_RE.finditer(text):
        closing, tag = match.group(1), match.group(2).lower()
        if closing:
            for index in range(len(stack) - 1, -1, -1):
                if stack[index][0] == tag:
                    del stack[index:]
                    break
        else:
            stack.append((tag, match.group(0)))
    return stack


def _hard_split_rich(text: str, limit: int) -> list[str]:
    """Режет слишком длинный блок, закрывая и заново открывая теги."""
    chunks: list[str] = []
    remaining = text
    while len(remaining) > limit:
        cut = max(
            remaining.rfind("\n\n", 0, limit),
            remaining.rfind("\n", 0, limit),
            remaining.rfind(". ", 0, limit),
        )
        if cut < limit * 0.4:
            cut = limit
        # Не разрезаем HTML-тег посередине.
        if remaining.rfind("<", 0, cut) > remaining.rfind(">", 0, cut):
            cut = remaining.rfind("<", 0, cut)
            if cut <= 0:
                cut = remaining.find(">", limit) + 1 or limit
        chunk = remaining[:cut].rstrip()
        opened = _open_rich_tags(chunk)
        if opened:
            chunk += "".join(f"</{tag}>" for tag, _ in reversed(opened))
        chunks.append(chunk)
        reopen = "".join(raw for _, raw in opened)
        remaining = (reopen + remaining[cut:]).strip()
    if remaining.strip():
        chunks.append(remaining.strip())
    return chunks


def split_rich(text: str, limit: int = MAX_RICH_REPLY_LENGTH) -> list[str]:
    if len(text) <= limit:
        return [text] if text.strip() else []
    # Сначала режем по целым блокам (<p>, <h1>, <ul>, <details>...),
    # чтобы не разрывать теги. Внутри слишком длинного блока — по предложениям.
    blocks: list[str] = []
    for part in RICH_BLOCK_RE.split(text):
        if not part or not part.strip():
            continue
        stripped = part.strip()
        if RICH_BLOCK_RE.fullmatch(stripped):
            blocks.append(stripped)
        else:
            blocks.extend(p.strip() for p in re.split(r"\n{2,}", part) if p.strip())
    chunks: list[str] = []
    current = ""
    for block in blocks:
        if len(block) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split_rich(block, limit))
            continue
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) > limit:
            if current:
                chunks.append(current)
            current = block
        else:
            current = candidate
    if current:
        chunks.append(current)
    return [chunk for chunk in chunks if chunk.strip()]


def plain_from_rich(text: str) -> str:
    text = re.sub(
        r"<details\b[^>]*>.*?</details>", "", text, flags=re.IGNORECASE | re.DOTALL
    )
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"<footer\b[^>]*>(.*?)</footer>",
        lambda m: "\n\n<i>" + m.group(1) + "</i>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"</t[dh]>\s*", " · ", text, flags=re.IGNORECASE)
    text = re.sub(r"</tr>\s*", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"</(?:p|div|h[1-6]|li|blockquote)>", "\n", text, flags=re.IGNORECASE
    )
    text = re.sub(r"<[^>]+>", "", text)
    return tex_to_plain(html.unescape(text).strip())


def classic_from_rich(text: str) -> str:
    """Конвертирует Rich HTML в обычный Telegram HTML: заголовки → жирный."""
    text = re.sub(
        r"<details\b[^>]*>.*?</details>", "", text, flags=re.IGNORECASE | re.DOTALL
    )
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"<footer\b[^>]*>(.*?)</footer>",
        lambda m: "\n\n<i>" + m.group(1) + "</i>",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<h([1-6])\b[^>]*>(.*?)</h\1>",
        r"\n<b>\2</b>\n",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"<p\b[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li\b[^>]*>", "• ", text, flags=re.IGNORECASE)
    text = re.sub(r"</li>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</t[dh]>\s*", " · ", text, flags=re.IGNORECASE)
    text = re.sub(r"</tr>\s*", "\n", text, flags=re.IGNORECASE)
    text = re.sub(
        r"</?(?:ul|ol|div|span|table|thead|tbody|tr|td|th|mark|tg-math|tg-math-block)\b[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return tex_to_plain(text).strip()


def _footer_wrap(text: str, rich: bool) -> str:
    if rich:
        return f"<footer>{text}</footer>"
    return f"\n\n<i>{text}</i>"


def fmt_rub(value: float) -> str:
    text = f"{value:.2f}"
    if text == "0.00" and value > 0:
        text = "0.01"
    return text.replace(".", ",")


def fmt_sec_en(seconds: float) -> str:
    """Подпись в конце сообщения на английском: 9,6s."""
    return f"{seconds:.1f}".replace(".", ",") + "s"


def paid_price_rub(turn: Turn) -> float:
    info = MODEL_REGISTRY.get(normalize_model_key(turn.model)) or {}
    if info.get("section") != studio.PAID:
        return 0.0
    if info.get("family") == "zexkora":
        # Zexkora тарифицирует по токенам: ₽ за 1M ввода и вывода.
        track = turn.track
        if track is None:
            return 0.0
        prompt = int(track.prompt_tokens or 0)
        completion = int(track.completion_tokens or 0)
        return (
            prompt * float(info.get("price_in") or 0.0)
            + completion * float(info.get("price_out") or 0.0)
        ) / 1_000_000
    if info.get("family") != "apilsin":
        return 0.0
    if turn.track is not None and turn.track.cost_usd > 0:
        return float(turn.track.cost_usd) * USD_RUB
    return APILSIN_USD_PER_REQUEST.get(info.get("model"), 0.0) * USD_RUB


def octava_charge_text(turn: Turn) -> str:
    """Octav: сколько токенов баланса реально спишет сайт."""
    info = MODEL_REGISTRY.get(normalize_model_key(turn.model)) or {}
    if info.get("family") != "octava" or turn.track is None:
        return ""
    track = turn.track
    total = int(track.total_tokens or 0) or (
        int(track.prompt_tokens) + int(track.completion_tokens)
    )
    if total <= 0:
        return ""
    coefficient = float(info.get("coefficient") or 1.0)
    return f"charge {fmt_int(int(round(total * coefficient)))} tok."


def usage_footer(
    turn: Turn, rich: bool, show: bool = True, user_id: int | None = None
) -> str:
    """Мелкая подпись: модель · токены · время · цена · вызовы.

    Каждый пункт можно выключить в /profile → «Что в подписи».
    """
    # Без подписи цена тоже не показывается.
    if not show:
        return ""
    track = turn.track
    if track is None:
        return ""
    parts_on = footer_parts(user_id)
    label = esc(model_label(turn.model))
    try:
        price = paid_price_rub(turn)
    except Exception:
        logging.exception("price calculation failed")
        price = 0.0
    price_text = f"{fmt_rub(price)}₽" if price else ""
    try:
        charge_text = octava_charge_text(turn)
    except Exception:
        logging.exception("charge calculation failed")
        charge_text = ""
    kind = (track.kind or "").lower()

    if kind in ("image", "image_edit", "image_gen"):
        image_tokens = studio.IMAGE_CHARGE
        parts: list[str] = []
        if parts_on.get("model"):
            parts.append(label)
        if parts_on.get("tokens"):
            parts.append(f"{fmt_int(image_tokens)} tok.")
        if track.elapsed > 0 and parts_on.get("time"):
            parts.append(fmt_sec_en(track.elapsed))
        if parts_on.get("action"):
            parts.append("photo edit" if "edit" in kind else "generation")
        if parts_on.get("price") and price_text:
            parts.append(price_text)
        if parts_on.get("charge") and charge_text:
            parts.append(charge_text)
        if not parts:
            return ""
        return _footer_wrap(" · ".join(parts), rich)

    external = track.external or {}
    total = int(track.total_tokens or 0)
    if total <= 0 and not track.search_calls and not price_text:
        return ""
    completion = int(getattr(track, "completion_tokens", 0) or 0)
    speed_text = ""
    if completion > 0 and track.elapsed > 0:
        speed_text = f"{fmt_int(int(round(completion / track.elapsed)))} tok/s"
    parts = []
    if parts_on.get("model"):
        parts.append(label)
    if parts_on.get("tokens"):
        parts.append(f"{fmt_int(total)} tok.")
    if parts_on.get("speed") and speed_text:
        parts.append(speed_text)
    if track.elapsed > 0 and parts_on.get("time"):
        parts.append(fmt_sec_en(track.elapsed))
    if external.get("фото") and parts_on.get("photo"):
        parts.append(f"photo {fmt_int(external['фото'])}")
    if external.get("голос") and parts_on.get("voice"):
        parts.append("voice")
    if track.search_calls and parts_on.get("search"):
        parts.append(f"search {fmt_int(track.search_calls)}")
    if parts_on.get("price") and price_text:
        parts.append(price_text)
    if parts_on.get("charge") and charge_text:
        parts.append(charge_text)
    if not parts:
        return ""
    return _footer_wrap(" · ".join(parts), rich)


def effective_reasoning_effort(info: dict, effort: str) -> str:
    """Честный уровень размышлений с учётом возможностей модели.

    Не подменяем модель: если она не умеет не думать, «Не думать»
    становится минимальным размышлением. Если не умеет думать — «off».
    """
    if not info.get("reasoning"):
        return "off"
    if not info.get("can_disable_reasoning") and effort == "off":
        return "medium"
    return effort


def silent_reasoning_note(streamer: "RichStreamer | None", effort: str) -> str:
    """Честная пометка: модель думала, но текст мыслей не прислала."""
    if streamer is None or effort == "off":
        return ""
    if streamer._thoughts_html():
        return ""
    return (
        "<p><i>🧠 Модель оставила рассуждения внутренними — "
        "текст мыслей она не прислала.</i></p>"
    )


def reasoning_to_html(raw: str) -> str:
    """Размышления модели → аккуратные абзацы Rich Message.

    Модели шлют мысли либо обычным текстом, либо слипшимися жирными
    тезисами вида `**Сравниваю таблицы****Проверяю исключения**`.
    Приводим это к <p> и <b>, чтобы не показывать сырой Markdown.
    """
    text = strip_think_tags(raw or "").strip()
    if not text:
        return ""
    # Слипшиеся тезисы: **A****B** → **A** **B** (пары разбираются по очереди).
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = text.replace("**", "")
    text = text.replace("</b><b>", "</b> <b>")
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-•]\s+", "• ", text, flags=re.MULTILINE)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    body = sanitize_rich(text)
    paragraphs = [chunk.strip() for chunk in re.split(r"\n{2,}", body) if chunk.strip()]
    split: list[str] = []
    for chunk in paragraphs:
        lines = [line.strip() for line in chunk.split("\n") if line.strip()]
        if len(lines) > 1 and all(len(line) <= 300 for line in lines):
            split.extend(lines)
        else:
            split.append(chunk)
    return "\n".join(f"<p>{chunk}</p>" for chunk in split[:40])


class RichStreamer:
    """Draft-стриминг Rich Message: мысли в <details>, текст — как статья."""

    def __init__(self, turn: Turn) -> None:
        self.turn = turn
        self.draft_id = random.randint(1, 2**31 - 1)
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.draft_ok = True
        self.finished = False
        self.last_update = 0.0
        self.writing_started = False

    def reset(self) -> None:
        # Между раундами инструментов сбрасываем только текст ответа:
        # размышления уже показаны пользователю и не должны исчезать.
        self.content.clear()

    def restart(self) -> None:
        # Повтор после сбоя модели: мысли неудачной попытки тоже убираем.
        self.content.clear()
        self.reasoning.clear()

    def _thoughts_html(self) -> str:
        raw = strip_text_tool_calls("".join(self.reasoning)).strip()
        if not raw:
            return ""
        # Мысли идут в том же сообщении, что и начало ответа. Если модель
        # вывалила простыню, показываем только начало: иначе <details>
        # вытеснит сам ответ в следующее сообщение.
        cut = raw[:REASONING_PREVIEW_CHARS]
        if len(raw) > REASONING_PREVIEW_CHARS:
            cut = cut.rstrip()
            stop = max(
                cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("\n")
            )
            if stop > 300:
                cut = cut[: stop + 1]
            else:
                cut = cut[: REASONING_PREVIEW_CHARS - 1].rstrip() + "…"
        body = reasoning_to_html(cut)
        if not body:
            return ""
        return (
            "<details open><summary>🧠 Размышления</summary>\n"
            f"{body}\n</details>"
        )

    def build_html(self) -> str:
        # Сначала размышления, потом ответ — одним rich-сообщением.
        parts: list[str] = []
        thoughts = self._thoughts_html()
        if thoughts:
            parts.append(thoughts)
        raw = strip_think_tags(strip_text_tool_calls("".join(self.content)))
        body = sanitize_rich(markdown_to_rich(raw))
        if body:
            parts.append(body)
        return "\n\n".join(parts)

    async def on_delta(self, kind: str, piece: str) -> None:
        if kind == "content":
            self.content.append(piece)
            if not self.writing_started:
                self.writing_started = True
                await self.turn.status.show("🖋 Пишу…", force=True)
        else:
            self.reasoning.append(piece)
        now = time.monotonic()
        if now - self.last_update < RICH_DRAFT_INTERVAL:
            return
        self.last_update = now
        await self.push_draft()

    async def push_draft(self) -> None:
        if not self.draft_ok:
            return
        html_text = self.build_html()
        if not html_text:
            return
        if len(html_text) > MAX_RICH_REPLY_LENGTH:
            pieces = split_rich(html_text)
            html_text = pieces[0] if pieces else html_text[:MAX_RICH_REPLY_LENGTH]
        try:
            await bot.send_rich_message_draft(
                chat_id=self.turn.chat_id,
                draft_id=self.draft_id,
                rich_message=InputRichMessage(html=html_text),
            )
        except Exception as e:
            logging.info(f"rich draft disabled: {e}")
            self.draft_ok = False

    async def _deliver(self, html_text: str) -> None:
        if not html_text.strip():
            return
        try:
            await bot.send_rich_message(
                chat_id=self.turn.chat_id,
                rich_message=InputRichMessage(html=html_text),
            )
        except Exception as e:
            logging.warning(f"send_rich_message failed: {e}; fallback to text")
            classic = classic_from_rich(html_text)
            if classic:
                await send_text(self.turn, classic)
                return
            plain = plain_from_rich(html_text)
            if plain:
                await send_text(self.turn, plain)

    async def finish(self, answer: str = "", footer: str = "") -> None:
        if self.finished:
            return
        self.finished = True
        raw = strip_think_tags(strip_text_tool_calls("".join(self.content))).strip()
        if not raw:
            raw = strip_think_tags(strip_text_tool_calls(answer or "")).strip()
        body = sanitize_rich(markdown_to_rich(raw))
        parts: list[str] = []
        thoughts = self._thoughts_html()
        if thoughts:
            parts.append(thoughts)
        if body:
            parts.append(body)
        full = "\n\n".join(parts)
        if footer:
            full = (full + "\n\n" + footer) if full else footer
        if not full.strip():
            return
        # Мысли и ответ — в одном rich-сообщении; длинный текст режем по блокам,
        # чтобы ни один кусок не превышал лимит Telegram.
        for chunk in split_rich(full):
            await self._deliver(chunk)


# ============================================================
# СКАЧИВАНИЕ МЕДИА
# ============================================================


async def download_image_bytes(message: Message) -> bytes:
    if message.photo:
        file_id = message.photo[-1].file_id
    elif message.document and (message.document.mime_type or "").startswith("image/"):
        file_id = message.document.file_id
    else:
        raise ValueError("В сообщении нет изображения")

    file = await bot.get_file(file_id)
    buf = await bot.download_file(file.file_path)
    buf.seek(0)
    data = buf.read()
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("изображение больше 8 МБ")
    return data


async def download_media_to_temp(message: Message) -> str:
    media = message.voice or message.audio
    if media is None:
        raise ValueError("В сообщении нет голосового")
    file = await bot.get_file(media.file_id)
    suffix = audio_extension(media, file.file_path)
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    await bot.download_file(file.file_path, path)
    return path


# ============================================================
# ДОКУМЕНТЫ И ССЫЛКИ
# ============================================================

URL_RE = re.compile(r"https?://[^\s<>\"']+")
_URL_TAIL = ".,;:!?…»\"'"


def _clean_url(raw: str) -> str:
    url = (raw or "").strip()
    while url and url[-1] in _URL_TAIL:
        url = url[:-1]
    # Фраза вида «(см. https://site/page)»: убираем лишнюю закрывающую скобку.
    while url.endswith(")") and url.count("(") < url.count(")"):
        url = url[:-1]
    return url


def extract_urls(message: Message) -> list[str]:
    """Достаёт ссылки из текста и скрытых text_link, без дублей."""
    found: list[str] = []
    for entities in (message.entities, message.caption_entities):
        for entity in entities or []:
            if getattr(entity, "type", "") == "text_link":
                url = getattr(entity, "url", None)
                if url:
                    found.append(url)
    found.extend(URL_RE.findall(message.text or message.caption or ""))

    urls: list[str] = []
    for raw in found:
        url = _clean_url(raw)
        if url and url not in urls:
            urls.append(url)
    return urls[:MAX_LINKS_PER_MESSAGE]


def strip_urls(text: str, urls: list[str]) -> str:
    """Убирает ссылки из текста, чтобы понять, остался ли вопрос."""
    out = URL_RE.sub(" ", text or "")
    for url in urls:
        out = out.replace(url, " ")
    return re.sub(r"\s+", " ", out).strip(" \t\n,.:;!?—-")


def document_block(filename: str, extracted) -> str:
    pages = f", {extracted.pages} стр." if extracted.pages else ""
    note = f" ({extracted.note})" if extracted.note else ""
    return (
        f"Содержимое документа «{filename}»{pages}{note}:\n"
        f"{extracted.text or '[текст не извлечён]'}"
    )


def link_block(url: str, extracted) -> str:
    title = extracted.title or url
    note = f" ({extracted.note})" if extracted.note else ""
    return f"Содержимое страницы «{title}» ({url}){note}:\n{extracted.text}"


async def download_document_bytes(message: Message) -> bytes:
    doc = message.document
    if doc is None:
        raise ValueError("В сообщении нет документа")
    limit = docs_reader.MAX_DOC_BYTES if DOCUMENTS_SUPPORTED else 10 * 1024 * 1024
    if doc.file_size and doc.file_size > limit:
        raise ValueError(f"файл больше {limit // (1024 * 1024)} МБ")
    file = await bot.get_file(doc.file_id)
    buf = await bot.download_file(file.file_path)
    buf.seek(0)
    data = buf.read()
    if len(data) > limit:
        raise ValueError(f"файл больше {limit // (1024 * 1024)} МБ")
    return data


def extract_document_text(data: bytes, filename: str, mime: str):
    return docs_reader.extract_document(
        data, filename, mime, limit=DOC_TEXT_LIMIT
    )


async def read_link_blocks(urls: list[str]) -> tuple[list[str], int]:
    """Читает страницы параллельно. Возвращает блоки и число успешных."""
    if not DOCUMENTS_SUPPORTED:
        return (
            [
                f"Содержимое страницы {url}: не удалось прочитать "
                "(чтение ссылок отключено на сервере)."
                for url in urls
            ],
            0,
        )
    tasks = [docs_reader.fetch_link(url, http_client) for url in urls]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    blocks: list[str] = []
    ok_count = 0
    for url, result in zip(urls, results):
        if isinstance(result, Exception):
            reason = str(result) or "неизвестная ошибка"
            blocks.append(
                f"Содержимое страницы {url}: не удалось прочитать ({reason})."
            )
            logging.warning(f"link read failed: {url} | {reason}")
        else:
            blocks.append(link_block(url, result))
            ok_count += 1
    return blocks, ok_count


async def cached_document_entries(
    message: Message, *, include_last: bool = False
) -> list[str]:
    """Достаёт прочитанный документ/страницу для текущего вопроса.

    Ответ на файл ищется по message_id. ``include_last`` нужен при
    выключенном контексте: тогда документ не попал в историю.
    """
    chat_id = message.chat.id
    reply = message.reply_to_message
    if reply is not None and reply.document and DOCUMENTS_SUPPORTED:
        cached = get_cached_source(chat_id, reply.message_id)
        if cached:
            return [cached[1]]
        doc = reply.document
        name = doc.file_name or "документ"
        if docs_reader.is_supported(name, doc.mime_type or ""):
            try:
                data = await download_document_bytes(reply)
                extracted = extract_document_text(
                    data, name, doc.mime_type or ""
                )
                if extracted.text:
                    block = document_block(name, extracted)
                    cache_source(chat_id, reply.message_id, name, block)
                    return [block]
            except Exception as e:
                logging.warning(f"cached document re-read failed: {e}")
    if include_last:
        cached = get_cached_source(chat_id)
        if cached:
            return [cached[1]]
    return []


async def get_photo_description(
    message: Message, *, track: Track | None = None, provider: str = "groq"
) -> str:
    key = (message.chat.id, message.message_id)
    cached = _media_cache.get(key)
    if cached:
        return cached
    try:
        data = await download_image_bytes(message)
        desc = await describe_image(data, track=track)
    except Exception as e:
        logging.warning(f"describe photo failed: {e}")
        desc = "[фото] (не удалось описать)"

    _media_cache[key] = desc
    if len(_media_cache) > 500:
        for old_key in list(_media_cache.keys())[:150]:
            _media_cache.pop(old_key, None)
    return desc


async def get_voice_text(message: Message, *, track: Track | None = None) -> str:
    key = (message.chat.id, message.message_id)
    cached = _media_cache.get(key)
    if cached:
        return cached

    path = None
    try:
        path = await download_media_to_temp(message)
        text = await transcribe_voice(path, track=track)
    except Exception as e:
        logging.warning(f"transcribe failed: {e}")
        text = ""
    finally:
        if path:
            try:
                os.unlink(path)
            except Exception:
                pass

    if not text:
        text = "[голосовое] (не удалось расшифровать)"

    _media_cache[key] = text
    return text


# ============================================================
# РЕПЛАИ
# ============================================================


async def build_reply_block(
    message: Message,
    need_media: bool = True,
    *,
    track: Track | None = None,
    provider: str = "groq",
) -> tuple[str, str]:
    """Возвращает (цитата для контекста, описание медиа из реплая)."""
    reply = message.reply_to_message
    if not reply:
        return "", ""

    author = display_user(reply.from_user) if reply.from_user else "канал"
    body = ""
    media_desc = ""

    if reply.photo:
        if need_media:
            media_desc = await get_photo_description(reply, track=track, provider=provider)
            body = f"фото: {media_desc}"
        else:
            body = "[фото]"
    elif reply.document and (reply.document.mime_type or "").startswith("image/"):
        if need_media:
            media_desc = await get_photo_description(reply, track=track, provider=provider)
            body = f"фото: {media_desc}"
        else:
            body = "[фото]"
    elif reply.voice or reply.audio:
        if need_media:
            media_desc = await get_voice_text(reply, track=track)
            body = f"голосовое: {media_desc}"
        else:
            body = "[голосовое]"
    elif reply.document:
        name = reply.document.file_name or "документ"
        body = f"документ «{name}»"
        if reply.caption:
            body += f" (подпись: {reply.caption[:200]})"
    elif reply.text:
        body = reply.text[:500]
    elif reply.caption:
        body = reply.caption[:500]
    else:
        body = media_placeholder(reply) or "[сообщение]"

    if reply.caption and reply.photo:
        body += f" (подпись: {reply.caption[:200]})"

    return f"[в ответ на сообщение {author}: «{body}»] ", media_desc


# ============================================================
# ИНСТРУМЕНТЫ И ОТВЕТ
# ============================================================


async def send_widget_card(turn: Turn, html_text: str, caption: str = "") -> bool:
    """Отправляет HTML-виджет (только ЛС: ограничение Bot API)."""
    if not WIDGET_SUPPORTED or not turn.is_private:
        return False
    kwargs = {"chat_id": turn.chat_id, "html": html_text}
    if caption:
        kwargs["caption"] = caption
    try:
        await bot.send_widget(**kwargs)
        return True
    except Exception as e:
        text = str(e)
        if "WIDGET_NOT_ALLOWED" in text:
            # Telegram ограничил sendWidget обычным ботам (с 13.11.2026).
            # Больше не тратим запросы: работаем текстовыми версиями.
            globals()["WIDGET_SUPPORTED"] = False
            logging.warning(
                "sendWidget запрещён Telegram для этого бота "
                "(INPUT_MEDIA_WIDGET_NOT_ALLOWED). Виджеты отключены до "
                "перезапуска, включён текстовый фолбэк."
            )
        else:
            logging.warning(f"send_widget failed: {e}")
        return False


async def enrich_dashboard_users(data: dict) -> dict:
    """Добавляет к топ-пользователям читаемую подпись вместо одного ID."""
    users = data.get("top_users") or []
    if not users:
        return data
    await resolve_user_names([u.get("user_id") for u in users])
    enriched = []
    for user in users:
        item = dict(user)
        item["label"] = user_plain(
            user.get("user_id"), user.get("username", ""), user.get("full_name", "")
        )
        enriched.append(item)
    data = dict(data)
    data["top_users"] = enriched
    return data


async def send_dashboard_message(
    chat_id: int, data: dict, period_label: str = "24 часа"
) -> str:
    """Дашборд виджетом, а если Telegram запрещает виджеты — обычным текстом."""
    data = await enrich_dashboard_users(data)
    if WIDGET_SUPPORTED:
        try:
            html_text, caption = render_dashboard(data, period_label)
            await bot.send_widget(chat_id=chat_id, html=html_text, caption=caption)
            return "widget"
        except Exception as e:
            if "WIDGET_NOT_ALLOWED" in str(e):
                globals()["WIDGET_SUPPORTED"] = False
                logging.warning(
                    "sendWidget запрещён Telegram; дашборд отправляю текстом."
                )
            else:
                logging.warning(f"dashboard widget failed: {e}")
    await bot.send_message(chat_id, dashboard_text(data, period_label))
    return "text"


async def send_checklist_card(turn: Turn, title: str, tasks: list[str]) -> bool:
    """Чек-лист: нативный (через business), иначе интерактивный виджет, иначе текст.

    Bot API разрешает sendChecklist только для подключённого business-аккаунта,
    поэтому в обычной личке рисуем интерактивный HTML-чек-лист: галочки
    переключаются на клиенте.
    """
    title = title[:120]
    clean = [str(task).strip()[:100] for task in tasks if str(task or "").strip()][:30]
    if not clean:
        return False

    if CHECKLIST_SUPPORTED and _business_connection_id:
        try:
            checklist = InputChecklist(
                title=title,
                tasks=[
                    InputChecklistTask(id=index + 1, text=text)
                    for index, text in enumerate(clean)
                ],
                others_can_add_tasks=False,
                others_can_mark_tasks_as_done=True,
            )
            await bot.send_checklist(
                business_connection_id=_business_connection_id,
                chat_id=turn.chat_id,
                checklist=checklist,
            )
            return True
        except Exception as e:
            logging.warning(f"send_checklist failed: {e}; using widget")

    if WIDGET_SUPPORTED and turn.is_private:
        try:
            html_text, caption = render_checklist(title, clean)
            if await send_widget_card(turn, html_text, caption):
                return True
        except Exception as e:
            logging.warning(f"checklist widget failed: {e}")

    lines = [f"<b>{esc(title)}</b>"] + [f"☐ {esc(text)}" for text in clean]
    await send_text(turn, "\n".join(lines))
    return False


_TOOL_PROVIDER_MODEL = {
    "web_search": ("tavily", "поиск"),
    "render_widget": ("бот", "виджет"),
    "make_checklist": ("бот", "чек-лист"),
    "send_file": ("бот", "файл"),
}


def _tool_provider_model(name: str) -> tuple[str, str]:
    return _TOOL_PROVIDER_MODEL.get(name, ("бот", ""))


async def execute_tool(turn: Turn, name: str, args: dict) -> str:
    started = time.perf_counter()
    status = "ok"
    error_text = ""
    turn.tools_used.append(name)
    try:
        if name == "web_search":
            if not turn.search_allowed:
                return (
                    "Поиск в интернете выключен в настройках пользователя. "
                    "Скажи об этом и ответь из своих знаний."
                )
            query = (args.get("query") or "").strip()
            if not query:
                return "Ошибка: пустой поисковый запрос."
            await turn.status.show("🔍 Ищу в интернете…")
            logging.info(f"[{turn.chat_id}] TOOL web_search: {query}")
            results = await search_web(query, section=turn.section)
            if turn.track is not None:
                turn.track.search_calls += 1
            return render_results(results)

        if name == "render_widget":
            kind = (args.get("kind") or "").strip().lower()
            spec = args.get("spec") if isinstance(args.get("spec"), dict) else {}
            title = (args.get("title") or "").strip()
            if title and "title" not in spec:
                spec = dict(spec, title=title)
            try:
                html_text, caption = render_widget(kind, spec)
            except WidgetError as e:
                return f"Виджет не отправлен: {e}"
            except Exception as e:
                logging.exception("Widget render error")
                return f"Ошибка виджета: {e}"

            await turn.status.show("🧩 Собираю виджет…")
            logging.info(f"[{turn.chat_id}] TOOL render_widget: {kind}")
            if not turn.is_private:
                await send_text(turn, widget_text_version(kind, spec))
                return "В группах виджеты недоступны. Отправил текстовую версию."
            if await send_widget_card(turn, html_text, caption):
                return "Виджет отправлен пользователю."
            await send_text(turn, widget_text_version(kind, spec))
            return "Клиент не поддержал виджет. Отправил текстовую версию."

        if name == "make_checklist":
            title = (args.get("title") or "Чек-лист").strip()[:120]
            raw_tasks = args.get("tasks") or []
            tasks = [str(task).strip() for task in raw_tasks if str(task).strip()][:30]
            if not tasks:
                return "Ошибка: пустой список пунктов."
            await turn.status.show("📋 Собираю чек-лист…")
            logging.info(f"[{turn.chat_id}] TOOL make_checklist: {len(tasks)} пунктов")
            ok = await send_checklist_card(turn, title, tasks)
            if ok:
                return "Чек-лист отправлен пользователю."
            return "Клиент не поддержал чек-лист. Отправил текстом."

        if name == "send_file":
            if not turn.is_private:
                return "Файлы отправляются только в личном чате."
            owner = (
                turn.track.user_id
                if turn.track is not None
                else (turn.message.from_user.id if turn.message.from_user else None)
            )
            if owner is None or not user_agent(owner):
                return (
                    "Отправка файлов доступна только в режиме агента. "
                    "Включи его в /models → Режимы."
                )
            filename = safe_filename(args.get("filename") or "file.txt")
            content = args.get("content")
            if content is None:
                content = args.get("text") or ""
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, indent=2)
            data = content.encode("utf-8")
            if not data:
                return "Ошибка: пустое содержимое файла."
            if len(data) > MAX_FILE_BYTES:
                return (
                    f"Файл больше 1 МБ ({fmt_int(len(data))} байт). "
                    "Сократи содержимое и попробуй снова."
                )
            await turn.status.show("📎 Отправляю файл…")
            logging.info(
                f"[{turn.chat_id}] TOOL send_file: {filename} ({len(data)} байт)"
            )
            try:
                await turn.message.answer_document(
                    BufferedInputFile(data, filename=filename)
                )
            except Exception as e:
                return f"Не удалось отправить файл: {e}"
            return f"Файл {filename} отправлен пользователю."

        if name == "remember":
            text = str((args or {}).get("text") or "").strip()
            user = turn.message.from_user
            if not text:
                return "Ошибка: пустой факт."
            if user is None or not turn.is_private:
                return "Память доступна только в личном чате."
            saved = await storage.add_memory(user.id, text, source="tool")
            if saved is None:
                return "Не удалось запомнить: факт слишком короткий."
            return f"Запомнил: {saved['text']}"

        return "Неизвестный инструмент."
    except Exception as e:
        status = "error"
        error_text = str(e)
        raise
    finally:
        if turn.track is not None:
            prov, mdl = _tool_provider_model(name)
            await storage.add_tool(
                request_id=turn.track.request_id,
                user_id=turn.track.user_id,
                chat_id=turn.track.chat_id,
                tool=name,
                provider=prov,
                model=mdl,
                args_preview=json.dumps(args, ensure_ascii=False)[:300],
                status=status,
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=error_text,
            )


TEXT_TOOL_NAMES = ("make_checklist", "render_widget", "web_search", "send_file")
_TEXT_TOOL_BLOCK_RE = re.compile(
    rf"<({'|'.join(TEXT_TOOL_NAMES)})\b([^>]*?)"
    r"(?:/>|>(.*?)</\1\s*>)",
    re.IGNORECASE | re.DOTALL,
)
_TEXT_TOOL_START_RE = re.compile(
    rf"<({'|'.join(TEXT_TOOL_NAMES)})\b[^>]*>", re.IGNORECASE
)
_TEXT_TOOL_CLOSE_RE = re.compile(
    rf"</({'|'.join(TEXT_TOOL_NAMES)})\s*>", re.IGNORECASE
)
_TEXT_TOOL_TAIL_RE = re.compile(
    rf"\s*<({'|'.join(TEXT_TOOL_NAMES)})\b[^>]*$",
    re.IGNORECASE | re.DOTALL,
)
_ATTR_RE = re.compile(
    r"([\w-]+)\s*=\s*(\"([^\"]*)\"|'([^']*)'|([^\s\"'>]+))",
    re.DOTALL,
)


def _autoclose_text_tools(text: str) -> str:
    """Достраивает закрывающие теги текстовых вызовов.

    Модели часто закрывают вложенный тег вместо внешнего (`<tasks>` вместо
    `<make_checklist>`): вызов без `</make_checklist>` протекал бы в ответ
    как сырой текст. Собираем структуру по порядку открытия и закрываем сами.
    """
    out: list[str] = []
    stack: list[str] = []
    pos = 0
    while True:
        start = _TEXT_TOOL_START_RE.search(text, pos)
        close = _TEXT_TOOL_CLOSE_RE.search(text, pos)
        if start and (close is None or start.start() < close.start()):
            name = start.group(1).lower()
            out.append(text[pos:start.start()])
            out.append(start.group(0))
            pos = start.end()
            if start.group(0).endswith("/>"):
                continue
            stack.append(name)
            continue
        if close:
            name = close.group(1).lower()
            out.append(text[pos:close.start()])
            pos = close.end()
            if name in stack:
                while stack:
                    top = stack.pop()
                    out.append(f"</{top}>")
                    if top == name:
                        break
            continue
        break
    out.append(text[pos:])
    if stack:
        out.append("".join(f"</{name}>" for name in reversed(stack)))
    return "".join(out)


def _parse_text_tool_attrs(raw: str) -> dict:
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(raw or ""):
        key = match.group(1).lower()
        value = match.group(3) or match.group(4) or match.group(5) or ""
        attrs[key] = html.unescape(value).strip()
    return attrs


def _json_or_none(text: str):
    try:
        return json.loads(text)
    except Exception:
        return None


def _split_tasks(value) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    parsed = _json_or_none(text)
    if isinstance(parsed, list):
        return [str(item).strip() for item in parsed if str(item).strip()]
    parts = re.split(r"\s*(?:\||;|\n|•|·)\s*", text)
    return [part.strip(" -—\t") for part in parts if part.strip(" -—\t")]


def _text_tool_args(name: str, attrs: dict, body: str) -> dict:
    body = (body or "").strip()
    # Модели часто оборачивают данные в свои теги: <tasks>[...]</tasks>.
    wrapped = re.match(
        r"^<([a-z_]+)\b[^>]*>(.*)</\1\s*>$", body, re.IGNORECASE | re.DOTALL
    )
    if wrapped:
        body = wrapped.group(2).strip()
    else:
        # Незакрытая обёртка: `<tasks>[...]` без `</tasks>`.
        opening = re.match(r"^<([a-z_]+)\b[^>]*>", body, re.IGNORECASE)
        if opening and not opening.group(0).endswith("/>"):
            body = body[opening.end():].strip()
    args: dict = dict(attrs)
    data = _json_or_none(body) if body else None

    if name == "make_checklist":
        if isinstance(data, dict):
            args.update(data)
        elif isinstance(data, list):
            args["tasks"] = data
        tasks = args.get("tasks")
        if isinstance(tasks, str):
            args["tasks"] = _split_tasks(tasks)
        elif isinstance(tasks, list):
            args["tasks"] = _split_tasks(tasks)
        elif body and not isinstance(data, (dict, list)):
            args["tasks"] = _split_tasks(body)
        args.setdefault("title", "Чек-лист")
        return args

    if name == "render_widget":
        if isinstance(data, dict):
            args.update(data)
        elif body:
            args["spec"] = body
        kind = str(args.get("kind") or args.get("type") or "").strip().lower()
        if kind:
            args["kind"] = kind
        spec = args.get("spec")
        if isinstance(spec, str):
            parsed_spec = _json_or_none(spec)
            if parsed_spec is not None:
                args["spec"] = parsed_spec
        return args

    if name == "send_file":
        if isinstance(data, dict):
            args.update(data)
        if body and not args.get("content"):
            args["content"] = body
        return args

    # web_search
    if body and not args.get("query"):
        args["query"] = body
    return args


def extract_text_tool_calls(text: str) -> tuple[str, list[tuple[str, dict]]]:
    """Находит текстовые вызовы вида <make_checklist ...> и вырезает их из ответа."""
    raw = _autoclose_text_tools(text or "")
    calls: list[tuple[str, dict]] = []

    def _take(match: re.Match) -> str:
        name = match.group(1).lower()
        attrs = _parse_text_tool_attrs(match.group(2) or "")
        args = _text_tool_args(name, attrs, match.group(3) or "")
        calls.append((name, args))
        return ""

    cleaned = _TEXT_TOOL_BLOCK_RE.sub(_take, raw)
    cleaned = _TEXT_TOOL_TAIL_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, calls


def strip_text_tool_calls(text: str) -> str:
    """Только чистит текст, ничего не выполняя (для стрима и финального ответа)."""
    return extract_text_tool_calls(text)[0]


def _tool_cache_key(name: str, args: dict) -> tuple[str, str]:
    """Ключ повтора: имя инструмента + канонический JSON аргументов."""
    try:
        canon = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        canon = str(args)
    return (str(name), canon)


async def _final_answer(
    provider: str,
    messages: list[dict],
    *,
    track: Track | None,
    effort: str,
    max_tokens: int | None,
    model: str | None,
    model_key: str | None,
    tools: list[dict] | None,
    on_delta,
    reset_cb,
    temperature: float | None = None,
) -> str:
    """Итоговый ответ без инструментов.

    Два захода: второй — с меньшей глубиной размышлений и удвоенным
    бюджетом, чтобы мысли не съели весь max_tokens. Ошибки логируем,
    а не глотаем молча.
    """
    spec = MODEL_REGISTRY.get(model_key) if model_key else None
    try:
        max_output = int((spec or {}).get("max_output") or 0)
    except (TypeError, ValueError):
        max_output = 0
    base_budget = reasoning_token_budget(spec, effort, max_tokens)
    retry_effort = "medium" if effort == "high" else effort
    retry_budget = base_budget * 2 if base_budget else base_budget
    if max_output > 0:
        retry_budget = min(retry_budget or max_output, max_output)
    plan = [(effort, base_budget), (retry_effort, retry_budget)]
    last_error: Exception | None = None
    for index, (try_effort, try_budget) in enumerate(plan, start=1):
        try:
            final = await call_model(
                provider,
                messages,
                tools=tools,
                tool_choice="none" if tools is not None else None,
                track=track,
                effort=try_effort,
                max_tokens=try_budget or None,
                model=model,
                model_key=model_key,
                on_delta=on_delta,
                reset_cb=reset_cb,
                temperature=temperature,
            )
        except Exception as e:
            last_error = e
            logging.warning(
                f"{_log_tag(track)} | TOOL final #{index} failed | provider={provider} | "
                f"model={model_key or model} | effort={try_effort} | "
                f"max_tokens={try_budget} | error={e}"
            )
            if reset_cb is not None:
                reset_cb()
            continue
        last_error = None
        content = (final.content or "").strip()
        logging.info(
            f"{_log_tag(track)} | TOOL final #{index} | provider={provider} | "
            f"model={model_key or model} | effort={try_effort} | "
            f"max_tokens={try_budget} | "
            f"finish={getattr(final, 'finish_reason', '') or '?'} | "
            f"completion={getattr(final, 'completion_tokens', 0)} | "
            f"reasoning={getattr(final, 'reasoning_tokens', 0)} | content_len={len(content)}"
        )
        if content:
            clean, text_calls = extract_text_tool_calls(content)
            if clean:
                return clean
            if not text_calls:
                return content
        if reset_cb is not None:
            reset_cb()
    if last_error is not None:
        logging.warning(
            f"{_log_tag(track)} | TOOL final empty after {len(plan)} tries | provider={provider} | "
            f"model={model_key or model} | error={last_error}"
        )
    else:
        logging.warning(
            f"{_log_tag(track)} | TOOL final empty after {len(plan)} tries | provider={provider} | "
            f"model={model_key or model}"
        )
    return ""


async def run_tools(
    messages,
    tools,
    executor,
    forced=None,
    *,
    provider: str = "groq",
    track: Track | None = None,
    effort: str = "off",
    model: str | None = None,
    model_key: str | None = None,
    on_delta=None,
    reset_cb=None,
    max_tokens: int | None = None,
    max_steps: int = 4,
    temperature: float | None = None,
) -> str:
    choice = forced or "auto"
    limit = max_tokens or (
        CHAT_MAX_TOKENS if provider == "groq" else PREMIUM_MAX_TOKENS
    )
    tool_cache: dict[tuple[str, str], str] = {}
    tool_budget = MAX_TOOL_CALLS_PER_TURN

    async def run_tool(name: str, args: dict) -> str:
        nonlocal tool_budget
        key = _tool_cache_key(name, args)
        if name in DEDUP_TOOL_NAMES and key in tool_cache:
            logging.info(f"{_log_tag(track)} | TOOL dedup | {name} уже вызывался, повтор не нужен")
            return tool_cache[key]
        if tool_budget <= 0:
            logging.info(f"{_log_tag(track)} | TOOL cap | {name} пропущен: лимит вызовов исчерпан")
            return (
                "Лимит вызовов инструментов на один ответ исчерпан. "
                "Ответь по уже собранным данным."
            )
        tool_budget -= 1
        try:
            output = await executor(name, args)
        except Exception as e:
            logging.warning(
                f"{_log_tag(track)} | TOOL {name} failed | args={str(args)[:200]} | error={e}"
            )
            output = f"Ошибка инструмента: {e}"
        output = str(output)
        tool_cache[key] = output
        return output

    async def ask_final() -> str:
        if reset_cb is not None:
            reset_cb()
        return await _final_answer(
            provider,
            messages,
            track=track,
            effort=effort,
            max_tokens=limit,
            model=model,
            model_key=model_key,
            tools=tools,
            on_delta=on_delta,
            reset_cb=reset_cb,
            temperature=temperature,
        )

    for step in range(1, max(1, max_steps) + 1):
        try:
            result = await call_model(
                provider,
                messages,
                tools=tools,
                tool_choice=choice,
                track=track,
                effort=effort,
                max_tokens=limit,
                model=model,
                model_key=model_key,
                on_delta=on_delta,
                reset_cb=reset_cb,
                temperature=temperature,
            )
        except Exception:
            if choice != "auto":
                choice = "auto"
                continue
            raise

        names = [
            ((tc.get("function") or {}).get("name") or "")
            for tc in (result.tool_calls or [])
        ]
        logging.info(
            f"{_log_tag(track)} | TOOL round {step}/{max(1, max_steps)} | provider={provider} | "
            f"model={model_key or model} | "
            f"finish={getattr(result, 'finish_reason', '') or '?'} | "
            f"tool_calls={names or 'нет'} | "
            f"content_len={len((result.content or '').strip())} | "
            f"completion={getattr(result, 'completion_tokens', 0)} | "
            f"reasoning={getattr(result, 'reasoning_tokens', 0)} | budget_left={tool_budget}"
        )

        if not result.tool_calls:
            content = (result.content or "").strip()
            clean, text_calls = extract_text_tool_calls(content)
            if text_calls:
                if reset_cb is not None:
                    reset_cb()
                for name, args in text_calls:
                    await run_tool(name, args)
                if clean:
                    return clean
                content = ""
            if content:
                return content
            # Пустой content без tool-call: мысли съели бюджет или
            # провайдер не прислал текст. Просим итог отдельным вызовом.
            logging.warning(
                f"{_log_tag(track)} | TOOL empty content without tool calls; asking final answer"
            )
            return await ask_final()

        if reset_cb is not None:
            reset_cb()
        messages.append(
            result.assistant_message(
                include_reasoning=provider == "gateway"
            )
        )
        for tc in result.tool_calls:
            function = tc.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}")
            except Exception:
                args = {}
            output = await run_tool(function.get("name") or "", args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": str(output)[:6000],
                }
            )
        choice = "auto"

    # Шаги кончились: просим итог без новых вызовов инструментов.
    return await ask_final()


async def send_switch_button(turn: Turn, error_text: str) -> None:
    current = normalize_model_key(turn.model)
    info = MODEL_REGISTRY.get(current) or {}
    section = info.get("section", studio.FREE)
    rows: list[list[InlineKeyboardButton]] = []
    if turn.is_private:
        # Сначала альтернативы из этого же раздела, затем модель из соседнего.
        candidates: list[str] = []
        for key, spec in MODEL_REGISTRY.items():
            if key == current or spec.get("section") != section:
                continue
            candidates.append(key)
        other = studio.PAID if section == studio.FREE else studio.FREE
        cross: list[str] = []
        for key, spec in MODEL_REGISTRY.items():
            if key == current or spec.get("section") != other:
                continue
            if spec.get("provider") == "gateway":
                client = PROVIDER_CLIENTS.get("gateway")
                if client is None or not client.configured:
                    continue
            cross.append(key)
        defaults = [
            default_model_for_section(section),
            default_model_for_section(other),
        ]
        for bucket in (candidates, cross):
            for default in defaults:
                if default in bucket:
                    bucket.remove(default)
                    bucket.insert(0, default)
        chosen = (candidates[:2] + cross[:1])[:3]
        for key in chosen:
            code = MODEL_SHORT_BY_KEY.get(key)
            if not code:
                continue
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"Переключиться на {model_label(key)}",
                        callback_data=f"m:s:{code}",
                    )
                ]
            )
    keyboard = InlineKeyboardMarkup(inline_keyboard=rows) if rows else None
    text = (
        f"⚠️ Модель <b>{esc(model_label(current))}</b> сейчас недоступна.\n\n"
        f"<code>{esc(error_text[:300])}</code>"
    )
    if rows:
        text += "\n\nМожно переключиться кнопкой ниже."
    try:
        if turn.is_private:
            await turn.message.answer(text, reply_markup=keyboard)
        else:
            await turn.message.reply(text)
    except Exception:
        await send_text(turn, text)


def _is_transient(error: Exception) -> bool:
    """Временный сбой шлюза (сеть/перегрузка), а не отказ модели."""
    status = getattr(error, "status_code", None)
    if status is not None:
        try:
            code = int(status)
        except (TypeError, ValueError):
            code = 0
        if code in (408, 425, 429, 500, 502, 503, 504):
            return True
        if 400 <= code < 500:
            return False
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "сетевая ошибка",
            "connection",
            "timeout",
            "timed out",
            "temporarily",
            "unavailable",
            "try again",
        )
    )


def _is_model_not_found(error: Exception) -> bool:
    text = str(error).lower()
    return (
        "model_not_found" in text
        or "model not found" in text
        or "unknown model" in text
        or "model_not_allowed" in text
        or "not enabled for the api key" in text
        or getattr(error, "status_code", None) == 404
    )


def _is_image_rejected(error: Exception) -> bool:
    """Шлюз отверг именно вложение-картинку, а не модель и не запрос."""
    text = (str(error) + " " + str(getattr(error, "body", "") or "")).lower()
    if "model_not_allowed" in text or "unknown model" in text:
        return False
    if "image" in text or "photo" in text or "vision" in text:
        return True
    status = getattr(error, "status_code", None)
    try:
        code = int(status) if status is not None else 0
    except (TypeError, ValueError):
        code = 0
    return code in (400, 413, 415, 422) and "invalid_request" in text


async def run_ai(turn: Turn) -> None:
    started = time.perf_counter()
    model_key = normalize_model_key(turn.model)
    if model_key not in MODEL_REGISTRY:
        model_key = default_model_for_section(turn.section)
    turn.model = model_key
    info = MODEL_REGISTRY[model_key]
    provider = info["provider"]
    model_id = info["model"]
    section = info.get("section", turn.section)
    turn.section = section
    if info.get("kind") == "image":
        # В image-семействе обычный текст — это промпт, а не чат.
        await run_image_generation(turn, info)
        return
    user = turn.message.from_user
    user_id = user.id if user else None
    settings_active = turn.is_private and user_id is not None
    rich = bool(
        RICH_SUPPORTED and turn.rich_allowed and settings_active and user_rich(user_id)
    )
    streamer = RichStreamer(turn) if rich else None
    status = "ok"
    error_text = ""
    typing_task: asyncio.Task | None = None
    try:
        await safe_typing(turn.chat_id)
        typing_task = asyncio.create_task(keep_typing(turn.chat_id))
        await turn.status.show("🧠 Думаю…", force=True)
        length = user_length(user_id) if settings_active else "normal"
        has_tools = bool(info.get("tools", True))
        agent = settings_active and user_agent(user_id) and has_tools
        formatting = user_formatting(user_id) if settings_active else True
        # Тип задачи задаёт микро-инструкции и температуру: код и расчёты
        # должны быть строгими, творческие тексты — свободнее.
        task = classify_task(turn.user_text)
        messages = await build_chat_messages(
            turn.chat_id,
            model_key,
            system_prompt(
                info,
                rich=rich,
                length=length,
                agent=agent,
                formatting=formatting,
                custom_prompt=user_custom_prompt(user_id) if settings_active else "",
                task=task,
            ),
            turn.history_entry,
            turn.extra_entries,
        )
        if settings_active and user_id is not None:
            memory = await _memory_block(user_id)
            if memory:
                messages.insert(1, {"role": "system", "content": memory})
        messages = with_length_hint(messages, length)

        search_on = user_search_on(user_id) if settings_active else True
        turn.search_allowed = search_on
        tools = TOOLS if has_tools else None
        if tools is not None and settings_active:
            # Личный чат: модель может запомнить факт о пользователе.
            tools = list(tools) + [APP_REMEMBER_TOOL]
        if agent:
            # Агент сам решает, когда искать: поиск не должен быть выключен.
            search_on = True
            turn.search_allowed = True
        forced = (
            {"type": "function", "function": {"name": "web_search"}}
            if tools and search_on and has_search_verb(turn.user_text)
            else None
        )
        if agent:
            # В агентском режиме модель сама выбирает инструменты на каждом шаге.
            forced = None

        effort = (
            "high" if agent else (user_effort(user_id) if settings_active else "off")
        )
        max_steps = 8 if agent else 4
        max_tokens = (
            CHAT_MAX_TOKENS
            if provider == "groq"
            else LENGTH_TOKENS.get(length, LENGTH_TOKENS["normal"])
        )
        if agent:
            max_tokens = max(int(max_tokens or 0), 2000)

        async def executor(name, args):
            return await execute_tool(turn, name, args)

        attempt_args = dict(
            provider=provider,
            track=turn.track,
            effort=effort,
            model=model_id,
            model_key=model_key,
            on_delta=streamer.on_delta if streamer else None,
            reset_cb=streamer.reset if streamer else None,
            max_tokens=max_tokens,
            max_steps=max_steps,
            temperature=task_temperature(
                task, user_temperature(user_id) if settings_active else 0.7
            ),
        )

        try:
            answer = await run_tools(messages, tools, executor, forced, **attempt_args)
        except Exception as e:
            if _is_model_not_found(e):
                _model_blocked[model_key] = "модель недоступна в шлюзе"
            if streamer is not None:
                streamer.restart()
            if _is_transient(e) and not _is_model_not_found(e):
                # Сетевые сбои шлюза обычно кратковременные: два повтора с
                # паузой. Иначе пользователь зря видит «модель недоступна».
                for wait in (2.0, 5.0):
                    logging.warning(
                        f"model {model_key}: временный сбой ({e}); "
                        f"повтор через {wait:.0f}с"
                    )
                    await asyncio.sleep(wait)
                    try:
                        answer = await run_tools(
                            messages, tools, executor, forced, **attempt_args
                        )
                        break
                    except Exception as again:
                        e = again
                        if streamer is not None:
                            streamer.restart()
                else:
                    raise
            else:
                # Отказ модели: ровно один повтор, потом честный переход.
                logging.warning(f"model {model_key}: сбой ({e}); один повтор")
                answer = await run_tools(
                    messages, tools, executor, forced, **attempt_args
                )

        if turn.track is not None:
            turn.track.elapsed = time.perf_counter() - started
        footer = usage_footer(turn, rich, user_footer(user_id), user_id)
        raw_answer = answer or ""
        if answer:
            answer = clean_task_answer(
                strip_think_tags(strip_text_tool_calls(answer)), task
            )
            if not answer and raw_answer.strip():
                logging.warning(
                    f"[{turn.chat_id}] ответ обнулился после очистки | "
                    f"model={model_key} | raw_len={len(raw_answer)} | "
                    f"raw_tail={raw_answer[-200:]!r}"
                )
        if not answer:
            logging.warning(
                f"[{turn.chat_id}] пустой ответ модели | model={model_key} | "
                f"tools={turn.tools_used} | effort={effort} | "
                f"токенов={turn.track.total_tokens if turn.track else 0} | "
                f"search={turn.track.search_calls if turn.track else 0}"
            )
        note = silent_reasoning_note(
            streamer, effective_reasoning_effort(info, effort)
        )
        if answer and note:
            footer = note + ("\n\n" + footer if footer else "")
        if answer:
            await turn.status.show("🖋 Пишу…", force=True)
            if streamer is not None:
                await streamer.finish(answer, footer=footer)
            else:
                await send_text(turn, answer + footer)
            await add_to_history(turn.chat_id, "assistant", answer)
        elif turn.tools_used:
            # Инструмент сработал, но текста нет. Не отдаём пользователю
            # одни «Размышления» — добавляем короткий итог.
            fallback_text = (
                "Инструменты сработали, но модель не сформировала текстовый "
                "ответ. Попробуй повторить запрос или переформулировать его."
            )
            if streamer is not None:
                await streamer.finish(fallback_text, footer=footer)
            else:
                await send_text(turn, fallback_text + footer)
            await add_to_history(turn.chat_id, "assistant", fallback_text)
        else:
            fallback_text = "Не понял. Повтори, пожалуйста."
            if streamer is not None:
                await streamer.finish(fallback_text, footer=footer)
            else:
                await send_text(turn, fallback_text + footer)
            await add_to_history(turn.chat_id, "assistant", fallback_text)

        _stats[turn.chat_id] = _stats.get(turn.chat_id, 0) + 1
        logging.info(
            f"[{turn.chat_id}] AI готов | model={model_key} | section={section} | "
            f"rich={rich} | поиск={search_on} | длина={length} | "
            f"agent={agent} | effort={effort} | "
            f"токенов={turn.track.total_tokens if turn.track else 0}"
        )
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as e:
        status = "error"
        error_text = str(e)
        logging.exception("AI handling error")
        if provider == "groq":
            await send_text(turn, f"⚠️ Ошибка: <code>{esc(friendly_ai_error(e))}</code>")
        else:
            await send_switch_button(turn, friendly_ai_error(e))
    finally:
        if typing_task is not None:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
        await finish_track(
            turn.track,
            status=status,
            error=error_text,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model_key,
            tools=",".join(turn.tools_used),
        )
        if turn.track is not None:
            await pool_charge(
                user_id, section, model_key, turn.track.total_tokens
            )
        await turn.status.clear()

# ============================================================
# КОМАНДЫ
# ============================================================


def command_allowed(message: Message) -> bool:
    if is_private(message):
        user = message.from_user
        return user is not None and is_allowed_user(user.id)
    return is_whitelisted(message.chat.id)


async def reply_any(message: Message, text: str) -> None:
    try:
        if is_private(message):
            await message.answer(text)
        else:
            await message.reply(text)
    except Exception as e:
        logging.error(f"reply_any error: {e}")


@dp.business_connection()
async def on_business_connection(connection: BusinessConnection):
    """Запоминаем business-подключение: оно нужно для нативных чек-листов."""
    global _business_connection_id
    if connection.is_enabled:
        _business_connection_id = connection.id
        logging.info(f"Business connection enabled: {connection.id}")
    elif _business_connection_id == connection.id:
        _business_connection_id = None
        logging.info(f"Business connection disabled: {connection.id}")


@dp.message(CommandStart())
async def cmd_start(message: Message):
    if not command_allowed(message):
        return
    await reply_any(
        message,
        "🌿 <b>Мудрый Мох</b> на связи.\n\n"
        "Спроси что угодно — текстом, голосом или фото. "
        "В личке отвечаю на всё, а в группах — когда зовёшь <b>мох</b> "
        f"или <b>@{BOT_USERNAME or 'M0XAIBOT'}</b>.\n\n"
        "🧩 Модели и режимы — /models\n"
        "👤 Профиль и лимиты — /profile\n"
        "🧹 Сбросить контекст — /clear\n"
        "ℹ️ Подробнее — /info",
    )


@dp.message(Command("info"))
async def cmd_info(message: Message):
    if not command_allowed(message):
        return
    current = default_model_for_section(studio.FREE)
    if is_private(message) and message.from_user:
        current = selected_model(message.from_user.id)
    free_n = len(_section_keys(studio.FREE))
    paid_n = len(_section_keys(studio.PAID))
    agent_state = ""
    if is_private(message) and message.from_user:
        agent_state = " (включён)" if user_agent(message.from_user.id) else " (выключен)"
    await reply_any(
        message,
        "🌿 <b>Мудрый Мох</b> — ИИ-помощник прямо в Telegram.\n\n"
        f"<b>Модели:</b> {free_n + paid_n} "
        f"{plural_ru(free_n + paid_n, 'модель', 'модели', 'моделей')} — "
        f"🆓 free {free_n} и 💎 paid {paid_n}.\n"
        f"Сейчас выбрана: <b>{esc(model_label(current))}</b>.\n\n"
        "<b>Что умею</b>\n"
        "• Отвечаю текстом, понимаю голосовые и фото.\n"
        "• Рисую и редактирую картинки.\n"
        "• Ищу в интернете, когда нужны свежие данные.\n"
        "• В режиме агента сам планирую и вызываю инструменты "
        f"до 8 шагов{agent_state}.\n"
        "• Держу контекст диалога и умею его сбрасывать.\n\n"
        "<b>Режимы</b> (в /models)\n"
        "• Rich-статьи и форматирование ответов.\n"
        "• Размышления: не думать / думать / думать долго.\n"
        "• Длина ответа: кратко / обычно / подробно / максимально.\n"
        "• Поиск, агент, контекст и подпись — по желанию.\n\n"
        "<b>Лимиты в сутки</b>\n"
        f"• 🆓 Free — {fmt_int(studio.POOL_LIMITS[studio.FREE])} токенов\n"
        f"• 💎 Paid — {fmt_int(studio.POOL_LIMITS[studio.PAID])} токенов\n"
        "• Сброс в 00:00 МСК, владельцу — безлимит.\n\n"
        "<b>Команды</b>\n"
        "/models — модели и режимы\n"
        "/profile — профиль и статистика\n"
        "/clear — сбросить контекст\n"
        "/info — эта справка",
    )


@dp.message(Command("clear"))
async def cmd_clear(message: Message):
    if not command_allowed(message):
        return
    chat_id = message.chat.id
    await clear_chat_context(chat_id)
    await reply_any(message, "🧹 Контекст этого чата очищен. Начинаем с чистого листа!")
    logging.info(f"[{chat_id}] /clear")


# ---------------------------------------------------------------------------
# Мобильное приложение: вход по коду из бота + HTTP API
# ---------------------------------------------------------------------------

APP_PAIR_TTL = 600  # 10 минут на ввод кода
APP_MAX_IMAGE_CHARS = 12_000_000  # ~9 МБ картинки в base64
_app_pair_codes: dict[str, tuple[int, float, str]] = {}


def _app_pair_code(user_id: int, name: str = "") -> str:
    """Одноразовый код для входа в приложение (живёт 10 минут)."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    now = time.time()
    for code, item in list(_app_pair_codes.items()):
        if item[1] < now:
            _app_pair_codes.pop(code, None)
    code = "".join(secrets.choice(alphabet) for _ in range(8))
    _app_pair_codes[code] = (user_id, now + APP_PAIR_TTL, name[:64])
    return f"{code[:4]}-{code[4:]}"


@dp.message(Command("app"))
async def cmd_app(message: Message):
    if not command_allowed(message):
        return
    user = message.from_user
    if user is None or not is_allowed_user(user.id):
        await reply_any(message, "Приложение доступно только своим. Попроси доступ у владельца.")
        return
    code = _app_pair_code(user.id, (user.first_name or "").strip())
    await reply_any(
        message,
        "📱 <b>Приложение «Мудрый Мох»</b>\n\n"
        f"Код для входа: <code>{code}</code>\n"
        "Действует 10 минут. Введи его в приложении на экране входа.\n\n"
        "Код одноразовый: после входа он больше не нужен.\n"
        "Закрыть все входы сразу — команда /appreset.",
    )
    logging.info(f"[{user.id}] выдан код для приложения")


@dp.message(Command("appreset"))
async def cmd_appreset(message: Message):
    """Закрывает все входы в приложение: токены на всех устройствах."""
    if not command_allowed(message):
        return
    user = message.from_user
    if user is None:
        return
    removed = await storage.delete_user_tokens(user.id)
    tail = (
        f"Отозвано сессий: <b>{removed}</b>.\n"
        if removed
        else "Активных сессий не было.\n"
    )
    await reply_any(
        message,
        "<b>Все входы в приложение закрыты</b>\n\n"
        f"{tail}"
        "На каждом устройстве нужно войти заново: /app → новый код.\n\n"
        "Пригодится, если телефон потерян или кажется, что кто-то получил доступ.",
    )
    logging.info(f"[{user.id}] отозваны токены приложения: {removed}")


def _api_token_key(token: str) -> str:
    return f"app_token:{token}"


def _api_token_hash(token: str) -> str:
    """Хэш токена для таблицы сессий: сам токен в базе не хранится."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# Сайт держит токен в HttpOnly-cookie: JavaScript его не читает, поэтому
# XSS не может украсть вход. Приложение по-прежнему ходит с Bearer-токеном.
_SESSION_COOKIE = "mox_session"
_ALLOWED_ORIGIN_HOSTS = {
    "moxai.ru",
    "www.moxai.ru",
    "localhost",
    "127.0.0.1",
    "::1",
}


def _api_cookie_secure(request) -> bool:
    """Secure ставим всегда, кроме локальной отладки по http."""
    proto = (request.headers.get("X-Forwarded-Proto") or request.scheme or "").lower()
    host = (request.host or "").split(":")[0].lower()
    if proto == "https":
        return True
    return host not in ("localhost", "127.0.0.1", "::1")


def _api_session_cookie(request, token: str, *, clear: bool = False) -> str:
    parts = [
        f"{_SESSION_COOKIE}={token}",
        "Path=/",
        "HttpOnly",
        "SameSite=Lax",
    ]
    if _api_cookie_secure(request):
        parts.append("Secure")
    if clear:
        parts.extend(["Max-Age=0", "Expires=Thu, 01 Jan 1970 00:00:00 GMT"])
    return "; ".join(parts)


def _api_cookie_token(request) -> str:
    try:
        value = request.cookies.get(_SESSION_COOKIE) or ""
    except Exception:
        value = ""
    value = value.strip()
    return value if len(value) <= 128 else ""


def _api_origin_ok(request) -> bool:
    """CSRF-защита для cookie-запросов: свой Origin/Referer или localhost."""
    origin = (request.headers.get("Origin") or "").strip()
    if not origin:
        origin = (request.headers.get("Referer") or "").strip()
    if not origin:
        return False
    try:
        host = (urlsplit(origin).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    if host in _ALLOWED_ORIGIN_HOSTS:
        return True
    request_host = (request.host or "").split(":")[0].lower()
    return bool(request_host and host == request_host)


async def _api_cookie_guard(request, handler):
    """Не даём чужим сайтам дёргать API от имени cookie-сессии."""
    if (
        request.method in ("POST", "PUT", "PATCH", "DELETE")
        and _api_cookie_token(request)
        and not _api_origin_ok(request)
    ):
        return web.json_response({"error": "csrf"}, status=403)
    return await handler(request)


# aiohttp 3.14+ иначе считает функцию old-style middleware и вызывает её
# как (app, handler) — тогда падает каждый запрос, включая /health.
if web is not None:
    _api_cookie_guard = web.middleware(_api_cookie_guard)


async def _api_user(request) -> int | None:
    """Пользователь по Bearer-токену или HttpOnly-cookie сайта."""
    token = _api_bearer_token(request)
    if not token:
        return None
    digest = _api_token_hash(token)
    user_id = await storage.session_user(digest)
    if user_id:
        # Отмечаем активность не чаще раза в 5 минут, чтобы не писать
        # в базу на каждый запрос.
        now = time.monotonic()
        if now - _SESSION_TOUCH.get(digest, 0.0) > 300:
            _SESSION_TOUCH[digest] = now
            await storage.touch_session(digest)
        return user_id
    # Совместимость со старыми токенами, выданными до появления сессий.
    value = await storage.get_setting(_api_token_key(token))
    try:
        legacy = int(value) if value else 0
    except (TypeError, ValueError):
        return None
    return legacy or None


# ---------------------------------------------------------------------------
# Защита публичного API: один запрос за раз, минимальный интервал и лимит
# попыток привязки. Всё живёт в памяти процесса: при рестарте счётчики
# обнуляются, и это нормально — они нужны только от залипания и перебора.
# ---------------------------------------------------------------------------
_APP_BUSY: set[tuple[int, str]] = set()
_APP_LAST_START: dict[tuple[int, str], float] = {}
_APP_MIN_INTERVAL = 1.0  # секунд между запусками запросов одного вида
_SESSION_TOUCH: dict[str, float] = {}

_APP_PAIR_HITS: dict[str, list[float]] = {}
_APP_PAIR_WINDOW = 600.0  # окно, секунд
_APP_PAIR_PER_IP = 30
_APP_PAIR_TOTAL = 300


def _api_client_ip(request) -> str:
    """Реальный IP клиента: PHP-прокси передаёт его в X-Forwarded-For."""
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first[:64]
    return (request.remote or "?")[:64]


def _api_rate_slot(user_id: int, kind: str) -> str:
    """Занять слот запроса. Пустая строка — можно, иначе причина отказа."""
    key = (int(user_id), kind)
    now = time.monotonic()
    if key in _APP_BUSY:
        return "busy"
    last = _APP_LAST_START.get(key)
    if last is not None and now - last < _APP_MIN_INTERVAL:
        return "fast"
    _APP_BUSY.add(key)
    _APP_LAST_START[key] = now
    if len(_APP_LAST_START) > 4096:
        cutoff = now - 3600
        for old_key in [k for k, t in _APP_LAST_START.items() if t < cutoff]:
            _APP_LAST_START.pop(old_key, None)
    return ""


def _api_rate_release(user_id: int, kind: str) -> None:
    _APP_BUSY.discard((int(user_id), kind))


def _api_rate_response(reason: str):
    if reason == "busy":
        text = "Предыдущий ответ ещё готовится. Дождитесь его окончания."
    else:
        text = "Слишком часто. Подождите пару секунд и повторите."
    return web.json_response(
        {"error": text},
        status=429,
        headers={"Retry-After": "2"},
    )


def _api_pair_allowed(request) -> bool:
    """Не больше N попыток привязки за окно: защита от перебора кодов."""
    now = time.monotonic()
    ip = _api_client_ip(request)
    hits = [t for t in _APP_PAIR_HITS.get(ip, []) if now - t < _APP_PAIR_WINDOW]
    total = 0
    for times in _APP_PAIR_HITS.values():
        total += sum(1 for t in times if now - t < _APP_PAIR_WINDOW)
    if len(hits) >= _APP_PAIR_PER_IP or total >= _APP_PAIR_TOTAL:
        if hits:
            _APP_PAIR_HITS[ip] = hits
        return False
    hits.append(now)
    _APP_PAIR_HITS[ip] = hits
    if len(_APP_PAIR_HITS) > 2048:
        for old_ip in [
            k for k, v in _APP_PAIR_HITS.items() if not v or now - v[-1] >= _APP_PAIR_WINDOW
        ]:
            _APP_PAIR_HITS.pop(old_ip, None)
    return True


_COEF_PREFIX_RE = re.compile(r"^\s*×\s*[\d.,]+\s*·\s*")


def _api_clean_label(label: str) -> str:
    """Убирает «×2 · » из названия: коэффициент показываем отдельно."""
    raw = str(label or "")
    return _COEF_PREFIX_RE.sub("", raw).strip() or raw


def _api_models_payload() -> list[dict]:
    items: list[dict] = []
    for key, spec in MODEL_REGISTRY.items():
        if spec.get("kind") != "text" or spec.get("unavailable"):
            continue
        items.append(
            {
                "id": key,
                "label": _api_clean_label(spec.get("label") or key),
                "provider": spec.get("provider") or "",
                "provider_label": spec.get("provider_label")
                or PROVIDER_NAMES.get(spec.get("provider") or "", ""),
                "family": spec.get("family") or "",
                "section": spec.get("section") or "",
                "reasoning": bool(spec.get("reasoning")),
                "reasoning_locked": bool(spec.get("reasoning_locked")),
                "vision": bool(spec.get("vision")),
                "tools": bool(spec.get("tools", True)),
                "coefficient": float(spec.get("coefficient") or 1.0),
                "price": spec.get("price") or "",
            }
        )
    items.sort(key=lambda m: (m["provider_label"], m["label"]))
    return items


def _api_image_models_payload() -> list[dict]:
    """Модели, которые рисуют или редактируют фото."""
    items: list[dict] = []
    for key, spec in MODEL_REGISTRY.items():
        if spec.get("kind") != "image" or spec.get("unavailable"):
            continue
        items.append(
            {
                "id": key,
                "label": _api_clean_label(spec.get("label") or key),
                "provider": spec.get("provider") or "",
                "provider_label": spec.get("provider_label")
                or PROVIDER_NAMES.get(spec.get("provider") or "", ""),
                "section": spec.get("section") or "",
                "edits": bool(spec.get("edits")),
                "coefficient": float(spec.get("coefficient") or 1.0),
                "price": spec.get("price") or "",
            }
        )
    items.sort(key=lambda m: (m["provider_label"], m["label"]))
    return items


async def _api_pair(request):
    """POST /api/auth/pair {code} -> {token, user_id}."""
    if not _api_pair_allowed(request):
        return web.json_response(
            {"error": "Слишком много попыток. Подождите несколько минут."},
            status=429,
            headers={"Retry-After": "600"},
        )
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    raw = str(data.get("code") or "").upper().replace("-", "").replace(" ", "")
    item = _app_pair_codes.get(raw)
    if item is None:
        return web.json_response(
            {"error": "Код неверный или истёк. Новый код — в боте t.me/m0xAIbot"},
            status=401,
        )
    user_id, expires, name = item
    if expires < time.time():
        _app_pair_codes.pop(raw, None)
        return web.json_response(
            {"error": "Код истёк. Новый код — в боте t.me/m0xAIbot"},
            status=401,
        )
    if not is_allowed_user(user_id):
        return web.json_response({"error": "Нет доступа"}, status=403)
    _app_pair_codes.pop(raw, None)
    token = secrets.token_urlsafe(32)
    session_id = secrets.token_hex(8)
    device = str(data.get("device") or "").strip()[:120]
    platform = str(data.get("platform") or "").strip()[:40]
    await storage.create_session(
        user_id,
        session_id,
        _api_token_hash(token),
        device=device,
        platform=platform,
        ip=_api_client_ip(request),
    )
    logging.info(
        f"[{user_id}] вход в приложение по коду: {device or 'без имени'}"
    )
    return web.json_response(
        {
            "token": token,
            "user_id": user_id,
            "name": name,
            "session_id": session_id,
        },
        headers={"Set-Cookie": _api_session_cookie(request, token)},
    )


async def _api_me(request):
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    return web.json_response(
        {
            "user_id": user_id,
            "allowed": is_allowed_user(user_id),
        }
    )


def _api_bearer_token(request) -> str:
    """Токен из Bearer-заголовка, а для сайта — из HttpOnly-cookie."""
    header = request.headers.get("Authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
        if token and len(token) <= 128:
            return token
    return _api_cookie_token(request)


async def _api_auth_cookie(request):
    """POST /api/auth/cookie — обменять старый Bearer-токен на cookie.

    Нужен один раз при обновлении сайта: у пользователей в localStorage
    ещё лежит старый токен. После обмена токен из localStorage удаляется.
    """
    token = _api_bearer_token(request)
    if not token:
        return web.json_response({"error": "unauthorized"}, status=401)
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    return web.json_response(
        {"ok": True},
        headers={"Set-Cookie": _api_session_cookie(request, token)},
    )


async def _api_logout(request):
    """POST /api/auth/logout — отзывает только текущий токен.

    Клиент вызывает это перед очисткой локальных данных. Даже если токен
    успели скопировать, после выхода он уже недействителен.
    """
    token = _api_bearer_token(request)
    if token:
        await storage.revoke_token(_api_token_hash(token))
        await storage.delete_setting(_api_token_key(token))
    return web.json_response(
        {"ok": True},
        headers={"Set-Cookie": _api_session_cookie(request, "", clear=True)},
    )


async def _api_logout_all(request):
    """POST /api/auth/logout-all — закрывает вход на всех устройствах."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    removed = await storage.delete_user_tokens(user_id)
    logging.info(f"[{user_id}] выход со всех устройств: {removed}")
    return web.json_response({"ok": True, "removed": removed})


async def _api_sessions(request):
    """GET /api/sessions — активные входы: устройство, IP, когда последний раз."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    current = _api_token_hash(_api_bearer_token(request))
    items = await storage.list_sessions(user_id, current)
    return web.json_response({"sessions": items})


async def _api_session_delete(request):
    """DELETE /api/sessions/{id} — завершить один вход."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    session_id = str(request.match_info.get("id") or "").strip()
    if not session_id or len(session_id) > 64:
        return web.json_response({"error": "not found"}, status=404)
    revoked = await storage.revoke_session(user_id, session_id)
    return web.json_response({"ok": True, "revoked": revoked})


async def _api_memories(request):
    """GET /api/memories — что бот помнит о пользователе."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    items = await storage.list_memories(user_id, 100)
    return web.json_response({"memories": items})


async def _api_memory_add(request):
    """POST /api/memories {text} — добавить факт вручную."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    text = str(data.get("text") or "").strip()
    if len(text) < 4:
        return web.json_response({"error": "Слишком короткий факт"}, status=400)
    saved = await storage.add_memory(user_id, text, source="manual")
    if saved is None:
        return web.json_response({"error": "Не удалось сохранить"}, status=400)
    return web.json_response({"ok": True, "memory": saved})


async def _api_memory_delete(request):
    """DELETE /api/memories/{id} — забыть один факт."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    memory_id = str(request.match_info.get("id") or "").strip()
    if not memory_id or len(memory_id) > 64:
        return web.json_response({"error": "not found"}, status=404)
    removed = await storage.delete_memory(user_id, memory_id)
    return web.json_response({"ok": True, "removed": removed})


async def _api_memories_clear(request):
    """DELETE /api/memories — очистить всю память."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    removed = await storage.clear_memories(user_id)
    return web.json_response({"ok": True, "removed": removed})


def _format_model_key() -> str:
    """Быстрая текстовая модель для переоформления ответа."""
    preferred = default_model_for_section(studio.FREE)
    spec = MODEL_REGISTRY.get(preferred) or {}
    if spec.get("kind") == "text" and _provider_ready(spec.get("provider")):
        return preferred
    for key, info in MODEL_REGISTRY.items():
        if (
            info.get("kind") == "text"
            and not info.get("unavailable")
            and _provider_ready(info.get("provider"))
        ):
            return key
    return ""


async def _api_format(request):
    """POST /api/format {text} -> {text} — улучшить оформление ответа.

    Смысл не меняется: модель переписывает только структуру в чистый
    Markdown. Если модель недоступна, возвращаем локально очищенный текст.
    """
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if not is_allowed_user(user_id):
        return web.json_response({"error": "Нет доступа"}, status=403)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    text = str(data.get("text") or "").strip()
    if not text:
        return web.json_response({"error": "Пустой текст"}, status=400)
    if len(text) > 20000:
        text = text[:20000]
    cleaned = clean_answer_format(text)
    if len(cleaned) < 20:
        return web.json_response({"ok": True, "text": cleaned, "model": ""})

    deny = _api_rate_slot(user_id, "chat")
    if deny:
        return _api_rate_response(deny)
    model_key = _format_model_key()
    if not model_key:
        return web.json_response({"ok": True, "text": cleaned, "model": ""})
    spec = MODEL_REGISTRY[model_key]
    improved = ""
    try:
        result = await call_model(
            spec["provider"],
            [
                {"role": "system", "content": IMPROVE_FORMAT_PROMPT},
                {"role": "user", "content": cleaned},
            ],
            effort="off",
            max_tokens=min(4000, max(600, len(cleaned) // 2 + 400)),
            model_key=model_key,
            model=spec.get("model"),
            temperature=0.1,
        )
        improved = clean_answer_format(result.content or "")
    except Exception as e:
        logging.warning(
            f"[{user_id}] format failed: {type(e).__name__}: {e}"
        )
    finally:
        _api_rate_release(user_id, "chat")
    if not improved:
        return web.json_response({"ok": True, "text": cleaned, "model": ""})
    return web.json_response({"ok": True, "text": improved, "model": model_key})


async def _api_models(request):
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    return web.json_response(
        {
            "models": _api_models_payload(),
            "image_models": _api_image_models_payload(),
            "default": default_model_for_section(studio.PAID),
            "current": selected_model(user_id),
            "section": user_section(user_id),
        }
    )


def _api_settings_payload(user_id: int) -> dict:
    """Настройки, которые приложение и бот держат общими."""
    settings = user_settings(user_id)
    section = user_section(user_id)
    return {
        "model": selected_model(user_id),
        "section": section,
        "length": user_length(user_id),
        "effort": user_effort(user_id),
        "search": user_search_on(user_id),
        "agent": user_agent(user_id),
        "rich": user_rich(user_id),
        "footer": footer_parts(user_id),
        # Пустая строка значит «пользователь ещё не настраивал подпись»:
        # приложение в этом случае оставляет свои значения по умолчанию.
        "footer_saved": bool((settings.get("footer_parts") or "").strip()),
        "context": user_context(user_id),
        "temperature": user_temperature(user_id),
        "custom_prompt": user_custom_prompt(user_id),
        "vision_mode": user_vision_mode(user_id),
        "vision_model": user_vision_model(user_id),
        "vision_models": [
            {"id": key, "label": label}
            for key, label in VISION_MODEL_LABELS.items()
            if section == studio.PAID or key not in VISION_TOKENWAVE_MODELS
        ],
    }


async def _api_settings(request):
    """GET /api/settings — общие настройки пользователя."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    return web.json_response(_api_settings_payload(user_id))


async def _api_settings_save(request):
    """POST /api/settings — приложение меняет настройки вместе с ботом."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "bad json"}, status=400)

    model = str(data.get("model") or "").strip()
    if model:
        await set_model_for_user(user_id, model)

    length = str(data.get("length") or "").strip().lower()
    if length in LENGTH_ORDER:
        await save_toggle(user_id, "length", length)

    effort = str(data.get("effort") or "").strip().lower()
    if effort in EFFORT_ORDER:
        await save_toggle(user_id, "deepthink", effort)

    if "search" in data:
        await save_toggle(
            user_id, "search", "on" if data.get("search") else "off"
        )
    if "agent" in data:
        await save_toggle(user_id, "agent", bool(data.get("agent")))
    if "rich" in data:
        await save_toggle(user_id, "rich", bool(data.get("rich")))

    if "temperature" in data:
        try:
            temperature = float(data.get("temperature"))
        except (TypeError, ValueError):
            temperature = 0.7
        temperature = max(0.0, min(2.0, temperature))
        await save_toggle(user_id, "temperature", temperature)

    if "custom_prompt" in data:
        custom_prompt = str(data.get("custom_prompt") or "").strip()[:4000]
        await save_toggle(user_id, "custom_prompt", custom_prompt)

    vision_mode = str(data.get("vision_mode") or "").strip().lower()
    if vision_mode in VISION_MODES:
        await save_toggle(user_id, "vision_mode", vision_mode)

    vision_model = str(data.get("vision_model") or "").strip()
    if vision_model in VISION_MODEL_LABELS:
        await save_toggle(user_id, "vision_model", vision_model)

    if "context" in data:
        await save_toggle(user_id, "context", bool(data.get("context")))

    footer = data.get("footer")
    if isinstance(footer, dict):
        # Приложение знает не все пункты бота (голос, действие), поэтому
        # меняем только присланные и сохраняем остальные как были.
        parts = footer_parts(user_id)
        for key in parts:
            if key in footer:
                parts[key] = bool(footer[key])
        await save_footer_parts(user_id, parts)

    return web.json_response(_api_settings_payload(user_id))


def _sync_since(value) -> datetime | None:
    """Разбирает курсор синхронизации (ISO-время)."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


async def _api_sync(request):
    """POST /api/sync — обмен чатами и сообщениями между устройствами."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if not is_allowed_user(user_id):
        return web.json_response({"error": "Нет доступа"}, status=403)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "bad json"}, status=400)

    conversations = data.get("conversations")
    deleted = data.get("deleted")
    try:
        if isinstance(conversations, list):
            await storage.app_sync_push(
                user_id,
                conversations[:500],
                deleted if isinstance(deleted, list) else None,
            )
        elif isinstance(deleted, list):
            await storage.app_sync_push(user_id, [], deleted)
    except Exception:
        # Не подтверждаем сохранение: клиент оставит syncedAt пустым
        # и повторит отправку, иначе сообщения потеряются.
        logging.exception("app sync push failed")
        return web.json_response({"error": "sync failed"}, status=500)

    try:
        result = await storage.app_sync_pull(
            user_id, _sync_since(data.get("since"))
        )
    except Exception:
        logging.exception("app sync pull failed")
        return web.json_response({"error": "sync failed"}, status=500)
    return web.json_response(result)


APP_ATTACHMENT_MAX_BYTES = 8 * 1024 * 1024


async def _api_attachment_upload(request):
    """POST /api/attachments — сохраняет фото и возвращает стабильный id."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "bad json"}, status=400)
    raw = str(data.get("data") or "")
    if not raw.startswith("data:image/") or len(raw) > APP_MAX_IMAGE_CHARS:
        return web.json_response({"error": "Нужно изображение"}, status=400)
    payload, mime = _app_image_bytes(raw)
    if not payload:
        return web.json_response({"error": "Пустое изображение"}, status=400)
    if len(payload) > APP_ATTACHMENT_MAX_BYTES:
        return web.json_response(
            {"error": "Фото больше 8 МБ — выбери другое."}, status=413
        )
    if not mime.startswith("image/"):
        mime = "image/jpeg"
    att_id = "a" + secrets.token_hex(16)
    ok = await storage.save_attachment(user_id, att_id, payload, mime)
    if not ok:
        return web.json_response({"error": "Не удалось сохранить фото"}, status=500)
    return web.json_response({"id": att_id, "mime": mime, "size": len(payload)})


async def _api_attachment_get(request):
    """GET /api/attachments/{id} — фото доступно только владельцу."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    att_id = str(request.match_info.get("id") or "").strip()
    if not att_id or len(att_id) > 128:
        return web.json_response({"error": "not found"}, status=404)
    item = await storage.get_attachment(user_id, att_id)
    if item is None:
        return web.json_response({"error": "not found"}, status=404)
    return web.Response(
        body=item["data"],
        content_type=item.get("mime") or "image/jpeg",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


def _api_parse_day(raw: str | None) -> date | None:
    try:
        return datetime.strptime(str(raw or ""), "%Y-%m-%d").date()
    except Exception:
        return None


def _api_stats_bounds(
    period: str, day_raw: str | None
) -> tuple[str, date | None, date, date, date]:
    """Границы периода и окно графика (дни по Москве)."""
    today = datetime.now(MSK).date()
    selected = _api_parse_day(day_raw) or today
    period = str(period or "week").strip().lower()
    if period == "day":
        start_day: date | None = selected
        end_day = selected
        series_start = selected - timedelta(days=6)
    elif period == "month":
        start_day = today - timedelta(days=29)
        end_day = today
        series_start = start_day
    elif period == "all":
        start_day = None
        end_day = today
        series_start = today - timedelta(days=29)
    else:
        period = "week"
        start_day = today - timedelta(days=6)
        end_day = today
        series_start = start_day
    return period, start_day, end_day, series_start, end_day


async def _api_stats(request):
    """GET /api/stats?period=day|week|month|all&day=YYYY-MM-DD.

    Считает реальные запросы пользователя и в боте, и в приложении:
    токены, чаты, модели, динамику и график по дням.
    """
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)

    period, start_day, end_day, series_start, series_end = _api_stats_bounds(
        str(request.query.get("period") or "week"),
        request.query.get("day"),
    )
    start_dt = (
        datetime.combine(start_day, datetime.min.time(), MSK)
        if start_day is not None
        else None
    )
    end_dt = datetime.combine(
        end_day + timedelta(days=1), datetime.min.time(), MSK
    )
    data = await storage.user_stats(
        user_id,
        start_dt,
        end_dt,
        series_start=series_start,
        series_end=series_end,
    )

    prev_tokens = 0
    delta_pct: float | None = None
    if period != "all" and start_day is not None:
        length = (end_day - start_day).days + 1
        prev_end = start_day - timedelta(days=1)
        prev_start = prev_end - timedelta(days=length - 1)
        prev = await storage.user_stats(
            user_id,
            datetime.combine(prev_start, datetime.min.time(), MSK),
            datetime.combine(prev_end + timedelta(days=1), datetime.min.time(), MSK),
            series_start=prev_start,
            series_end=prev_end,
        )
        prev_tokens = int(prev.get("tokens") or 0)
        tokens = int(data.get("tokens") or 0)
        if prev_tokens > 0:
            delta_pct = round((tokens - prev_tokens) * 100.0 / prev_tokens, 1)
        elif tokens > 0:
            delta_pct = 100.0

    if period == "all":
        first_day = data.get("first_day")
        days = 1
        if first_day:
            try:
                days = max(1, (end_day - date.fromisoformat(first_day)).days + 1)
            except ValueError:
                days = 1
    else:
        days = max(1, (end_day - (start_day or end_day)).days + 1)
    avg_per_day = int(round(int(data.get("tokens") or 0) / days))

    models: list[dict] = []
    free_tokens = 0
    paid_tokens = 0
    other_tokens = 0
    for row in data.get("models") or []:
        raw = str(row.get("model") or "")
        key = normalize_model_key(raw)
        spec = MODEL_REGISTRY.get(key) or {}
        section = str(spec.get("section") or "")
        tokens = int(row.get("tokens") or 0)
        if section == studio.FREE:
            free_tokens += tokens
        elif section == studio.PAID:
            paid_tokens += tokens
        else:
            other_tokens += tokens
        models.append(
            {
                "id": key,
                "label": _api_clean_label(spec.get("label") or raw),
                "section": section,
                "calls": int(row.get("calls") or 0),
                "tokens": tokens,
            }
        )
    # Старые вызовы могли не иметь связи с запросом — тогда берём пулы.
    if not models:
        free_tokens = int(data.get("free_tokens") or 0)
        paid_tokens = int(data.get("paid_tokens") or 0)

    return web.json_response(
        {
            "period": period,
            "from": start_day.isoformat() if start_day else "",
            "to": end_day.isoformat(),
            "tokens": int(data.get("tokens") or 0),
            "requests": int(data.get("requests") or 0),
            "chats": int(data.get("chats") or 0),
            "calls": int(data.get("calls") or 0),
            "errors": int(data.get("errors") or 0),
            "avg_per_day": avg_per_day,
            "prev_tokens": prev_tokens,
            "delta_pct": delta_pct,
            "free_tokens": free_tokens,
            "paid_tokens": paid_tokens,
            "other_tokens": other_tokens,
            "models": models,
            "series": [
                {
                    "day": str(point.get("day") or ""),
                    "tokens": int(point.get("tokens") or 0),
                    "requests": int(point.get("requests") or 0),
                }
                for point in data.get("series") or []
            ],
        }
    )


APP_LOOK_IMAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "look_at_image",
        "description": (
            "Посмотреть ранее отправленное фото ещё раз и ответить на конкретный "
            "вопрос: мелкий текст, надписи, детали, цвета, расположение элементов. "
            "Вызывай, если пользователь спрашивает о деталях фото, которых нет "
            "в сохранённом описании."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "attachment_id": {
                    "type": "string",
                    "description": "id фото из пометки в сообщении пользователя",
                },
                "question": {
                    "type": "string",
                    "description": "Что именно нужно рассмотреть или прочитать",
                },
            },
            "required": ["attachment_id"],
        },
    },
}


def _app_photo_note(ids: list) -> str:
    """Пометка для модели: какие фото из истории можно посмотреть инструментом."""
    clean = [str(x).strip()[:128] for x in (ids or []) if str(x).strip()][:8]
    if not clean:
        return ""
    return (
        "[К сообщению приложены фото. Их можно посмотреть инструментом "
        f"look_at_image, attachment_id: {', '.join(clean)}]"
    )


APP_REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "remember",
        "description": (
            "Запомнить устойчивый факт о пользователе, чтобы вспомнить его в "
            "следующих чатах: имя, город, профессия, важные предпочтения и "
            "постоянные обстоятельства. Не запоминай разовые просьбы, пароли, "
            "номера карт и другие секреты."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Короткий факт от третьего лица, например: «Живёт в Казани»",
                },
            },
            "required": ["text"],
        },
    },
}


def estimate_tokens(text: str) -> int:
    """Грубая оценка токенов: для русского текста ~3 символа на токен."""
    return max(1, (len(str(text or "")) + 2) // 3)


def context_char_budget(spec: dict, length: str = "normal") -> int:
    """Сколько символов истории влезает в окно модели с запасом на ответ."""
    ctx_tokens = int(spec.get("context") or 32768)
    max_out = int(LENGTH_TOKENS.get(length) or 4000)
    # Оставляем место системному промпту, памяти и ответу модели.
    reserve = min(max_out, 16000) + 2500
    usable = max(6000, ctx_tokens - reserve)
    return min(180_000, max(12_000, usable * 3))


# Приветствия и подтверждения не несут смысла в сжатой истории — их
# выкидываем, чтобы бюджет уходил на факты и решения.
_SUMMARY_FILLER_RE = re.compile(
    r"^(?:привет|здравствуй(?:те)?|хай|добрый (?:день|вечер)|доброе утро|"
    r"спасибо|спс|благодарю|ок|окей|хорошо|понял|понятно|ясно|"
    r"да|нет|угу|ага|конечно)[!.… ]*$",
    re.IGNORECASE,
)
# Приветствие с дежурным вопросом тоже не несёт смысла для истории.
_SUMMARY_GREETING_RE = re.compile(
    r"^(?:привет|здравствуй(?:те)?|хай|добрый (?:день|вечер)|доброе утро)"
    r"[!.…,]?\s*(?:чем (?:могу )?помочь|как дела|рад[а]? "
    r"(?:помочь|приветствовать))?[?.!… ]*$",
    re.IGNORECASE,
)
_SUMMARY_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def _summary_line(item: dict) -> str:
    """Одна строка сжатой истории: роль и самое важное из реплики."""
    text = " ".join(str(item.get("content") or item.get("text") or "").split())
    if not text:
        return ""
    role = "Пользователь" if item.get("role") == "user" else "Ассистент"
    if role == "Пользователь":
        # Вопросы и факты пользователя важны целиком — даём больше места.
        text = text[:300]
    else:
        # От ответа нужна суть, а не весь текст: первое предложение, при
        # коротком — начало второго.
        sentences = _SUMMARY_SENTENCE_RE.split(text)
        text = (sentences[0] or "")[:240]
        if len(sentences) > 1 and len(text) < 120:
            text = f"{text} {sentences[1][:120]}".strip()
    return f"{role}: {text}"


def _extractive_summary(
    dropped: list[dict],
    previous: str = "",
    limit: int = 6000,
) -> str:
    """Сжимает старые сообщения без вызова модели.

    Резюме прошлых проходов уже сжато — оно сохраняется всегда, иначе при
    каждом переполнении терялось бы начало разговора. Новые реплики
    добавляются после него, дубли и «привет/спасибо» отбрасываются.
    """
    seen: set[str] = set()
    prev_lines: list[str] = []
    for line in str(previous or "").splitlines():
        clean = " ".join(line.split())
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        prev_lines.append(clean)

    new_lines: list[str] = []
    for item in dropped:
        line = _summary_line(item)
        if not line:
            continue
        body = line.split(": ", 1)[-1]
        if _SUMMARY_FILLER_RE.match(body) or _SUMMARY_GREETING_RE.match(body):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        new_lines.append(line)

    # Прошлое резюме не должно съесть весь бюджет: держим его в пределах
    # половины лимита, обрезая самое старое.
    prev_text = "\n".join(prev_lines)
    half = max(500, limit // 2)
    if len(prev_text) > half:
        prev_text = "…\n" + prev_text[-half:]
        prev_lines = prev_text.splitlines()

    budget = limit - (len(prev_text) + (1 if prev_text else 0))
    kept: list[str] = []
    for line in reversed(new_lines):
        if len(line) + 1 > budget:
            break
        kept.append(line)
        budget -= len(line) + 1
    kept.reverse()
    if len(kept) < len(new_lines):
        if kept:
            kept[0] = "… " + kept[0]
        else:
            kept = ["… (часть старых сообщений опущена)"]

    lines = prev_lines + kept
    merged = "\n".join(line for line in lines if line)
    return merged[:limit].strip()


def _app_history_item(item: dict) -> dict | None:
    """Приводит сообщение из клиента или базы к единому виду."""
    if not isinstance(item, dict):
        return None
    role = str(item.get("role") or "").strip()
    text = str(item.get("content") or item.get("text") or "").strip()
    if role not in ("user", "assistant") or not text:
        return None
    out = {
        "role": role,
        "content": text[:20000],
        "id": str(item.get("id") or "")[:128],
        "created": str(item.get("created") or item.get("createdAt") or "")[:40],
    }
    ids = item.get("image_ids") or item.get("imageIds")
    if isinstance(ids, list):
        out["image_ids"] = [str(x)[:128] for x in ids if str(x).strip()][:8]
    return out


def _merge_app_history(stored: list[dict], client: list[dict]) -> list[dict]:
    """Серверная история — база, клиентская — свежие правки поверх неё.

    Клиент присылает только последние сообщения (у него есть лимит), поэтому
    старые реплики берём с сервера: так контекст не обрывается после
    переустановки приложения или открытия чата на другом устройстве.
    """
    merged: list[dict] = []
    index: dict[str, int] = {}
    for source in (stored, client):
        for raw in source or []:
            item = _app_history_item(raw)
            if item is None:
                continue
            key = item["id"]
            if key and key in index:
                # Клиентская версия важнее: в ней может быть карточка фото.
                merged[index[key]] = item
                continue
            if key:
                index[key] = len(merged)
            merged.append(item)
    return merged


async def _memory_block(user_id: int) -> str:
    """Блок «что я помню» для системного промпта."""
    try:
        items = await storage.list_memories(user_id, 40)
    except Exception:
        return ""
    lines = [f"- {str(item.get('text') or '').strip()}" for item in items]
    lines = [line for line in lines if len(line) > 2]
    if not lines:
        return ""
    return (
        "Что я помню о пользователе (используй естественно, не перечисляй без "
        "просьбы и не выдумывай лишнего):\n" + "\n".join(lines)
    )


_MEMORY_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)\bзапомни(?:,)?\s+что\s+(.+)"), ""),
    (re.compile(r"(?i)\bменя зовут\s+([A-Za-zА-Яа-яЁё\- ]{2,40})"), "Имя: "),
    (re.compile(r"(?i)\bя живу в\s+([A-Za-zА-Яа-яЁё\- ]{2,40})"), "Живёт в "),
    (re.compile(r"(?i)\bмой город\s*[-—:]?\s*([A-Za-zА-Яа-яЁё\- ]{2,40})"), "Город: "),
    (re.compile(r"(?i)\bя из\s+([A-Za-zА-Яа-яЁё\- ]{2,40})"), "Из "),
    (re.compile(r"(?i)\bя работаю\s+(.+)"), "Работает: "),
    (re.compile(r"(?i)\bмоя профессия\s*[-—:]?\s*(.+)"), "Профессия: "),
    (re.compile(r"(?i)\bмне\s+(\d{1,3})\s+(?:год|года|лет)"), "Возраст: "),
    (re.compile(r"(?i)\bя люблю\s+(.+)"), "Любит "),
]


def _extract_memories(text: str) -> list[str]:
    """Достаёт из фразы пользователя устойчивые факты для долгой памяти."""
    raw = " ".join(str(text or "").split())
    if not raw or len(raw) > 600:
        return []
    found: list[str] = []
    for pattern, prefix in _MEMORY_PATTERNS:
        match = pattern.search(raw)
        if not match:
            continue
        value = (match.group(1) or "").strip(" .,!?;:—-")
        if prefix == "":
            # «запомни, что …» — берём фразу как есть.
            value = value[:300]
        else:
            value = (prefix + value[:120]).strip()
        value = value[:300]
        if len(value) >= 5 and value not in found:
            found.append(value)
    return found[:4]


async def _remember_from_text(user_id: int, text: str) -> None:
    for fact in _extract_memories(text):
        try:
            await storage.add_memory(user_id, fact, source="auto")
        except Exception:
            logging.warning("auto memory failed")


async def _app_context(
    user_id: int,
    conversation_id: str,
    spec: dict,
    history: list[dict],
    length: str,
    *,
    agent: bool = False,
    custom_prompt: str = "",
    allow_look: bool = False,
    task: str = "",
) -> list[dict]:
    """Собирает контекст приложения/сайта с бюджетом и rolling summary."""
    stored: list[dict] = []
    if conversation_id:
        try:
            stored = await storage.app_messages_for(user_id, conversation_id, 600)
        except Exception:
            stored = []
    merged = _merge_app_history(stored, history)

    summary_text = ""
    if conversation_id:
        try:
            summary = await storage.get_summary(user_id, conversation_id)
            summary_text = str(summary.get("summary") or "")
        except Exception:
            summary_text = ""

    budget = context_char_budget(spec, length)
    cleaned: list[dict] = []
    for item in merged:
        text = item["content"]
        if allow_look:
            note = _app_photo_note(item.get("image_ids") or [])
            if note:
                text = f"{text}\n\n{note}"
        cleaned.append({"role": item["role"], "content": text})

    dropped: list[dict] = []
    total = sum(len(m["content"]) for m in cleaned)
    while len(cleaned) > 1 and total > budget:
        removed = cleaned.pop(0)
        total -= len(removed["content"])
        dropped.append(removed)

    if dropped and conversation_id:
        summary_text = _extractive_summary(dropped, summary_text)
        try:
            await storage.save_summary(
                user_id,
                conversation_id,
                summary_text,
                upto=str(merged[-len(cleaned) - 1].get("id") or "")
                if len(merged) > len(cleaned)
                else "",
            )
        except Exception:
            logging.warning("save summary failed")

    messages: list[dict] = [
        {
            "role": "system",
            "content": system_prompt(
                spec,
                length=length,
                agent=agent,
                app=True,
                custom_prompt=custom_prompt,
                task=task,
            ),
        }
    ]
    memory = await _memory_block(user_id)
    if memory:
        messages.append({"role": "system", "content": memory})
    if summary_text:
        messages.append(
            {
                "role": "system",
                "content": "Сжатая история этого чата (старые сообщения):\n"
                + summary_text,
            }
        )
    messages += cleaned
    return with_length_hint(messages, length, style=True)


def _app_last_user_text(history: list[dict]) -> str:
    for item in reversed(history or []):
        if item.get("role") == "user":
            return str(item.get("content") or "")
    return ""


def _app_image(raw) -> str:
    """Проверяет data-URL картинки от клиента."""
    if not isinstance(raw, str):
        return ""
    raw = raw.strip()
    if len(raw) > APP_MAX_IMAGE_CHARS:
        return ""
    if not raw.startswith("data:image/") or ";base64," not in raw[:64]:
        return ""
    return raw


def _app_attach_image(messages: list[dict], image: str) -> None:
    """Картинка прикрепляется к последнему сообщению пользователя."""
    _app_attach_images(messages, [image])


def _app_attach_images(messages: list[dict], images: list[str]) -> None:
    """Несколько картинок в одном сообщении — одним блоком content."""
    clean = [img for img in (images or []) if img]
    if not clean:
        return
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        text = str(msg.get("content") or "")
        content: list[dict] = [{"type": "text", "text": text}]
        for img in clean:
            content.append({"type": "image_url", "image_url": {"url": img}})
        msg["content"] = content
        return


def _app_image_bytes(image: str) -> tuple[bytes, str]:
    """Разбирает data-URL на байты и MIME."""
    header, _, payload = image.partition(",")
    mime = "image/jpeg"
    match = re.match(r"data:([^;]+)", header)
    if match:
        mime = (match.group(1) or "").strip() or mime
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception:
        return b"", mime
    return raw, mime


def _app_attach_note(messages: list[dict], note: str) -> None:
    """Дописывает текст к последнему сообщению пользователя."""
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        text = str(msg.get("content") or "")
        msg["content"] = f"{text}\n\n{note}" if text else note
        return


async def _app_describe_image(
    image: str,
    section: str,
    track: Track,
    *,
    vision_model: str = "groq_qwen38",
    question: str = "",
) -> str:
    """Распознавание фото выбранной моделью — как в боте.

    В Telegram-боте фото никогда не уходит в выбранную модель: его сначала
    описывает vision-модель, а дальше идёт обычный текст. Приложение делает
    то же самое для моделей без нативного зрения. ``vision_model`` выбирает
    Groq Qwen 3.8 (по умолчанию) или Gemini. ``question`` задаёт уточняющий
    вопрос для повторного просмотра фото.
    """
    raw, mime = _app_image_bytes(image)
    if not raw:
        return ""
    prompt = None
    if question.strip():
        prompt = (
            "Посмотри на изображение и ответь на вопрос пользователя. "
            "Если вопрос про текст — перепиши нужный текст дословно.\n"
            f"Вопрос: {question.strip()[:500]}"
        )
    try:
        return await describe_image_with(
            raw,
            mime,
            model_key=vision_model,
            track=track,
            section=section,
            prompt=prompt,
            max_tokens=1200,
        )
    except Exception as e:
        logging.warning(f"app photo describe failed: {type(e).__name__}: {e}")
        return ""


class _AppTurn:
    """Минимальная замена Turn для расчёта цены в /api/chat."""

    def __init__(self, model: str, track: Track):
        self.model = model
        self.track = track


def _app_price(track: Track, model_key: str) -> tuple[float, str]:
    """Стоимость запроса в рублях и списание Octav — как в подписи бота."""
    turn = _AppTurn(model_key, track)
    try:
        price = paid_price_rub(turn)
    except Exception:
        logging.exception("app price calculation failed")
        price = 0.0
    try:
        charge = octava_charge_text(turn)
    except Exception:
        logging.exception("app charge calculation failed")
        charge = ""
    return price, charge


async def _api_chat(request):
    """POST /api/chat {model, messages:[...]} -> SSE-поток ответа."""
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if not is_allowed_user(user_id):
        return web.json_response({"error": "Нет доступа"}, status=403)
    started = time.perf_counter()
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)

    model_key = normalize_model_key(str(data.get("model") or ""))
    if model_key not in MODEL_REGISTRY:
        model_key = default_model_for_section(studio.PAID)
    spec = MODEL_REGISTRY[model_key]
    if spec.get("kind") != "text":
        return web.json_response({"error": "Модель не умеет текст"}, status=400)

    # Проверяем дневной лимит ДО обращения к модели: иначе ответ всё равно
    # придёт, а списание уйдёт в минус.
    pool_section = spec.get("section") or studio.FREE
    if not is_owner(user_id):
        pool_left = await pool_remaining(user_id, pool_section)
        if pool_left <= 0:
            return web.json_response(
                {
                    "error": "Лимит токенов на сегодня исчерпан. "
                    "Он обновится после полуночи по Москве.",
                    "remaining": 0,
                    "limit": studio.pool_limit(pool_section),
                },
                status=429,
                headers={"Retry-After": "3600"},
            )

    length = str(data.get("length") or "").strip().lower()
    if length not in LENGTH_TOKENS:
        length = user_length(user_id)
    effort = str(data.get("effort") or "").strip().lower()
    if effort not in ("off", "auto", "medium", "high"):
        effort = user_effort(user_id)
    history = data.get("messages")
    if not isinstance(history, list):
        history = []
    prompt_text = _app_last_user_text(history)
    # Долгая память: явные факты («меня зовут…», «запомни, что…») сохраняем
    # сами, не дожидаясь, пока модель вызовет инструмент.
    if prompt_text:
        await _remember_from_text(user_id, prompt_text)
    has_tools = bool(spec.get("tools", True))
    agent = bool(data.get("agent")) and has_tools
    search_on = (bool(data.get("search")) or agent) and has_tools
    vision_mode = user_vision_mode(user_id)
    vision_model = user_vision_model(user_id)
    # id фото из истории: по ним модель может попросить повторно посмотреть
    # снимок инструментом look_at_image.
    history_ids: list[str] = []
    for item in history[-40:]:
        ids = item.get("image_ids")
        if not isinstance(ids, list):
            continue
        for value in ids:
            att = str(value or "").strip()
            if att and att not in history_ids:
                history_ids.append(att)
    history_ids = history_ids[:32]
    can_look = (
        bool(history_ids)
        and vision_mode in ("auto", "external")
        and (_provider_ready("groq") or _provider_ready("gemini"))
    )
    # Тип задачи: микро-инструкции в промпте + адаптивная температура.
    task = classify_task(prompt_text)
    temperature = task_temperature(task, user_temperature(user_id))
    messages = await _app_context(
        user_id,
        str(data.get("conversation_id") or "").strip()[:128],
        spec,
        history,
        length,
        agent=agent,
        custom_prompt=user_custom_prompt(user_id),
        allow_look=can_look,
        task=task,
    )
    if not any(m["role"] == "user" for m in messages):
        return web.json_response({"error": "Нет сообщения"}, status=400)

    # Запрос из приложения учитывается так же, как сообщение боту:
    # строка в «Запросах», событие в журнале, токены в дневном лимите.
    username, full_name = cached_user_name(user_id)
    request_id = await storage.create_request(
        user_id=user_id,
        username=username or full_name or str(user_id),
        chat_id=user_id,
        chat_type="app",
        kind="app_chat",
        is_request=True,
        model=model_key,
        prompt_preview=prompt_text,
    )
    track = Track(
        request_id=request_id,
        user_id=user_id,
        chat_id=user_id,
        kind="app_chat",
        prompt=prompt_text,
        model_key=model_key,
    )

    # Лимит проверяем до распознавания фото: иначе Groq/Gemini тратятся
    # даже когда запрос всё равно будет отклонён.
    deny = _api_rate_slot(user_id, "chat")
    if deny:
        return _api_rate_response(deny)

    raw_images = data.get("images")
    images: list[str] = []
    if isinstance(raw_images, list):
        for item in raw_images:
            clean = _app_image(item)
            if clean and clean not in images:
                images.append(clean)
    legacy_image = _app_image(data.get("image"))
    if legacy_image and legacy_image not in images:
        images.insert(0, legacy_image)
    vision_notes: list[str] = []
    photo_used = bool(images)
    if images:
        native_vision = bool(spec.get("vision")) and vision_mode in ("auto", "native")
        if native_vision:
            # Модель умеет видеть сама — отдаём картинку напрямую.
            _app_attach_images(messages, images)
        elif vision_mode == "native":
            # Пользователь запретил внешнюю модель, а эта модель не видит.
            _app_attach_note(
                messages,
                "[Фото] Эта модель не умеет смотреть изображения, "
                "а внешняя модель распознавания отключена в настройках.",
            )
        else:
            # Модель без зрения или режим external: каждое фото разбирает
            # выбранная vision-модель. Карточка сохраняется клиентом в историю,
            # поэтому следующие вопросы её видят.
            for index, item in enumerate(images, 1):
                desc = await _app_describe_image(
                    item,
                    spec.get("section") or studio.FREE,
                    track,
                    vision_model=vision_model,
                )
                prefix = "[Фото]" if len(images) == 1 else f"[Фото {index}]"
                vision_notes.append(
                    f"{prefix} {desc}" if desc else f"{prefix} не удалось распознать"
                )
            _app_attach_note(messages, "\n".join(vision_notes))

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
    closed = False
    streamed_chars = 0
    need_reset = False
    streamed_parts: list[str] = []

    async def send(payload: dict) -> None:
        nonlocal closed
        if closed:
            return
        try:
            chunk = json.dumps(payload, ensure_ascii=False)
            await response.write(f"data: {chunk}\n\n".encode("utf-8"))
        except Exception:
            # Клиент закрыл приложение — дальше писать некуда.
            closed = True

    async def on_delta(kind: str, piece: str) -> None:
        nonlocal streamed_chars, need_reset
        if need_reset:
            need_reset = False
            await send({"type": "reset"})
        if kind == "content":
            streamed_chars += len(piece)
            streamed_parts.append(piece)
        await send({"type": kind, "text": piece})

    def reset_stream() -> None:
        nonlocal streamed_chars, need_reset
        streamed_chars = 0
        streamed_parts.clear()
        need_reset = True

    tools_used: list[str] = []

    async def app_tool(name: str, args: dict) -> str:
        started_tool = time.perf_counter()
        status = "ok"
        error_text = ""
        provider = "tavily"
        model_label = "поиск"
        try:
            if name == "web_search":
                tools_used.append(name)
                query = str((args or {}).get("query") or "").strip()
                if not query:
                    return "Ошибка: пустой поисковый запрос."
                results = await search_web(
                    query,
                    section=spec.get("section") or studio.PAID,
                )
                track.search_calls += 1
                return render_results(results)
            if name == "look_at_image":
                tools_used.append(name)
                att_id = str((args or {}).get("attachment_id") or "").strip()
                question = str((args or {}).get("question") or "").strip()
                if not att_id:
                    return "Ошибка: не указан attachment_id."
                item = await storage.get_attachment(user_id, att_id)
                if item is None:
                    return "Фото не найдено. Возможно, оно удалено."
                mime = item.get("mime") or "image/jpeg"
                raw = item.get("data") or b""
                if not raw:
                    return "Фото пустое."
                provider = "gemini" if vision_model.startswith("gemini") else "groq"
                model_label = vision_model
                data_url = (
                    f"data:{mime};base64,{base64.b64encode(raw).decode()}"
                )
                desc = await _app_describe_image(
                    data_url,
                    spec.get("section") or studio.FREE,
                    track,
                    vision_model=vision_model,
                    question=question,
                )
                return desc or "Не удалось распознать фото."
            if name == "remember":
                tools_used.append(name)
                text = str((args or {}).get("text") or "").strip()
                if not text:
                    return "Ошибка: пустой факт."
                saved = await storage.add_memory(user_id, text, source="tool")
                if saved is None:
                    return "Не удалось запомнить: факт слишком короткий."
                return f"Запомнил: {saved['text']}"
            return "Этот инструмент недоступен в приложении."
        except Exception as e:
            status = "error"
            error_text = str(e)
            raise
        finally:
            if name in ("web_search", "look_at_image", "remember"):
                await storage.add_tool(
                    request_id=track.request_id,
                    user_id=track.user_id,
                    chat_id=track.chat_id,
                    tool=name,
                    provider=provider,
                    model=model_label,
                    args_preview=json.dumps(args, ensure_ascii=False)[:300],
                    status=status,
                    latency_ms=int((time.perf_counter() - started_tool) * 1000),
                    error=error_text,
                )

    status = "ok"
    error_text = ""
    try:
        await response.prepare(request)
        if vision_notes:
            # Клиент сохранит карточку в сообщении, чтобы она осталась в
            # истории и участвовала в следующих запросах.
            await send(
                {
                    "type": "vision",
                    "notes": vision_notes,
                    "model": vision_model,
                    "mode": vision_mode,
                }
            )
        tools = list(SEARCH_TOOLS) if search_on else []
        if can_look:
            tools.append(APP_LOOK_IMAGE_TOOL)
        if has_tools:
            tools.append(APP_REMEMBER_TOOL)
        tools = tools or None
        forced = None
        if (
            search_on
            and not agent
            and has_search_verb(_app_last_user_text(history))
        ):
            forced = {"type": "function", "function": {"name": "web_search"}}
        if agent:
            effort = "high"
        max_tokens = LENGTH_TOKENS.get(length, LENGTH_TOKENS["normal"])
        if agent:
            max_tokens = max(int(max_tokens or 0), 2000)

        answer = await run_tools(
            messages,
            tools,
            app_tool,
            forced,
            provider=spec["provider"],
            track=track,
            effort=effort,
            model_key=model_key,
            on_delta=on_delta,
            reset_cb=reset_stream,
            max_tokens=max_tokens,
            max_steps=8 if agent else 4,
            temperature=temperature,
        )
        answer = clean_task_answer(
            strip_think_tags(strip_text_tool_calls(answer or "")), task
        )
        # Если стрим успел показать «грязный» текст (невидимые символы,
        # отступные списки), перерисовываем его очищенной версией.
        streamed_text = "".join(streamed_parts)
        if answer and (streamed_chars == 0 or streamed_text != answer):
            if streamed_chars > 0:
                await send({"type": "reset"})
            await send({"type": "content", "text": answer})
            streamed_chars = len(answer)
            streamed_parts.clear()
            streamed_parts.append(answer)
        price, charge = _app_price(track, model_key)
        await send(
            {
                "type": "done",
                "model": model_key,
                "finish": "",
                "prompt_tokens": track.prompt_tokens,
                "completion_tokens": track.completion_tokens,
                "reasoning_tokens": track.reasoning_tokens,
                "price_rub": round(price, 4),
                "charge": charge,
                "photo": photo_used,
                "search": track.search_calls,
            }
        )
        if streamed_chars == 0 and not answer:
            status = "error"
            error_text = "Модель вернула пустой ответ"
            await send({"type": "error", "message": "Модель вернула пустой ответ."})
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as e:
        status = "error"
        error_text = str(e)
        logging.warning(f"[{user_id}] app chat error: {type(e).__name__}: {e}")
        await send({"type": "error", "message": friendly_ai_error(e)})
    finally:
        _api_rate_release(user_id, "chat")
        latency_ms = int((time.perf_counter() - started) * 1000)
        try:
            await finish_track(
                track,
                status=status,
                error=error_text,
                latency_ms=latency_ms,
                model=model_key,
                tools=",".join(tools_used),
            )
        except Exception:
            logging.exception("app finish_track failed")
        try:
            await pool_charge(
                user_id,
                spec.get("section") or studio.FREE,
                model_key,
                track.total_tokens,
            )
        except Exception:
            logging.exception("app pool charge failed")
        try:
            await response.write_eof()
        except Exception:
            pass
    return response



def _default_image_model(user_id: int | None = None) -> str:
    """Рабочая модель для фото: сначала раздел пользователя, потом любая."""
    section = user_section(user_id)
    payload = _api_image_models_payload()
    for item in payload:
        if item.get("section") == section:
            return item["id"]
    return payload[0]["id"] if payload else ""


async def _api_image(request):
    """POST /api/image {model, prompt, image?} -> {image: data-url, ...}.

    Без `image` — генерация по тексту, с `image` — редактирование.
    Списание 2 500 токенов только за успешный результат, как в боте.
    """
    user_id = await _api_user(request)
    if user_id is None:
        return web.json_response({"error": "unauthorized"}, status=401)
    if not is_allowed_user(user_id):
        return web.json_response({"error": "Нет доступа"}, status=403)
    started = time.perf_counter()
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "bad json"}, status=400)

    model_key = normalize_model_key(str(data.get("model") or ""))
    spec = MODEL_REGISTRY.get(model_key) if model_key else None
    if not spec or spec.get("kind") != "image" or spec.get("unavailable"):
        model_key = _default_image_model(user_id)
        spec = MODEL_REGISTRY.get(model_key) if model_key else None
    if not spec or spec.get("kind") != "image" or spec.get("unavailable"):
        return web.json_response(
            {"error": "Сейчас нет доступных моделей для фото"}, status=400
        )

    # Генерация фото стоит фиксированные 2 500 токенов. Если их нет —
    # отказываем сразу, чтобы не тратить деньги провайдера впустую.
    pool_section = spec.get("section") or studio.FREE
    if not is_owner(user_id):
        pool_left = await pool_remaining(user_id, pool_section)
        if pool_left < studio.IMAGE_CHARGE:
            return web.json_response(
                {
                    "error": "Недостаточно токенов на сегодня для фото. "
                    "Лимит обновится после полуночи по Москве.",
                    "remaining": pool_left,
                    "need": studio.IMAGE_CHARGE,
                },
                status=429,
                headers={"Retry-After": "3600"},
            )

    prompt = str(data.get("prompt") or "").strip()
    if not prompt:
        return web.json_response({"error": "Пустой запрос"}, status=400)
    if len(prompt) > 4000:
        prompt = prompt[:4000]

    raw_images = data.get("images")
    candidates: list[str] = []
    if isinstance(raw_images, list):
        for item in raw_images:
            clean = _app_image(item)
            if clean and clean not in candidates:
                candidates.append(clean)
    legacy_image = _app_image(data.get("image"))
    if legacy_image and legacy_image not in candidates:
        candidates.insert(0, legacy_image)
    image = candidates[0] if candidates else ""
    raw = b""
    mime = ""
    if image:
        if not spec.get("edits"):
            label = _api_clean_label(spec.get("label") or model_key)
            return web.json_response(
                {"error": f"Модель {label} не умеет редактировать фото"},
                status=400,
            )
        raw, mime = _app_image_bytes(image)
        if not raw:
            return web.json_response({"error": "Не удалось прочитать фото"}, status=400)

    kind = "image_edit" if image else "image"
    username, full_name = cached_user_name(user_id)
    request_id = await storage.create_request(
        user_id=user_id,
        username=username or full_name or str(user_id),
        chat_id=user_id,
        chat_type="app",
        kind=kind,
        is_request=True,
        model=model_key,
        prompt_preview=prompt,
    )
    track = Track(
        request_id=request_id,
        user_id=user_id,
        chat_id=user_id,
        kind=kind,
        prompt=prompt,
        model_key=model_key,
    )

    status = "ok"
    error_text = ""
    charged = False
    image_tokens = studio.IMAGE_CHARGE
    deny = _api_rate_slot(user_id, "image")
    if deny:
        return _api_rate_response(deny)
    try:
        if image:
            result_bytes, result_mime = await studio.edit_image(
                spec, raw, mime, prompt
            )
        else:
            result_bytes, result_mime = await studio.generate_image(spec, prompt)
        if not result_bytes:
            raise RuntimeError("Модель вернула пустое изображение")
        result_mime = result_mime or "image/png"
        charged = True
        track.total_tokens = image_tokens
        track.elapsed = time.perf_counter() - started
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as e:
        status = "error"
        error_text = str(e)
        logging.warning(
            f"[{user_id}] app image error: {type(e).__name__}: {e}"
        )
        return web.json_response(
            {"error": friendly_ai_error(e)}, status=502
        )
    finally:
        _api_rate_release(user_id, "image")
        elapsed = time.perf_counter() - started
        track.elapsed = elapsed
        try:
            await finish_track(
                track,
                status=status,
                error=error_text,
                latency_ms=int(elapsed * 1000),
                model=model_key,
            )
        except Exception:
            logging.exception("app image finish_track failed")
        if charged:
            try:
                await pool_charge(
                    user_id,
                    spec.get("section") or studio.FREE,
                    model_key,
                    image_tokens,
                )
            except Exception:
                logging.exception("app image pool charge failed")
        try:
            await storage.add_tool(
                request_id=request_id,
                user_id=user_id,
                chat_id=user_id,
                tool="image_edit" if image else "image",
                provider=(spec.get("provider") or spec.get("family") or ""),
                model=(spec.get("model") or model_key),
                args_preview=prompt[:300],
                status=status,
                latency_ms=int(elapsed * 1000),
                error=error_text,
            )
        except Exception:
            logging.exception("app image add_tool failed")

    price, charge = _app_price(track, model_key)
    encoded = base64.b64encode(result_bytes).decode()
    return web.json_response(
        {
            "image": f"data:{result_mime};base64,{encoded}",
            "model": model_key,
            "label": _api_clean_label(spec.get("label") or model_key),
            "mime": result_mime,
            "edited": bool(image),
            "tokens": image_tokens,
            "price_rub": round(price, 4),
            "charge": charge,
        }
    )


MODELS_PAGE = 8


def _section_keys(section: str) -> list[str]:
    return [spec["key"] for spec in studio.all_specs(section) if spec["key"] in MODEL_REGISTRY]


def _family_keys(section: str, family: str) -> list[str]:
    return [
        spec["key"]
        for spec in studio.all_specs(section)
        if spec.get("family") == family and spec["key"] in MODEL_REGISTRY
    ]


def _tab_row(active: str) -> list[InlineKeyboardButton]:
    row = []
    for tab, label in (
        ("models", "🧩 Модели"),
        ("modes", "⚙️ Режимы"),
    ):
        row.append(
            InlineKeyboardButton(
                text=("• " if tab == active else "") + label,
                callback_data=f"models:tab:{tab}",
            )
        )
    return row


def _section_row(active: str) -> list[InlineKeyboardButton]:
    row = []
    for section in (studio.FREE, studio.PAID):
        row.append(
            InlineKeyboardButton(
                text=("✅ " if section == active else "") + studio.SECTION_LABELS[section],
                callback_data=f"models:sec:{section}",
            )
        )
    return row


async def _models_sections_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    section = user_section(user_id)
    current = selected_model(user_id)
    lines = [
        "🧩 <b>Модели</b>",
        "",
        f"Сейчас: <b>{esc(model_label(current))}</b>",
        f"Раздел: <b>{studio.SECTION_LABELS.get(section, section)}</b>",
        "",
        "Выбери раздел:",
    ]
    for sec in (studio.FREE, studio.PAID):
        count = len(_section_keys(sec))
        used = await pool_used(user_id, sec)
        limit = studio.pool_limit(sec)
        lines.append(
            f"• {studio.SECTION_LABELS[sec]}: <b>{count}</b> "
            f"{plural_ru(count, 'модель', 'модели', 'моделей')} · "
            f"{fmt_int(used)}/{fmt_int(limit)} ток."
        )
    rows = [
        _tab_row("models"),
        _section_row(section),
        [InlineKeyboardButton(text="🔄 Обновить", callback_data="models:tab:sections")],
    ]
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


async def _models_families_view(
    user_id: int, section: str
) -> tuple[str, InlineKeyboardMarkup]:
    current = section_model(user_id, section)
    section = MODEL_REGISTRY.get(current, {}).get("section", section)
    families = studio.families(section)
    lines = [
        f"🧩 <b>{esc(studio.SECTION_TITLES.get(section, section))}</b>",
        "",
        f"Сейчас: <b>{esc(model_label(current))}</b>",
        "",
        "Выбери семейство:",
    ]
    rows: list[list[InlineKeyboardButton]] = [_tab_row("models"), _section_row(section)]
    for family in families:
        keys = _family_keys(section, family)
        mark = "✅ " if current in keys else ""
        label = studio.FAMILY_LABELS.get(family, family)
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{mark}{label} · {len(keys)}",
                    callback_data=f"models:fam:{section}:{family}:0",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(text="📊 Разделы", callback_data="models:tab:sections"),
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"models:sec:{section}"),
        ]
    )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


async def _models_list_view(
    user_id: int, section: str, family: str, page: int = 0
) -> tuple[str, InlineKeyboardMarkup]:
    keys = _family_keys(section, family)
    if not keys:
        return await _models_families_view(user_id, section)
    current = section_model(user_id, section)
    total = max(1, (len(keys) + MODELS_PAGE - 1) // MODELS_PAGE)
    page = max(0, min(int(page or 0), total - 1))
    start = page * MODELS_PAGE
    page_keys = keys[start: start + MODELS_PAGE]
    label = studio.FAMILY_LABELS.get(family, family)
    lines = [
        f"🧩 <b>{esc(label)}</b>",
        "",
        f"Раздел: {studio.SECTION_LABELS.get(section, section)}",
        f"Сейчас: <b>{esc(model_label(current))}</b>",
        "",
        "Выбери модель, а по ℹ️ — подробности:",
    ]
    rows: list[list[InlineKeyboardButton]] = [_tab_row("models")]
    for key in page_keys:
        code = MODEL_SHORT_BY_KEY.get(key)
        if not code:
            continue
        info = MODEL_REGISTRY[key]
        if info.get("unavailable"):
            rows.append(
                [
                    InlineKeyboardButton(
                        text=f"❌ {info['label']}",
                        callback_data=f"m:i:{code}",
                    ),
                ]
            )
            continue
        mark = "✅ " if key == current else ""
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{mark}{info['label']}",
                    callback_data=f"m:s:{code}",
                ),
            ]
        )
    info_code = MODEL_SHORT_BY_KEY.get(current)
    if not info_code and page_keys:
        info_code = MODEL_SHORT_BY_KEY.get(page_keys[0])
    nav: list[InlineKeyboardButton] = []
    if page > 0:
        nav.append(
            InlineKeyboardButton(
                text="←", callback_data=f"models:fam:{section}:{family}:{page - 1}"
            )
        )
    nav.append(
        InlineKeyboardButton(
            text=f"{page + 1}/{total}",
            callback_data=f"models:fam:{section}:{family}:{page}",
        )
    )
    if page + 1 < total:
        nav.append(
            InlineKeyboardButton(
                text="→", callback_data=f"models:fam:{section}:{family}:{page + 1}"
            )
        )
    if info_code:
        nav.append(InlineKeyboardButton(text="ℹ️", callback_data=f"m:i:{info_code}"))
    rows.append(nav)
    rows.append(
        [
            InlineKeyboardButton(
                text="← К семействам", callback_data=f"models:sec:{section}"
            ),
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"models:fam:{section}:{family}:{page}"),
        ]
    )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


def _model_info_view(
    code: str, section: str, family: str, page: int
) -> tuple[str, InlineKeyboardMarkup]:
    key = MODEL_SHORT.get(code) or ""
    spec = studio.model_by_key(key) or MODEL_REGISTRY.get(key)
    if not spec:
        return "Модель не найдена.", InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="← Назад", callback_data="models:tab:models")]]
        )
    text = studio.info_text(spec)
    rows: list[list[InlineKeyboardButton]] = []
    if not spec.get("unavailable"):
        rows.append(
            [
                InlineKeyboardButton(
                    text="✅ Выбрать модель", callback_data=f"m:s:{code}"
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="← Назад",
                callback_data=f"models:fam:{section}:{family}:{page}",
            )
        ]
    )
    return text, InlineKeyboardMarkup(inline_keyboard=rows)


def _models_modes_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    settings = user_settings(user_id)
    model_key = selected_model(user_id)
    model_info = MODEL_REGISTRY.get(model_key) or {}
    rich_on = bool(settings.get("rich", True)) and RICH_SUPPORTED
    formatting_on = bool(settings.get("format", True))
    can_stop_thinking = bool(model_info.get("can_disable_reasoning"))
    locked = bool(model_info.get("reasoning_locked"))
    level = user_effort(user_id)
    display_level = level
    if (
        model_info.get("reasoning")
        and not can_stop_thinking
        and not locked
        and level == "off"
    ):
        # Модель думает всегда: показываем реальный минимум, а не «Не думать».
        display_level = "medium"
    length = user_length(user_id)
    search_on = user_search_on(user_id)
    agent_on = user_agent(user_id)
    context_on = user_context(user_id)
    footer_on = user_footer(user_id)

    history_len = get_history_size(int(user_id))
    lines = [
        "⚙️ <b>Режимы</b>",
        "",
        "🧩 <b>Rich-статьи</b> — оформленные ответы со стримингом: "
        "заголовки, таблицы, раскрывающиеся размышления.",
        "🖋 <b>Форматирование</b> — работает, когда Rich выключен: "
        "жирный и ссылки как в обычном Telegram. Если оба выключены — "
        "ответ приходит простым текстом без разметки.",
        "🤖 <b>Агент</b> — сам планирует, ищет и вызывает инструменты "
        "до 8 шагов. Думает долго, отвечает по факту.",
        "🧠 <b>Размышления</b> — сколько модель думает перед ответом. "
        "Мысли показываются над ответом в свёрнутом блоке.",
        "📏 <b>Длина ответа</b> — от короткой выжимки до максимума.",
        "🔍 <b>Поиск</b> — разрешить модели искать в интернете.",
        "",
        f"Rich: <b>{'включён' if rich_on else 'выключен'}</b>",
        f"Форматирование: <b>{'включено' if formatting_on else 'выключено'}</b>",
        f"Агент: <b>{'включён' if agent_on else 'выключен'}</b>",
        f"Размышления: <b>{'всегда' if locked else ('нет отдельного режима' if not model_info.get('reasoning') else EFFORT_LABELS.get(display_level, 'не думать'))}</b>",
        f"Длина: <b>{LENGTH_LABELS.get(length, 'обычно')}</b>",
        f"Поиск: <b>{'включён' if search_on else 'выключен'}</b>",
        f"Контекст: <b>{'включён' if context_on else 'выключен'}</b> · "
        f"{history_len} из {HISTORY_LIMIT} сообщений",
        f"Подпись: <b>{'включена' if footer_on else 'выключена'}</b>",
    ]
    if not RICH_SUPPORTED:
        lines.append("\n⚠️ Rich-статьи недоступны на этой версии aiogram.")
    if locked:
        lines.append(
            f"\n🧠 <b>{esc(model_label(model_key))}</b> думает всегда: "
            "глубину размышлений провайдер не даёт менять."
        )
    elif model_info.get("reasoning") and not can_stop_thinking:
        lines.append(
            f"\n🧠 <b>{esc(model_label(model_key))}</b> не умеет не думать: "
            "она думает всегда, и мысли показываются."
        )
    if not model_info.get("reasoning"):
        lines.append(
            "\n🧠 У этой модели нет отдельного режима размышлений. "
            "Она может рассуждать по ходу ответа, но мысли не показываются "
            "отдельным блоком, и глубину настроить нельзя."
        )
    if agent_on:
        lines.append(
            "\n🤖 В агентском режиме размышления всегда максимальные, "
            "а поиск доступен всегда."
        )

    rows: list[list[InlineKeyboardButton]] = [_tab_row("modes")]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if rich_on else '⬜️'} Rich-статьи",
                callback_data="models:toggle:rich:modes",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if formatting_on else '⬜️'} 🖋 Форматирование",
                callback_data="models:toggle:format:modes",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if agent_on else '⬜️'} 🤖 Режим агента",
                callback_data="models:toggle:agent:modes",
            )
        ]
    )
    if model_info.get("reasoning") and not agent_on and not locked:
        effort_options = [
            ("medium", "Думать"),
            ("high", "Думать долго"),
        ]
        if can_stop_thinking:
            effort_options.insert(0, ("off", "Не думать"))
        rows.append(
            [
                InlineKeyboardButton(
                    text=("✅ " if display_level == code else "") + label,
                    callback_data=f"models:effort:{code}:modes",
                )
                for code, label in effort_options
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text=("✅ " if length == "auto" else "") + "Авто",
                callback_data="models:length:auto:modes",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=("✅ " if length == code else "") + label[:1].upper() + label[1:],
                callback_data=f"models:length:{code}:modes",
            )
            for code, label in (
                ("short", "кратко"),
                ("normal", "обычно"),
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=("✅ " if length == code else "") + label[:1].upper() + label[1:],
                callback_data=f"models:length:{code}:modes",
            )
            for code, label in (
                ("long", "подробно"),
                ("max", "максимально"),
            )
        ]
    )
    # Кнопку поиска показываем ВСЕГДА, чтобы клавиатура не «прыгала».
    # В режиме агента поиск включён принудительно: показываем ✅, а нажатие
    # просто перерисовывает экран (менять настройку в агенте бессмысленно).
    search_shown_on = True if agent_on else search_on
    search_callback = (
        "models:tab:modes"
        if agent_on
        else f"models:search:{'off' if search_on else 'on'}:modes"
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if search_shown_on else '⬜️'} Поиск в интернете",
                callback_data=search_callback,
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if context_on else '⬜️'} 🧠 Контекст",
                callback_data="models:toggle:context:modes",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text=f"{'✅' if footer_on else '⬜️'} 🏷 Подпись",
                callback_data="models:toggle:footer:modes",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="🧹 Очистить контекст", callback_data="models:clear"
            )
        ]
    )
    rows.append(
        [InlineKeyboardButton(text="🔄 Обновить", callback_data="models:tab:modes")]
    )
    return "\n".join(lines), InlineKeyboardMarkup(inline_keyboard=rows)


async def models_panel_view(
    user_id: int,
    tab: str = "models",
    family: str | None = None,
    section: str | None = None,
    page: int = 0,
) -> tuple[str, InlineKeyboardMarkup]:
    if tab == "modes":
        return _models_modes_view(user_id)
    if tab == "family" and family:
        return await _models_list_view(
            user_id, section or user_section(user_id), family, page
        )
    if tab == "sections":
        return await _models_sections_view(user_id)
    return await _models_families_view(user_id, section or user_section(user_id))


@dp.message(Command("models"))
async def cmd_models(message: Message):
    if not command_allowed(message) or not is_private(message) or not message.from_user:
        return
    text, kb = await models_panel_view(
        message.from_user.id, "section", section=user_section(message.from_user.id)
    )
    await message.answer(text, reply_markup=kb)


@dp.callback_query(F.data.startswith("model:locked"))
async def on_model_locked(callback: CallbackQuery):
    # Старые клавиатуры могли сохранить прежний id модели — приводим к каталогу.
    key = normalize_model_key((callback.data or "").split(":")[-1])
    reason = _model_blocked.get(key)
    if reason:
        await callback.answer(f"Модель недоступна: {reason}.", show_alert=True)
        return
    info = MODEL_REGISTRY.get(key)
    if info and info["provider"] != "groq":
        client = PROVIDER_CLIENTS.get(info["provider"])
        if client is None or not client.configured:
            name = PROVIDER_NAMES.get(info["provider"], info["provider"])
            await callback.answer(
                f"{name} не настроен на сервере: нет API-ключа.", show_alert=True
            )
            return
    await callback.answer("Эта модель сейчас недоступна.", show_alert=True)


@dp.callback_query(F.data.startswith("m:s:"))
async def on_pick_model(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Модели доступны только в личке.", show_alert=True)
        return
    user_id = callback.from_user.id
    code = (callback.data or "").split(":", 2)[-1]
    key = MODEL_SHORT.get(code)
    if not key:
        await callback.answer("Модель не найдена, обнови список.", show_alert=True)
        return
    ok, text = await set_model_for_user(user_id, key)
    await callback.answer(("✅ " if ok else "⚠️ ") + plain_text(text)[:180], show_alert=not ok)
    if not ok:
        return
    info = MODEL_REGISTRY.get(normalize_model_key(key)) or {}
    panel, kb = await models_panel_view(
        user_id, "family", info.get("family"), info.get("section"), 0
    )
    try:
        await callback.message.edit_text(panel, reply_markup=kb)
    except Exception:
        pass


@dp.callback_query(F.data.startswith("m:i:"))
async def on_model_info(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Только в личке.", show_alert=True)
        return
    code = (callback.data or "").split(":", 2)[-1]
    key = MODEL_SHORT.get(code)
    info = MODEL_REGISTRY.get(normalize_model_key(key or "")) or {}
    if not info:
        await callback.answer("Модель не найдена, обнови список.", show_alert=True)
        return
    text, kb = _model_info_view(
        code, info.get("section", studio.FREE), info.get("family", ""), 0
    )
    await callback.answer()
    try:
        await callback.message.edit_text(text, reply_markup=kb)
    except Exception as e:
        if "not modified" not in str(e).lower():
            try:
                await callback.message.answer(text, reply_markup=kb)
            except Exception:
                pass


@dp.callback_query(F.data.startswith("models:"))
async def on_models_callback(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Только в личке.", show_alert=True)
        return
    user_id = callback.from_user.id
    parts = (callback.data or "").split(":")
    action = parts[1] if len(parts) > 1 else ""
    tab = "models"
    family: str | None = None
    section: str | None = None
    page = 0
    if action == "tab":
        tab = parts[2] if len(parts) > 2 else "models"
    elif action == "sec":
        section = parts[2] if len(parts) > 2 else studio.FREE
        if section not in (studio.FREE, studio.PAID):
            section = studio.FREE
        await activate_section(user_id, section)
        tab = "section"
    elif action == "fam":
        section = parts[2] if len(parts) > 2 else studio.FREE
        family = parts[3] if len(parts) > 3 else None
        try:
            page = int(parts[4]) if len(parts) > 4 else 0
        except (TypeError, ValueError):
            page = 0
        tab = "family"
    elif action == "toggle":
        field = parts[2] if len(parts) > 2 else "rich"
        if field == "rich":
            await save_toggle(user_id, "rich", not user_rich(user_id))
        elif field == "format":
            await save_toggle(user_id, "format", not user_formatting(user_id))
        elif field == "agent":
            await save_toggle(user_id, "agent", not user_agent(user_id))
            if user_agent(user_id):
                await callback.answer(
                    "🤖 Агент включён: до 8 шагов, максимальная глубина.",
                    show_alert=True,
                )
            else:
                await callback.answer("🤖 Агент выключен")
        elif field == "context":
            new_value = not user_context(user_id)
            await save_toggle(user_id, "context", new_value)
            if not new_value:
                await clear_chat_context(user_id)
        elif field == "footer":
            await save_toggle(user_id, "footer", not user_footer(user_id))
        tab = "modes"
    elif action == "effort":
        level = parts[2] if len(parts) > 2 else "off"
        if level in EFFORT_ORDER:
            await save_toggle(user_id, "deepthink", level)
        tab = "modes"
    elif action == "length":
        code = parts[2] if len(parts) > 2 else "normal"
        if code in LENGTH_ORDER:
            await save_toggle(user_id, "length", code)
        tab = "modes"
    elif action == "search":
        state = parts[2] if len(parts) > 2 else "on"
        await save_toggle(user_id, "search", "off" if state == "off" else "on")
        tab = "modes"
    elif action == "clear":
        await clear_chat_context(user_id)
        tab = "modes"
    text, kb = await models_panel_view(user_id, tab, family, section, page)
    try:
        await callback.message.edit_text(text, reply_markup=kb)
    except Exception as e:
        if "not modified" not in str(e).lower():
            try:
                await callback.message.answer(text, reply_markup=kb)
            except Exception:
                pass
    if action == "clear":
        await callback.answer("🧹 Контекст очищен")
    elif action == "toggle" and len(parts) > 2 and parts[2] in ("context", "footer"):
        await callback.answer("Готово")
    elif action in ("toggle", "effort", "length", "search"):
        pass
    else:
        await callback.answer()


def profile_kb(user_id: int) -> InlineKeyboardMarkup:
    context_on = user_context(user_id)
    footer_on = user_footer(user_id)
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"{'✅' if context_on else '⬜️'} Контекст",
                    callback_data="profile:toggle:context",
                )
            ],
            [
                InlineKeyboardButton(
                    text=f"{'✅' if footer_on else '⬜️'} Подпись",
                    callback_data="profile:toggle:footer",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📝 Что в подписи", callback_data="profile:footer_menu"
                )
            ],
            [
                InlineKeyboardButton(
                    text="🧹 Очистить контекст", callback_data="profile:clear"
                )
            ],
        ]
    )


def footer_parts_kb(user_id: int) -> InlineKeyboardMarkup:
    parts = footer_parts(user_id)
    rows = []
    for key, label in FOOTER_PARTS:
        mark = "✅" if parts.get(key) else "⬜️"
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{mark} {label}",
                    callback_data=f"profile:footer:{key}",
                )
            ]
        )
    rows.append([InlineKeyboardButton(text="‹ Назад", callback_data="profile:back")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def footer_parts_text(user_id: int) -> str:
    parts = footer_parts(user_id)
    on = sum(1 for key, label in FOOTER_PARTS if parts.get(key))
    lines = ["<b>📝 Что показывать в подписи</b>", ""]
    if not user_footer(user_id):
        lines.append("Подпись сейчас <b>выключена</b> целиком \u2014 включите в профиле.")
        lines.append("")
    lines.append(f"Включено: <b>{on}</b> из {len(FOOTER_PARTS)}")
    lines.append("Нажмите пункт, чтобы включить или выключить.")
    lines.append("")
    lines.append("<i>Фото: счётчик картинок, голос: расшифровка, поиск: число поисков.</i>")
    return chr(10).join(lines)


async def profile_text(user, chat_id: int, private: bool) -> str:
    lines = []
    if user:
        lines.append(f"👤 <b>{esc(user.full_name)}</b>")
        lines.append(f"ID: <code>{user.id}</code>")
        lines.append(f"Username: @{user.username or '—'}")
        if is_owner(user.id):
            lines.append("Роль: <b>владелец</b> (безлимит)")
        elif is_allowed_user(user.id):
            lines.append("Роль: <b>гость</b> из белого списка")
        lines.append("")
    if private and user:
        section = user_section(user.id)
        current = selected_model(user.id)
        lines.append("<b>🧩 Модели</b>")
        lines.append(
            f"• Сейчас: <b>{esc(model_label(current))}</b> · "
            f"{studio.SECTION_LABELS.get(section, section)}"
        )
        free_used = await pool_used(user.id, studio.FREE)
        paid_used = await pool_used(user.id, studio.PAID)
        free_raw = await pool_used_raw(user.id, studio.FREE)
        paid_raw = await pool_used_raw(user.id, studio.PAID)
        free_real = f" (реально {fmt_int(free_raw)})" if free_raw > free_used else ""
        paid_real = f" (реально {fmt_int(paid_raw)})" if paid_raw > paid_used else ""
        lines.append(
            f"• 🆓 Free: {fmt_int(free_used)} / "
            f"{fmt_int(studio.POOL_LIMITS[studio.FREE])} ток.{free_real}"
        )
        lines.append(
            f"• 💎 Paid: {fmt_int(paid_used)} / "
            f"{fmt_int(studio.POOL_LIMITS[studio.PAID])} ток.{paid_real}"
        )
        lines.append(f"• Сброс пулов: {studio.reset_text()}")
        lines.append("")
        lines.append("<b>⚙️ Настройки</b>")
        lines.append(
            f"• Контекст: <b>{'включён' if user_context(user.id) else 'выключен'}</b>"
        )
        lines.append(
            f"• Подпись: <b>{'включена' if user_footer(user.id) else 'выключена'}</b>"
        )
        lines.append("")
    lines.append("<b>📊 Статистика чата</b>")
    lines.append(f"• Обработано запросов: <b>{_stats.get(chat_id, 0)}</b>")
    lines.append(
        f"• В контексте: <b>{get_history_size(chat_id)}</b> из {HISTORY_LIMIT}"
    )
    lines.append(f"• Время работы: <b>{format_uptime()}</b>")
    return "\n".join(lines)


@dp.message(Command("profile", "context", "whoami", "stats"))
async def cmd_profile(message: Message):
    """/profile — профиль, лимиты и статистика чата."""
    if not command_allowed(message):
        return
    text = await profile_text(
        message.from_user, message.chat.id, is_private(message)
    )
    if is_private(message) and message.from_user:
        await message.answer(text, reply_markup=profile_kb(message.from_user.id))
    else:
        await reply_any(message, text)


@dp.callback_query(F.data.startswith("profile:toggle:"))
async def on_profile_toggle(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Только в личке.", show_alert=True)
        return
    user_id = callback.from_user.id
    field = (callback.data or "").split(":", 2)[-1]
    if field == "context":
        new_value = not user_context(user_id)
        await save_toggle(user_id, "context", new_value)
        if not new_value:
            await clear_chat_context(user_id)
        await callback.answer(
            "Контекст включён" if new_value else "Контекст выключен, история очищена"
        )
    elif field == "footer":
        new_value = not user_footer(user_id)
        await save_toggle(user_id, "footer", new_value)
        await callback.answer("Подпись включена" if new_value else "Подпись выключена")
    else:
        await callback.answer()
    text = await profile_text(callback.from_user, callback.message.chat.id, True)
    try:
        await callback.message.edit_text(text, reply_markup=profile_kb(user_id))
    except Exception as e:
        if "not modified" not in str(e).lower():
            try:
                await callback.message.answer(
                    text, reply_markup=profile_kb(user_id)
                )
            except Exception:
                pass


@dp.callback_query(F.data == "profile:footer_menu")
async def on_profile_footer_menu(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Только в личке.", show_alert=True)
        return
    user_id = callback.from_user.id
    await callback.answer()
    text = footer_parts_text(user_id)
    try:
        await callback.message.edit_text(text, reply_markup=footer_parts_kb(user_id))
    except Exception as e:
        if "not modified" not in str(e).lower():
            await callback.message.answer(text, reply_markup=footer_parts_kb(user_id))


@dp.callback_query(F.data.startswith("profile:footer:"))
async def on_profile_footer_part(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Только в личке.", show_alert=True)
        return
    user_id = callback.from_user.id
    key = (callback.data or "").split(":", 2)[-1]
    labels = dict(FOOTER_PARTS)
    if key not in labels:
        await callback.answer()
        return
    parts = footer_parts(user_id)
    parts[key] = not parts.get(key, True)
    await save_footer_parts(user_id, parts)
    state = "включён" if parts[key] else "выключен"
    await callback.answer(f"{labels[key]}: {state}")
    try:
        await callback.message.edit_text(
            footer_parts_text(user_id),
            reply_markup=footer_parts_kb(user_id),
        )
    except Exception as e:
        if "not modified" not in str(e).lower():
            pass


@dp.callback_query(F.data == "profile:back")
async def on_profile_back(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    user_id = callback.from_user.id
    await callback.answer()
    text = await profile_text(callback.from_user, callback.message.chat.id, True)
    try:
        await callback.message.edit_text(text, reply_markup=profile_kb(user_id))
    except Exception as e:
        if "not modified" not in str(e).lower():
            pass


@dp.callback_query(F.data == "profile:clear")
async def on_profile_clear(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    user_id = callback.from_user.id
    await clear_chat_context(user_id)
    await callback.answer("🧹 Контекст очищен")
    text = await profile_text(callback.from_user, callback.message.chat.id, True)
    try:
        await callback.message.edit_text(text, reply_markup=profile_kb(user_id))
    except Exception:
        pass


# ============================================================
# АДМИН-ПАНЕЛЬ
# ============================================================


def fmt_int(value) -> str:
    try:
        return f"{int(value):,}".replace(",", " ")
    except Exception:
        return str(value)


def admin_kb(rows: list[list[InlineKeyboardButton]]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_filters(user_id: int) -> dict:
    return _admin_filter.setdefault(
        user_id,
        {
            "period": "7",
            "user_id": None,
            "model": None,
            "provider": None,
            "date_from": None,
        },
    )


def admin_period_label(flt: dict) -> str:
    if flt.get("date_from"):
        try:
            day = date.fromisoformat(flt["date_from"])
            return f"дата {day.strftime('%d.%m.%Y')}"
        except (TypeError, ValueError):
            return f"дата {flt['date_from']}"
    return {"t": "сегодня", "7": "7 дней", "a": "всё время"}.get(
        flt.get("period", "7"), "7 дней"
    )


def admin_period_bounds(flt: dict) -> tuple[datetime | None, datetime | None]:
    if flt.get("date_from"):
        try:
            day = date.fromisoformat(flt["date_from"])
            return msk_day_start(day), msk_day_start(day + timedelta(days=1))
        except Exception:
            pass
    period = flt.get("period", "7")
    today = msk_today()
    if period == "t":
        return msk_day_start(today), None
    if period == "a":
        return None, None
    return msk_day_start(today - timedelta(days=6)), None


def db_usage_line(size: int) -> str:
    mb = size / (1024 * 1024)
    percent = min(100.0, size / DB_LIMIT_BYTES * 100) if size else 0.0
    line = f"🗄 База: <b>{mb:.1f} МБ</b> из 1024 МБ ({percent:.1f}%)"
    if percent >= 80:
        line += "\n⚠️ <b>База заполнена более чем на 80%.</b> Почисти старые логи в «Настройках»."
    return line


def fmt_number(value) -> str:
    try:
        return f"{float(value):,.0f}".replace(",", " ")
    except Exception:
        return "—"


def balance_short() -> str:
    item = _balance.get("gateway") or {}
    if item.get("error"):
        line = "Премиум: ошибка"
    elif item.get("amount") is None:
        line = "Премиум: \u2014"
    else:
        line = f"Премиум: {fmt_number(item['amount'])}"
        if item.get("total"):
            line += f" из {fmt_number(item['total'])}"
    apilsin = _balance.get("apilsin") or {}
    line += " · Apilsin: " + fmt_balance_amount(apilsin.get("amount"), "₽")
    octava = _balance.get("octava") or {}
    if octava.get("amount") is not None:
        line += " · Octav: " + fmt_balance_amount(octava["amount"], "ток.")
    zexkora = _balance.get("zexkora") or {}
    if zexkora.get("amount") is not None:
        line += " · Zexkora: " + fmt_balance_amount(zexkora["amount"], "₽")
    return line



def balance_block() -> str:
    lines = ["💳 <b>Балансы шлюзов</b>"]
    for provider in BALANCE_PROVIDERS:
        item = _balance.get(provider) or {}
        name = PROVIDER_NAMES.get(provider, provider)
        unit = item.get("currency") or BALANCE_UNITS.get(provider, "")
        amount = fmt_balance_amount(item.get("amount"), unit)
        line = f"• {esc(name)}: <b>{amount}</b>"
        if item.get("total"):
            line += f" из {fmt_balance_amount(item['total'], unit)}"
        if item.get("spent") is not None:
            line += f" · потрачено {fmt_balance_amount(item['spent'], unit)}"
        if item.get("error") and item.get("amount") is None:
            line += f" · <i>{esc(str(item['error'])[:90])}</i>"
        note = item.get("note") or ""
        if note:
            line += f" · <i>{esc(note)}</i>"
        lines.append(line)
    updated = max(
        (float((_balance.get(name) or {}).get("updated") or 0) for name in BALANCE_PROVIDERS),
        default=0,
    )
    if updated:
        stamp = datetime.fromtimestamp(updated, MSK).strftime("%d.%m %H:%M")
        lines.append("")
        lines.append(f"Обновлено: {stamp} МСК")
    return "\n".join(lines)


def _page_stat(text: str, label: str) -> int | None:
    match = re.search(
        rf'<div class="k">{label}</div>\s*<div class="v">[^<]*</div>\s*'
        rf'<div class="n">([\d\s\u00a0]+)</div>',
        text,
    )
    if not match:
        return None
    digits = re.sub(r"[^\d]", "", match.group(1))
    return int(digits) if digits else None


BALANCE_UNITS = {
    "gateway": "ток.",
    "apilsin": "₽",
    "octava": "ток.",
    "zexkora": "₽",
}
BALANCE_KEYS = (
    "token_balance",
    "balance",
    "credits",
    "amount",
    "remaining",
    "available",
    "rub",
    "rubles",
    "usd",
)
def _to_float(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace(" ", "").replace(",", ".")
    text = re.sub(r"[^\d.\-]", "", text)
    try:
        return float(text) if text else None
    except Exception:
        return None
def _lookup_balance(data):
    if isinstance(data, dict):
        for key in BALANCE_KEYS:
            if key in data:
                value = _to_float(data.get(key))
                if value is not None:
                    return value
        for value in data.values():
            found = _lookup_balance(value)
            if found is not None:
                return found
    elif isinstance(data, list):
        for value in data:
            found = _lookup_balance(value)
            if found is not None:
                return found
    return None


def balance_url(provider: str) -> str:
    if provider == "gateway":
        return GATEWAY_BALANCE_URL
    if provider == "apilsin":
        return studio.APILSIN_BASE_URL + "/balance"
    if provider == "zexkora":
        return studio.ZEXKORA_BASE_URL + "/balance"
    return ""


def fmt_balance_amount(value, unit: str = "") -> str:
    if value is None:
        return "\u2014"
    if unit == "₽":
        text = f"{float(value):,.2f}".replace(",", " ").replace(".", ",")
    else:
        text = fmt_number(value)
    return (text + " " + unit).strip()


async def octava_spent() -> int:
    """Сколько токенов баланса Octav уже израсходовано (по данным бота)."""
    return await storage.usage_total(OCTAVA_SPENT_PROVIDER)


async def refresh_balance(provider: str = "gateway") -> dict:
    item: dict = {
        "amount": None,
        "total": None,
        "spent": None,
        "updated": time.time(),
        "error": "",
        "currency": BALANCE_UNITS.get(provider, ""),
        "note": "",
    }
    prev = _balance.get(provider) or {}
    if provider == "octava":
        if not _provider_ready(provider):
            item["note"] = "нет ключа"
            _balance[provider] = item
            return item
        spent = await octava_spent()
        item["amount"] = float(max(0, OCTAVA_BALANCE_START - spent))
        item["total"] = float(OCTAVA_BALANCE_START)
        item["spent"] = float(spent)
        item["note"] = ""
        _balance[provider] = item
        return item
    url = balance_url(provider)
    if not url:
        _balance[provider] = item
        return item
    if not _provider_ready(provider):
        item["note"] = item["note"] or "нет ключа"
        _balance[provider] = item
        return item
    try:
        headers: dict[str, str] = {}
        client = PROVIDER_CLIENTS.get(provider)
        api_key = getattr(client, "api_key", "") if client else ""
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        urls = [url]
        if provider == "apilsin":
            urls.append(url.rsplit("/", 1)[0] + "/credits")
        response = None
        for candidate in urls:
            current = await http_client.get(
                candidate,
                timeout=20,
                follow_redirects=True,
                headers=headers,
            )
            if current.status_code == 404 and candidate != urls[-1]:
                continue
            current.raise_for_status()
            response = current
            break
        if response is None:
            raise RuntimeError("эндпоинт баланса не найден")
        left = None
        total = None
        spent = None
        try:
            data = response.json()
        except Exception:
            data = None
        if data is not None:
            left = _lookup_balance(data)
        if left is None and provider == "gateway":
            spent = _page_stat(response.text, "Потрачено")
            total = _page_stat(response.text, "Лимит")
            left = _page_stat(response.text, "Осталось")
            if left is None and total is not None and spent is not None:
                left = max(0, total - spent)
        if left is None:
            raise RuntimeError("не удалось разобрать ответ баланса")
        item["amount"] = float(left)
        item["total"] = float(total) if total else None
        item["spent"] = float(spent) if spent is not None else None
    except Exception as e:
        item["error"] = str(e)
        if prev.get("amount") is not None:
            item["amount"] = prev.get("amount")
            item["total"] = prev.get("total")
            item["spent"] = prev.get("spent")
    _balance[provider] = item
    return item


async def check_balance_alert(provider: str = "gateway") -> None:
    item = _balance.get("gateway") or {}
    amount = item.get("amount")
    total = item.get("total")
    if amount is None or not total:
        return
    percent = amount / total * 100
    if percent >= BALANCE_ALERT_PERCENT:
        _balance_alerted.discard("gateway")
        return
    if "gateway" in _balance_alerted:
        return
    _balance_alerted.add("gateway")
    try:
        await bot.send_message(
            OWNER_ID,
            f"⚠️ Баланс <b>{PROVIDER_NAMES['gateway']}</b> ниже "
            f"{BALANCE_ALERT_PERCENT}%: {fmt_number(amount)} из "
            f"{fmt_number(total)} ({percent:.1f}%).",
        )
    except Exception:
        pass


BALANCE_PROVIDERS = ("gateway", "apilsin", "octava", "zexkora")


async def refresh_all_balances(notify: bool = False) -> None:
    results = await asyncio.gather(
        *(refresh_balance(name) for name in BALANCE_PROVIDERS),
        return_exceptions=True,
    )
    for name, result in zip(BALANCE_PROVIDERS, results):
        if isinstance(result, Exception):
            logging.warning(f"balance refresh failed for {name}: {result}")
    await check_balance_alert("gateway")
    if notify:
        try:
            await bot.send_message(OWNER_ID, balance_block())
        except Exception:
            pass


async def balances_loop() -> None:
    while True:
        try:
            await refresh_all_balances()
        except Exception:
            logging.exception("balance refresh failed")
        await asyncio.sleep(BALANCE_REFRESH_SECONDS)


def admin_main_text() -> str:
    gateway_client_info = PROVIDER_CLIENTS.get("gateway")
    configured = bool(gateway_client_info and gateway_client_info.configured)
    apilsin_client_info = PROVIDER_CLIENTS.get("apilsin")
    apilsin_ok = bool(apilsin_client_info and apilsin_client_info.configured)
    octava_client_info = PROVIDER_CLIENTS.get("octava")
    octava_ok = bool(octava_client_info and octava_client_info.configured)
    zexkora_client_info = PROVIDER_CLIENTS.get("zexkora")
    zexkora_ok = bool(zexkora_client_info and zexkora_client_info.configured)
    tokenwave_client_info = PROVIDER_CLIENTS.get("tokenwave")
    tokenwave_ok = bool(
        tokenwave_client_info and tokenwave_client_info.configured
    )
    usage = _today_usage_cache
    today_total = usage_requests_only(usage)
    today_users = usage_people_only(usage)
    total_models = len(MODEL_REGISTRY)
    free_models = len(_section_keys(studio.FREE))
    paid_models = len(_section_keys(studio.PAID))
    lines = ["🛠 <b>Админ-панель Мудрого Мха</b>", ""]
    providers = [
        ("Aikeysforyou", configured, len(GATEWAY_MODELS)),
        ("Apilsin", apilsin_ok, len(APILSIN_MODELS)),
        ("Octav", octava_ok, len(OCTAVA_MODELS)),
        ("Zexkora", zexkora_ok, len(ZEXKORA_MODELS)),
        ("TokenWave", tokenwave_ok, len(TOKENWAVE_MODELS)),
    ]
    active = [(name, ok) for name, ok, count in providers if count]
    ready = sum(1 for _name, ok in active if ok)
    if active and ready == len(active):
        lines.append(f"🏷 Провайдеры: <b>{ready}/{len(active)}</b> готовы")
    elif active:
        missing = ", ".join(name for name, ok in active if not ok)
        lines.append(
            f"⚠️ Провайдеры: <b>{ready}/{len(active)}</b> готовы · "
            f"нет ключа: {missing}"
        )
    lines.append("")
    lines.append(
        f"🧩 Всего моделей: <b>{fmt_int(total_models)}</b> "
        f"(free {fmt_int(free_models)} / paid {fmt_int(paid_models)})"
    )
    lines.append(
        f"📅 Сегодня: <b>{fmt_int(today_total)}</b> запросов · "
        f"{fmt_int(today_users)} чел. · {fmt_int(len(_groups_cache))} групп · "
        f"{fmt_int(len(_dm_blacklist))} в блоке"
    )
    lines.append("")
    lines.append(f"💰 {balance_short()}")
    lines.append("")
    lines.append(db_usage_line(_db_size_cache))
    lines.append("")
    lines.append("Выбери раздел:")
    return "\n".join(lines)


def admin_main_kb() -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(text="📊 Статистика", callback_data="adm:stats:t"),
            InlineKeyboardButton(text="📝 Запросы", callback_data="adm:req:0"),
        ],
        [
            InlineKeyboardButton(text="👥 Группы", callback_data="adm:groups:0"),
            InlineKeyboardButton(text="👤 Доступ", callback_data="adm:wl:0"),
        ],
        [
            InlineKeyboardButton(text="🔑 Лимиты", callback_data="adm:acc:gateway:0"),
            InlineKeyboardButton(text="🛠 Инструменты", callback_data="adm:tools:0"),
        ],
        [
            InlineKeyboardButton(text="🖥 Шлюзы", callback_data="adm:gws"),
            InlineKeyboardButton(text="⚙️ Настройки", callback_data="adm:set"),
        ],
        [InlineKeyboardButton(text="📜 Логи", callback_data="adm:logs:0")],
    ]
    return admin_kb(rows)


async def stats_text(
    stats: dict, period: str, flt: dict, people_page: int = 0
) -> str:
    all_models = stats.get("models") or []
    models = merge_stats_models(all_models, limit=8)
    total_tokens = sum(int(m.get("total_tokens") or 0) for m in all_models)
    errors = int(stats["request_errors"]) + int(stats["call_errors"])
    avg_latency = int(stats.get("avg_latency") or 0)

    lines = [f"📊 <b>Статистика</b> · {admin_period_label(flt)}", ""]

    def summary_table(pairs: list[tuple[str, str]]) -> str:
        return (
            "<table><thead><tr><th>Показатель</th><th>Значение</th></tr></thead><tbody>"
            + "".join(f"<tr><td>{esc(k)}</td><td>{v}</td></tr>" for k, v in pairs)
            + "</tbody></table>"
        )

    lines.append("<b>Активность</b>")
    lines.append(
        summary_table(
            [
                ("📨 Запросы", fmt_int(stats["requests"])),
                ("🔄 Вызовы", fmt_int(stats["calls"])),
                ("⚠️ Ошибки", fmt_int(errors)),
                ("👤 Человек", fmt_int(stats.get("unique_users") or 0)),
            ]
        )
    )
    lines.append("")
    lines.append("<b>Токены и скорость</b>")
    lines.append(
        summary_table(
            [
                ("🪙 Токены", fmt_int(total_tokens)),
                ("⏲ Средняя задержка", f"{fmt_int(avg_latency)} мс"),
            ]
        )
    )
    lines.append("")

    lines.append("<b>Модели</b>")
    if models:
        rows = []
        for m in models:
            rows.append(
                "<tr>"
                f"<td>{esc(m['model'])}</td>"
                f"<td>{fmt_int(m['calls'])}</td>"
                f"<td>{fmt_int(m['total_tokens'])}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr>"
            "<th>Модель</th><th>Вызовы</th><th>Токены</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    else:
        lines.append("<p>Пока нет данных.</p>")
    lines.append("")

    tools = stats.get("tools") or []
    lines.append("<b>🛠 Инструменты</b>")
    if tools:
        rows = [
            "<tr>"
            f"<td>{esc(TOOL_TYPE_LABELS.get(str(t.get('tool')), str(t.get('tool') or '?')))}</td>"
            f"<td>{fmt_int(t.get('count') or 0)}</td>"
            "</tr>"
            for t in tools[:10]
        ]
        lines.append(
            "<table><thead><tr><th>Инструмент</th><th>Вызовы</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
    else:
        lines.append("<p>Пока нет данных.</p>")
    lines.append("")

    people = stats.get("people") or []
    page_items, people_page, people_total = paginate(
        people, people_page, STATS_PEOPLE_PAGE_SIZE
    )
    await resolve_user_names(
        [u.get("user_id") for u in page_items if u.get("user_id")]
    )
    lines.append("<b>Люди</b>")
    if page_items:
        trows = []
        for u in page_items:
            username, full_name = cached_user_name(u.get("user_id"))
            username = username or u.get("username") or ""
            name = esc(full_name or u.get("username") or "-")
            utxt = f"@{esc(username)}" if username else "-"
            trows.append(
                "<tr>"
                f"<td>{name}</td>"
                f"<td>{utxt}</td>"
                f"<td>{fmt_int(u.get('requests') or 0)}</td>"
                f"<td>{fmt_int(u.get('tokens') or 0)}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr><th>Имя</th><th>Юзернейм</th>"
            "<th>Запросы</th><th>Токены</th></tr></thead><tbody>"
            + "".join(trows)
            + "</tbody></table>"
        )
        if people_total > 1:
            lines.append(f"<p>Страница {people_page + 1} из {people_total}</p>")
    else:
        lines.append("<p>Пока нет данных.</p>")
    lines.append("")

    ctx = stats.get("contexts") or {}
    lines.append("<b>Контекст</b>")
    ctx_rows = [
        ("💬 Чатов", fmt_int(ctx.get("chats", 0))),
        ("📨 Сообщения в ЛС", fmt_int(stats.get("dm_messages") or 0)),
        ("👥 Сообщения в группах", fmt_int(stats.get("group_messages") or 0)),
    ]
    lines.append(
        "<table><thead><tr><th>Показатель</th><th>Значение</th></tr></thead><tbody>"
        + "".join(
            f"<tr><td>{esc(k)}</td><td>{v}</td></tr>" for k, v in ctx_rows
        )
        + "</tbody></table>"
    )
    return "\n".join(lines)


def stats_kb(
    period: str,
    people_page: int = 0,
    people_total: int = 1,
    flt: dict | None = None,
) -> InlineKeyboardMarkup:
    def label(code: str, text: str) -> str:
        active = period == code and not (flt or {}).get("date_from")
        return ("✅ " if active else "") + text

    date_selected = bool((flt or {}).get("date_from"))
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(text=label("t", "Сегодня"), callback_data="adm:stats:t"),
            InlineKeyboardButton(text=label("7", "7 дней"), callback_data="adm:stats:7"),
            InlineKeyboardButton(text=label("a", "Всё"), callback_data="adm:stats:a"),
        ],
        [
            InlineKeyboardButton(
                text=("✅ " if date_selected else "") + "📅 Дата",
                callback_data="adm:sdate",
            )
        ],
    ]
    if people_total > 1:
        rows.append(paginator_kb("adm:stp", people_page, people_total))
    rows.append(
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data="adm:srefresh"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ]
    )
    return admin_kb(rows)


def paginate(
    items: list, page: int, size: int = ADMIN_PAGE_SIZE
) -> tuple[list, int, int]:
    total = max(1, (len(items) + size - 1) // size)
    page = max(0, min(page, total - 1))
    start = page * size
    return items[start: start + size], page, total


def paginator_kb(prefix: str, page: int, total: int) -> list[InlineKeyboardButton]:
    """Стрелки листания и счётчик страниц.

    Счётчик открывает ввод номера страницы: callback несёт префикс экрана,
    чтобы после ответа вернуться в тот же раздел.
    """
    row = []
    if page > 0:
        row.append(InlineKeyboardButton(text="←", callback_data=f"{prefix}:{page - 1}"))
    row.append(
        InlineKeyboardButton(text=f"{page + 1}/{total}", callback_data=f"adm:pg:{prefix}")
    )
    if page + 1 < total:
        row.append(InlineKeyboardButton(text="→", callback_data=f"{prefix}:{page + 1}"))
    return row


async def groups_view(page: int) -> tuple[str, InlineKeyboardMarkup]:
    groups = list(_groups_cache.values())
    # Подтягиваем актуальные названия и число участников из Telegram.
    for g in groups:
        chat_id = int(g["chat_id"])
        title = ""
        try:
            chat = await bot.get_chat(chat_id)
            title = (
                getattr(chat, "title", None)
                or getattr(chat, "full_name", None)
                or ""
            )
        except Exception:
            title = ""
        try:
            members = await bot.get_chat_member_count(chat_id)
        except Exception:
            members = None
        if title and title != (g.get("title") or ""):
            g["title"] = title
        if members is not None:
            g["member_count"] = int(members)
        if title or members is not None:
            _groups_cache[chat_id] = dict(g)
            await storage.set_group_meta(
                chat_id, title=title or None, member_count=members
            )

    groups = sorted(
        _groups_cache.values(), key=lambda g: (g.get("title") or "").lower()
    )
    page_items, page, total = paginate(groups, page)
    lines = [
        f"👥 <b>Белый список групп</b> · всего {len(groups)}",
        "",
    ]
    if not page_items:
        lines.append("<p>Список пуст.</p>")
    else:
        trows = []
        for g in page_items:
            chat_id = int(g["chat_id"])
            raw_title = (g.get("title") or "").strip()
            if not raw_title or re.fullmatch(r"Группа\s*-?\d+", raw_title):
                title_show = "нет доступа"
            else:
                title_show = raw_title
            members = g.get("member_count")
            mtext = fmt_int(members) if members is not None else "нет доступа"
            trows.append(
                "<tr>"
                f"<td>{esc(title_show)}</td>"
                f"<td><code>{chat_id}</code></td>"
                f"<td>{mtext}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr><th>Название</th><th>ID</th>"
            "<th>Участников</th></tr></thead><tbody>"
            + "".join(trows) + "</tbody></table>"
        )
    rows = [
        [InlineKeyboardButton(text="➕ Добавить группу", callback_data="adm:gadd")]
    ]
    for g in page_items:
        raw_title = (g.get("title") or "").strip()
        if not raw_title or re.fullmatch(r"Группа\s*-?\d+", raw_title):
            raw_title = str(g["chat_id"])
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🗑 {raw_title[:28]}",
                    callback_data=f"adm:gdel:{g['chat_id']}",
                )
            ]
        )
    rows.append(paginator_kb("adm:groups", page, total))
    rows.append(
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:groups:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ]
    )
    return "\n".join(lines), admin_kb(rows)


async def blacklist_view(page: int) -> tuple[str, InlineKeyboardMarkup]:
    items = sorted(
        _dm_blacklist.values(),
        key=lambda x: x.get("added_at") or datetime.min.replace(tzinfo=timezone.utc),
    )
    await resolve_user_names([u.get("user_id") for u in items])
    for u in items:
        if not (u.get("username") and u.get("full_name")):
            uname, fname = cached_user_name(u["user_id"])
            changed = False
            if uname and not u.get("username"):
                u["username"] = uname
                changed = True
            if fname and not u.get("full_name"):
                u["full_name"] = fname
                changed = True
            if changed:
                _dm_blacklist[int(u["user_id"])] = u
                await storage.set_blacklist_info(
                    u["user_id"], u.get("username", ""), u.get("full_name", "")
                )
    page_items, page, total = paginate(items, page)
    lines = [f"🚫 <b>Чёрный список ЛС</b> · всего {len(items)}", ""]
    if not page_items:
        lines.append("<p>Список пуст.</p>")
    else:
        trows = []
        for u in page_items:
            name = esc(u.get("full_name") or u.get("username") or "-")
            uname = u.get("username")
            utxt = f"@{esc(uname)}" if uname else "-"
            trows.append(
                "<tr>"
                f"<td>{name}</td>"
                f"<td>{utxt}</td>"
                f"<td><code>{u['user_id']}</code></td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr><th>Имя</th><th>Юзернейм</th>"
            "<th>ID</th></tr></thead><tbody>"
            + "".join(trows) + "</tbody></table>"
        )
    rows = [[InlineKeyboardButton(text="➕ Заблокировать", callback_data="adm:bladd")]]
    for u in page_items:
        name = (u.get("full_name") or u.get("username") or str(u["user_id"]))[:25]
        rows.append(
            [InlineKeyboardButton(text=f"🗑 {name}", callback_data=f"adm:bldel:{u['user_id']}")]
        )
    rows.append(paginator_kb("adm:bl", page, total))
    rows.append(
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:bl:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ]
    )
    return "\n".join(lines), admin_kb(rows)


async def wl_view(page: int) -> tuple[str, InlineKeyboardMarkup]:
    items = sorted(
        _allowed_users_cache.values(),
        key=lambda x: (x.get("added_at") or datetime.min.replace(tzinfo=timezone.utc)),
    )
    await resolve_user_names([u.get("user_id") for u in items])
    for u in items:
        if not (u.get("username") and u.get("full_name")):
            uname, fname = cached_user_name(u["user_id"])
            changed = False
            if uname and not u.get("username"):
                u["username"] = uname
                changed = True
            if fname and not u.get("full_name"):
                u["full_name"] = fname
                changed = True
            if changed:
                _allowed_users_cache[int(u["user_id"])] = u
                await storage.set_allowed_user_info(
                    u["user_id"], u.get("username", ""), u.get("full_name", "")
                )
    page_items, page, total = paginate(items, page)
    lines = [
        f"✅ <b>Белый список ЛС</b> · всего {len(items)}",
        "",
    ]
    if not page_items:
        lines.append("<p>Список пуст - в личку пускаем только владельца.</p>")
    else:
        trows = []
        for u in page_items:
            name = esc(u.get("full_name") or u.get("username") or "-")
            uname = u.get("username")
            utxt = f"@{esc(uname)}" if uname else "-"
            trows.append(
                "<tr>"
                f"<td>{name}</td>"
                f"<td>{utxt}</td>"
                f"<td><code>{u['user_id']}</code></td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr><th>Имя</th><th>Юзернейм</th>"
            "<th>ID</th></tr></thead><tbody>"
            + "".join(trows) + "</tbody></table>"
        )
    rows = [
        [InlineKeyboardButton(text="➕ Добавить пользователя", callback_data="adm:wladd")]
    ]
    for u in page_items:
        name = (u.get("full_name") or u.get("username") or str(u["user_id"]))[:25]
        rows.append(
            [InlineKeyboardButton(text=f"🗑 {name}", callback_data=f"adm:wldel:{u['user_id']}")]
        )
    rows.append(paginator_kb("adm:wl", page, total))
    rows.append(
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:wl:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ]
    )
    return "\n".join(lines), admin_kb(rows)


async def access_view(provider: str = "gateway", page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    today = msk_today()
    usage = await storage.usage_for_day(today)
    per_user: dict[int, int] = {}
    for (uid, prov), count in usage.items():
        if str(prov).startswith("pool_"):
            continue
        per_user[int(uid)] = per_user.get(int(uid), 0) + int(count or 0)
    items = sorted(
        ({"user_id": uid, "requests": count} for uid, count in per_user.items()),
        key=lambda x: x["requests"],
        reverse=True,
    )
    total_today = sum(u["requests"] for u in items)
    page_items, page, total = paginate(items, page)
    await resolve_user_names([u["user_id"] for u in page_items])
    limits_rows = [
        "<tr>"
        f"<td>free</td><td>{fmt_int(studio.POOL_LIMITS[studio.FREE])} токенов</td>"
        "</tr>",
        "<tr>"
        f"<td>paid</td><td>{fmt_int(studio.POOL_LIMITS[studio.PAID])} токенов</td>"
        "</tr>",
    ]
    lines = [
        "🔑 <b>Доступ и расход</b>",
        "",
        "<table><thead><tr><th>Раздел</th><th>Лимит в сутки</th></tr></thead><tbody>"
        + "".join(limits_rows)
        + "</tbody></table>",
        "",
        f"📅 Сегодня: <b>{fmt_int(total_today)}</b> запросов · "
        f"<b>{fmt_int(len(items))}</b> чел.",
        "",
    ]
    if not page_items:
        lines.append("<p>Сегодня ещё никто не пользовался.</p>")
    else:
        trows = []
        for u in page_items:
            username, full_name = cached_user_name(u["user_id"])
            name = esc(full_name or "-")
            utxt = f"@{esc(username)}" if username else "-"
            trows.append(
                "<tr>"
                f"<td>{name}</td>"
                f"<td>{utxt}</td>"
                f"<td><code>{u['user_id']}</code></td>"
                f"<td>{fmt_int(u['requests'])}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr><th>Пользователь</th><th>Юзернейм</th>"
            "<th>ID</th><th>Запросов</th></tr></thead><tbody>"
            + "".join(trows) + "</tbody></table>"
        )
    rows: list[list[InlineKeyboardButton]] = []
    if items:
        rows.append(paginator_kb("adm:acc:gateway", page, total))
    rows.append(
        [
            InlineKeyboardButton(
                text="🔄 Обновить", callback_data="adm:acc:gateway:0"
            ),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ]
    )
    return "\n".join(lines), admin_kb(rows)


async def requests_view_async(page: int, flt: dict) -> tuple[str, InlineKeyboardMarkup]:
    start, end = admin_period_bounds(flt)
    provider = flt.get("provider")
    models = provider_models(provider) if provider else None
    rows, total = await storage.list_requests(
        limit=ADMIN_PAGE_SIZE,
        offset=max(0, page) * ADMIN_PAGE_SIZE,
        user_id=flt.get("user_id"),
        model=flt.get("model"),
        models=models,
        start=start,
        end=end,
    )
    total_pages = max(1, (total + ADMIN_PAGE_SIZE - 1) // ADMIN_PAGE_SIZE)
    page = max(0, min(page, total_pages - 1))
    if page * ADMIN_PAGE_SIZE >= total and total:
        rows, total = await storage.list_requests(
            limit=ADMIN_PAGE_SIZE,
            offset=page * ADMIN_PAGE_SIZE,
            user_id=flt.get("user_id"),
            model=flt.get("model"),
            models=models,
            start=start,
            end=end,
        )

    provider_label = (
        PROVIDER_NAMES.get(provider, provider) if provider else "все"
    )
    lines = [
        f"📝 <b>Последние запросы</b> · {admin_period_label(flt)}",
        f"Провайдер: <b>{esc(provider_label)}</b> · "
        f"всего: <b>{fmt_int(total)}</b> · страница {page + 1} из {total_pages}",
        "",
    ]
    if not rows:
        lines.append("<p>Ничего не найдено.</p>")
    await resolve_user_names([r.get("user_id") for r in rows if r.get("user_id")])
    calls = await storage.tool_calls_for_requests(
        [r.get("id") for r in rows if r.get("id")]
    )
    by_req: dict[int, dict] = {}
    for c in calls:
        rid = c.get("request_id")
        if rid is None:
            continue
        item = by_req.setdefault(int(rid), {"count": 0, "names": []})
        item["count"] += 1
        name = str(c.get("tool") or "?")
        if name not in item["names"]:
            item["names"].append(name)
    if rows:
        table_rows: list[str] = []
        for r in rows:
            created = r.get("created_at")
            if isinstance(created, datetime):
                created = created.astimezone(MSK).strftime("%d.%m %H:%M")
            elif not created:
                created = "-"
            status = r.get("status") or "?"
            if status == "logged":
                icon = "📝"
            elif status == "ok":
                icon = "✅"
            elif status == "running":
                icon = "⏳"
            else:
                icon = "❌"
            who = (
                user_tag(r.get("user_id"), r.get("username") or "")
                if r.get("user_id")
                else "-"
            )
            model_name = (r.get("model") or "-")[:28]
            prompt = (r.get("prompt_preview") or "").replace("\n", " ").strip()
            if len(prompt) > 90:
                prompt = prompt[:90] + "…"
            if (r.get("chat_type") or "") == "app":
                prompt = "💬 " + prompt if prompt else "💬 приложение"
            meta: list[str] = []
            if r.get("latency_ms"):
                meta.append(f"{fmt_int(r.get('latency_ms'))} мс")
            tokens = fmt_int(r.get("tokens") or 0)
            if meta:
                tokens += " · " + " · ".join(meta)
            if r.get("error"):
                prompt = "⚠️ " + (prompt or "ошибка")
            call_info = by_req.get(int(r.get("id") or 0)) or {}
            if call_info:
                names = ", ".join(call_info["names"][:3])
                tools_cell = f"{call_info['count']} · {names}"
            else:
                names = [
                    x.strip()
                    for x in str(r.get("tools") or "").split(",")
                    if x.strip()
                ]
                tools_cell = (
                    f"{len(names)} · {', '.join(names[:3])}" if names else "-"
                )
            table_rows.append(
                "<tr>"
                f"<td>{icon} {created}</td>"
                f"<td>{who}</td>"
                f"<td>{esc(model_name)}</td>"
                f"<td>{esc(prompt) or '-'}</td>"
                f"<td>{tokens}</td>"
                f"<td>{esc(tools_cell)}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr>"
            "<th>Когда</th><th>Кто</th><th>Модель</th><th>Запрос</th>"
            "<th>Токены</th><th>Инструменты</th>"
            "</tr></thead><tbody>" + "".join(table_rows) + "</tbody></table>"
        )
    rows_kb = [
        [
            InlineKeyboardButton(text="🔎 Фильтры", callback_data="adm:filter"),
            InlineKeyboardButton(text="⬇️ CSV", callback_data="adm:reqcsv"),
        ],
        paginator_kb("adm:req", page, total_pages),
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:req:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ],
    ]
    return "\n".join(lines), admin_kb(rows_kb)


TOOL_TYPE_LABELS = {
    "whisper": "🎙 Голос",
    "vision": "👁 Фото",
    "image": "🖼 Генерация фото",
    "generate_image": "🖼 Генерация фото",
    "image_gen": "🖼 Генерация фото",
    "image_edit": "🖼 Редактирование фото",
    "web_search": "🔍 Поиск",
    "send_file": "📎 Файл",
    "make_checklist": "📋 Чек-лист",
    "render_widget": "🧩 Виджет",
}
async def tools_view(page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    total = await storage.count_tool_calls()
    total_pages = max(1, (total + ADMIN_PAGE_SIZE - 1) // ADMIN_PAGE_SIZE)
    page = max(0, min(int(page or 0), total_pages - 1))
    items = await storage.list_tool_calls(
        ADMIN_PAGE_SIZE, page * ADMIN_PAGE_SIZE
    )
    await resolve_user_names([c.get("user_id") for c in items if c.get("user_id")])
    lines = [
        "🛠 <b>Инструменты</b>",
        f"Всего вызовов: <b>{fmt_int(total)}</b> · "
        f"страница {page + 1} из {total_pages}",
        "",
    ]
    if not items:
        lines.append("<p>Пока нет вызовов инструментов.</p>")
    else:
        rows = []
        for c in items:
            when = c.get("created_at")
            if isinstance(when, datetime):
                when = when.astimezone(MSK).strftime("%d.%m %H:%M")
            else:
                when = "-"
            cstatus = str(c.get("status") or "?")
            cicon = "✅" if cstatus == "ok" else "❌"
            tool = str(c.get("tool") or "?")
            tlabel = TOOL_TYPE_LABELS.get(tool, tool)
            args = (c.get("args_preview") or "").replace("\n", " ").strip()
            if len(args) > 70:
                args = args[:70] + "…"
            latency = (
                f"{fmt_int(c.get('latency_ms'))} мс"
                if c.get("latency_ms")
                else "-"
            )
            who = (
                user_tag(c.get("user_id"))
                if c.get("user_id")
                else "-"
            )
            rows.append(
                "<tr>"
                f"<td>{esc(when)}</td>"
                f"<td>{tlabel}</td>"
                f"<td>{who}</td>"
                f"<td>{esc(args) or '-'}</td>"
                f"<td>{latency}</td>"
                f"<td>{cicon}</td>"
                "</tr>"
            )
        lines.append(
            "<table><thead><tr>"
            "<th>Когда</th><th>Инструмент</th><th>Кто</th>"
            "<th>Детали</th><th>Время</th><th>Статус</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    rows_kb = [
        paginator_kb("adm:tools", page, total_pages),
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:tools:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ],
    ]
    return "\n".join(lines), admin_kb(rows_kb)


REQUEST_FILTER_PROVIDERS = (
    ("gateway", "Aikeysforyou"),
    ("apilsin", "Apilsin"),
    ("octava", "Octav"),
    ("zexkora", "Zexkora"),
    ("groq", "Groq"),
    ("pollinations_free", "Pollinations Free"),
    ("cloudflare", "Cloudflare"),
    ("openrouter", "OpenRouter"),
)


def provider_models(provider: str | None) -> list[str] | None:
    if not provider:
        return None
    models = {
        str(info.get("model") or key.split("@")[-1])
        for key, info in MODEL_REGISTRY.items()
        if info.get("family") == provider or info.get("provider") == provider
    }
    return sorted(models) or None


def filter_view(flt: dict) -> tuple[str, InlineKeyboardMarkup]:
    provider = flt.get("provider")
    provider_label = (
        PROVIDER_NAMES.get(provider, provider) if provider else "все"
    )
    lines = [
        "🔎 <b>Фильтры запросов</b>",
        "",
        f"📅 Период: <b>{admin_period_label(flt)}</b>",
        f"👤 Пользователь: <b>{esc(flt.get('user_id') or 'все')}</b>",
        f"🏷 Провайдер: <b>{esc(provider_label)}</b>",
    ]
    if flt.get("date_from"):
        lines.append(f"📅 Дата: <b>{esc(flt['date_from'])}</b>")

    def mark(value, current, label):
        return ("✅ " if value == current else "") + label

    rows = [
        [
            InlineKeyboardButton(text="Сегодня", callback_data="adm:fperiod:t"),
            InlineKeyboardButton(text="7 дней", callback_data="adm:fperiod:7"),
            InlineKeyboardButton(text="Всё", callback_data="adm:fperiod:a"),
        ],
        [
            InlineKeyboardButton(text="👤 Пользователь", callback_data="adm:fuser"),
            InlineKeyboardButton(text="📅 Дата", callback_data="adm:fdate"),
        ],
        [
            InlineKeyboardButton(
                text=mark(None, provider, "Все провайдеры"),
                callback_data="adm:fprov:all",
            )
        ],
        *[
            [
                InlineKeyboardButton(
                    text=mark(code, provider, label),
                    callback_data=f"adm:fprov:{code}",
                )
                for code, label in pair
            ]
            for pair in (
                REQUEST_FILTER_PROVIDERS[i: i + 2]
                for i in range(0, len(REQUEST_FILTER_PROVIDERS), 2)
            )
        ],
        [
            InlineKeyboardButton(text="🗑 Сбросить", callback_data="adm:fclear"),
            InlineKeyboardButton(text="📝 К запросам", callback_data="adm:req:0"),
        ],
    ]
    return "\n".join(lines), admin_kb(rows)


async def settings_view(refresh: bool = False) -> tuple[str, InlineKeyboardMarkup]:
    size = await storage.db_size()
    ctx = await storage.context_summary()
    mode = "Postgres (Neon)" if storage.available else "память (DATABASE_URL не задан)"
    total_models = len(MODEL_REGISTRY)
    free_models = len(_section_keys(studio.FREE))
    paid_models = len(_section_keys(studio.PAID))
    mb = size / (1024 * 1024)
    percent = min(100.0, size / DB_LIMIT_BYTES * 100) if size else 0.0

    def table(pairs: list[tuple[str, str]]) -> str:
        return (
            "<table><thead><tr><th>Параметр</th><th>Значение</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td>{esc(k)}</td><td>{v}</td></tr>" for k, v in pairs
            )
            + "</tbody></table>"
        )

    data_rows = [
        ("🗄 Хранилище", mode),
        ("🧠 Контекст", f"{fmt_int(ctx['chats'])} чатов · {fmt_int(ctx['messages'])} сообщений"),
        ("📄 Логи", "хранятся вечно"),
    ]
    model_rows = [
        ("🧩 Модели", f"{total_models} (free {free_models} / paid {paid_models})"),
        ("🔑 Лимит free", f"{fmt_int(studio.POOL_LIMITS[studio.FREE])} токенов в день"),
        ("🔑 Лимит paid", f"{fmt_int(studio.POOL_LIMITS[studio.PAID])} токенов в день"),
        ("👑 Владелец", "безлимит"),
        ("📜 История", f"{fmt_int(PREMIUM_HISTORY_CHARS_LIMIT)} символов · "
                       f"ответ до {fmt_int(PREMIUM_MAX_TOKENS)} токенов"),
    ]
    service_rows = [
        ("🗄 База", f"{mb:.1f} МБ из 1024 МБ ({percent:.1f}%)"),
        ("⏲ Аптайм", format_uptime()),
        ("🖥 Хранилище БД", "Postgres" if storage.available else "память"),
        ("💎 Rich", "✓" if RICH_SUPPORTED else "-"),
    ]
    lines = [
        "⚙️ <b>Настройки</b>",
        "",
        "<b>Данные</b>",
        table(data_rows),
        "",
        "<b>Модели</b>",
        table(model_rows),
        "",
        "<b>Сервис</b>",
        table(service_rows),
    ]
    if percent >= 80:
        lines.extend(
            ["", "⚠️ <b>База заполнена более чем на 80%.</b> Почисти старые логи."]
        )
    rows = [
        [InlineKeyboardButton(text="⬇️ CSV всех запросов", callback_data="adm:csvall")],
        [InlineKeyboardButton(text="🧹 Очистить старые логи", callback_data="adm:cleanup")],
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data="adm:set"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ],
    ]
    return "\n".join(lines), admin_kb(rows)


LOGS_PAGE_SIZE = 50


def _log_who(row: dict) -> str:
    user_id = row.get("user_id")
    if not user_id:
        return ""
    name = (row.get("username") or "").strip()
    if len(name) > 22:
        name = name[:22] + "…"
    return f"{name} ({user_id})" if name else str(user_id)


async def logs_view(page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    total = await storage.count_events()
    total_pages = max(1, (total + LOGS_PAGE_SIZE - 1) // LOGS_PAGE_SIZE)
    page = max(0, min(int(page or 0), total_pages - 1))
    items = await storage.list_events(
        LOGS_PAGE_SIZE, page * LOGS_PAGE_SIZE
    )
    lines = [
        "📜 <b>Логи</b>",
        "",
        f"Всего событий: <b>{fmt_int(total)}</b> · "
        f"страница {page + 1} из {total_pages} · "
        f"{LOGS_PAGE_SIZE} на страницу",
        "",
    ]
    if not items:
        lines.append("<p>Журнал пуст.</p>")
    for row in items:
        created = row.get("created_at")
        if isinstance(created, datetime):
            created = created.astimezone(MSK).strftime("%d.%m %H:%M")
        elif not created:
            created = "—"
        kind = str(row.get("kind") or "event")
        if kind == "app_chat":
            kind = "💬 приложение"
        kind = kind[:20]
        status = str(row.get("status") or "ok")[:12]
        parts = [f"{esc(created)} · {esc(kind)} · {esc(status)}"]
        model = str(row.get("model") or "")
        if model:
            parts.append(esc(model[:28]))
        tokens = int(row.get("tokens") or 0)
        if tokens:
            parts.append(f"{fmt_int(tokens)} ток.")
        if row.get("latency_ms"):
            parts.append(f"{fmt_int(row.get('latency_ms'))} мс")
        who = _log_who(row)
        if who:
            parts.append(esc(who))
        line = " · ".join(parts)
        preview = re.sub(r"\s+", " ", _mask_secrets(str(row.get("text") or ""))).strip()
        if preview:
            line += " · " + esc(preview[:70])
        error = re.sub(r"\s+", " ", _mask_secrets(str(row.get("error") or ""))).strip()
        if error:
            line += " · <b>ошибка:</b> " + esc(error[:60])
        lines.append(line)
    rows: list[list[InlineKeyboardButton]] = [
        paginator_kb("adm:logs", page, total_pages),
        [
            InlineKeyboardButton(text="📥 Скачать .md", callback_data="adm:logs:md"),
            InlineKeyboardButton(text="🧹 Очистить логи", callback_data="adm:logs:clear"),
        ],
        [
            InlineKeyboardButton(text="🔄 Обновить", callback_data=f"adm:logs:{page}"),
            InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
        ],
    ]
    return "\n".join(lines), admin_kb(rows)


PAID_GATEWAYS = (
    ("gateway", "deepseek"),
    ("apilsin", "apilsin"),
    ("octava", "octava"),
    ("zexkora", "zexkora"),
)
FREE_GATEWAYS = (
    ("groq", "groq"),
    ("pollinations_free", "pollinations_free"),
    ("cloudflare", "cloudflare"),
    ("openrouter", "openrouter"),
)


def family_model_count(family: str) -> int:
    return sum(1 for spec in MODEL_REGISTRY.values() if spec.get("family") == family)


async def provider_today(provider: str) -> int:
    usage = await storage.usage_for_day(msk_today(), provider)
    if not isinstance(usage, dict):
        return 0
    return sum(int(value or 0) for value in usage.values())


async def gateways_view(refresh: bool = False) -> tuple[str, InlineKeyboardMarkup]:
    if refresh or not all(name in _balance for name in BALANCE_PROVIDERS):
        await refresh_all_balances()
    lines = ["🖥 <b>Шлюзы</b>", "", "<b>Платные</b>"]
    paid_rows = []
    for provider, family in PAID_GATEWAYS:
        item = _balance.get(provider) or {}
        ready = _provider_ready(provider)
        error = bool(item.get("error")) and item.get("amount") is None
        status = "настроен" if ready else "нет ключа"
        if ready and error:
            status = "ошибка баланса"
        unit = item.get("currency") or BALANCE_UNITS.get(provider, "")
        if unit != "₽":
            unit = ""
        balance = fmt_balance_amount(item.get("amount"), unit)
        if item.get("amount") is None:
            balance = item.get("note") or "-"
        requests = await provider_today(provider)
        icon = "✅" if ready and not error else ("⚠️" if ready else "🚫")
        name = esc(PROVIDER_NAMES.get(provider, provider))
        bal = balance
        if item.get("amount") is not None and item.get("note"):
            bal += f" <i>({esc(item['note'])})</i>"
        elif error:
            bal += f" <i>({esc(str(item.get('error'))[:60])})</i>"
        paid_rows.append(
            "<tr>"
            f"<td>{icon} {name}</td>"
            f"<td>{esc(status)}</td>"
            f"<td>{fmt_int(family_model_count(family))}</td>"
            f"<td>{fmt_int(requests)}</td>"
            f"<td>{bal}</td>"
            "</tr>"
        )
    lines.append(
        "<table><thead><tr><th>Провайдер</th><th>Статус</th><th>Моделей</th>"
        "<th>Сегодня</th><th>Баланс</th></tr></thead><tbody>"
        + "".join(paid_rows) + "</tbody></table>"
    )
    lines.append("")
    lines.append("<b>Бесплатные</b>")
    free_rows = []
    for provider, family in FREE_GATEWAYS:
        ready = _provider_ready(provider)
        requests = await provider_today(provider)
        icon = "✅" if ready else "🚫"
        name = esc(PROVIDER_NAMES.get(provider, provider))
        free_rows.append(
            "<tr>"
            f"<td>{icon} {name}</td>"
            f"<td>{'настроен' if ready else 'нет ключа'}</td>"
            f"<td>{fmt_int(family_model_count(family))}</td>"
            f"<td>{fmt_int(requests)}</td>"
            "</tr>"
        )
    lines.append(
        "<table><thead><tr><th>Провайдер</th><th>Статус</th><th>Моделей</th>"
        "<th>Сегодня</th></tr></thead><tbody>"
        + "".join(free_rows) + "</tbody></table>"
    )
    lines.append("")
    updated = max(
        (float((_balance.get(name) or {}).get("updated") or 0) for name in BALANCE_PROVIDERS),
        default=0,
    )
    if updated:
        stamp = datetime.fromtimestamp(updated, MSK).strftime("%d.%m %H:%M")
        lines.append(f"Обновлено: {stamp} МСК")
    rows = [
        [InlineKeyboardButton(text="🔄 Обновить балансы", callback_data="adm:gws:refresh")],
        [InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main")],
    ]
    return "\n".join(lines), admin_kb(rows)


def find_user_id_by_username(username: str) -> int | None:
    uname = (username or "").lstrip("@").strip().lower()
    if not uname:
        return None
    candidates: list[dict] = []
    candidates.extend(_allowed_users_cache.values())
    candidates.extend(_dm_blacklist.values())
    candidates.extend(_known_users.values())
    candidates.extend(grant for (_uid, _prov), grant in _grants.items())
    for item in candidates:
        if (item.get("username") or "").lower() == uname:
            uid = item.get("user_id")
            if uid:
                return int(uid)
    for uid, info in _user_names.items():
        if (info.get("username") or "").lower() == uname:
            return int(uid)
    for uid, info in _known_users.items():
        if (info.get("username") or "").lower() == uname:
            return int(uid)
    return None


async def stats_view(page: int = 0) -> tuple[str, InlineKeyboardMarkup]:
    flt = admin_filters(OWNER_ID)
    start, end = admin_period_bounds(flt)
    data = await storage.stats(start, end)
    people = data.get("people") or []
    people_total = max(
        1, (len(people) + STATS_PEOPLE_PAGE_SIZE - 1) // STATS_PEOPLE_PAGE_SIZE
    )
    page = max(0, min(int(page or 0), people_total - 1))
    text = await stats_text(data, flt.get("period", "7"), flt, page)
    return text, stats_kb(flt.get("period", "7"), page, people_total, flt)


async def admin_page_view(prefix: str, page: int) -> tuple[str, InlineKeyboardMarkup]:
    """Возвращает экран по префиксу пагинатора для перехода на страницу."""
    if prefix.startswith("adm:acc:"):
        provider = prefix.split(":")[2] if prefix.count(":") >= 2 else "gateway"
        return await access_view(provider, page)
    if prefix == "adm:groups":
        return await groups_view(page)
    if prefix == "adm:bl":
        return await blacklist_view(page)
    if prefix == "adm:wl":
        return await wl_view(page)
    if prefix == "adm:req":
        return await requests_view_async(page, admin_filters(OWNER_ID))
    if prefix == "adm:tools":
        return await tools_view(page)
    if prefix == "adm:logs":
        return await logs_view(page)
    if prefix == "adm:stp":
        return await stats_view(page)
    return await groups_view(page)


async def admin_section(
    section: str, page: int = 0, period: str | None = None, provider: str | None = None
) -> tuple[str, InlineKeyboardMarkup]:
    global _db_size_cache, _today_usage_cache
    if section == "main":
        _db_size_cache = await storage.db_size()
        _today_usage_cache = await storage.usage_for_day(msk_today())
        return admin_main_text(), admin_main_kb()
    if section == "groups":
        return await groups_view(page)
    if section == "bl":
        return await blacklist_view(page)
    if section == "wl":
        return await wl_view(page)
    if section == "acc":
        return await access_view(provider or "gateway", page)
    if section == "gws":
        return await gateways_view()
    if section == "set":
        return await settings_view()
    if section == "filter":
        return filter_view(admin_filters(OWNER_ID))
    if section == "req":
        return await requests_view_async(page, admin_filters(OWNER_ID))
    if section == "tools":
        return await tools_view(page)
    if section == "logs":
        return await logs_view(page)
    if section == "stats":
        flt = admin_filters(OWNER_ID)
        if period:
            flt["period"] = period
            flt["date_from"] = None
        return await stats_view(page)
    return admin_main_text(), admin_main_kb()


_ADMIN_SCREENS: dict[int, int] = {}


def admin_article(text: str) -> str:
    """Превращает обычный HTML админки в rich-статью из абзацев."""
    blocks = [b.strip() for b in re.split(r"\n{2,}", text or "") if b.strip()]
    parts: list[str] = []
    for block in blocks:
        if re.match(
            r"^<(?:h[1-6]|p|ul|ol|blockquote|pre|details|table|footer)\b",
            block,
            re.IGNORECASE,
        ):
            parts.append(block)
            continue
        for line in block.split("\n"):
            line = line.strip()
            if line:
                parts.append(f"<p>{line}</p>")
    return "\n".join(parts)


async def send_admin_article(
    chat_id: int,
    text: str,
    kb: InlineKeyboardMarkup | None,
    old_id: int | None = None,
    *,
    track: bool = True,
) -> Message | None:
    sent: Message | None = None
    if RICH_SUPPORTED:
        try:
            sent = await bot.send_rich_message(
                chat_id=chat_id,
                rich_message=InputRichMessage(html=sanitize_rich(admin_article(text))),
                reply_markup=kb,
            )
        except Exception as e:
            logging.warning(f"admin rich send failed: {e}; fallback to text")
    if sent is None:
        try:
            # В обычном сообщении <table> недопустим: переводим статью в текст.
            plain = classic_from_rich(text) or plain_from_rich(text) or text
            sent = await bot.send_message(
                chat_id, plain, reply_markup=kb, disable_web_page_preview=True
            )
        except Exception as e:
            logging.warning(f"admin text send failed: {e}")
            return None
    if old_id and sent and old_id != sent.message_id:
        try:
            await bot.delete_message(chat_id, old_id)
        except Exception:
            pass
    if track and sent is not None:
        _ADMIN_SCREENS[chat_id] = sent.message_id
    return sent


async def edit_admin(callback: CallbackQuery, text: str, kb: InlineKeyboardMarkup) -> None:
    if callback.message is None:
        return
    chat_id = callback.message.chat.id
    old_id = _ADMIN_SCREENS.get(chat_id) or callback.message.message_id
    await send_admin_article(chat_id, text, kb, old_id)


def input_cancel_kb() -> InlineKeyboardMarkup:
    return admin_kb(
        [[InlineKeyboardButton(text="❌ Отмена", callback_data="adm:cancelinput")]]
    )


def confirm_kb(ok_callback: str, back_callback: str) -> InlineKeyboardMarkup:
    return admin_kb(
        [
            [
                InlineKeyboardButton(text="✅ Да, удалить", callback_data=ok_callback),
                InlineKeyboardButton(text="← Отмена", callback_data=back_callback),
            ]
        ]
    )


@dp.message(Command("admin"))
async def cmd_admin(message: Message):
    if not is_private(message) or not message.from_user:
        return
    if message.from_user.id != OWNER_ID:
        return
    _admin_input.pop(OWNER_ID, None)
    admin_filters(OWNER_ID)
    text, kb = await admin_section("main")
    await send_admin_article(message.chat.id, text, kb)


@dp.message(Command("cancel"))
async def cmd_cancel(message: Message):
    if not is_private(message) or not message.from_user or message.from_user.id != OWNER_ID:
        return
    state = _admin_input.pop(OWNER_ID, None)
    if state:
        await _cancel_admin_input(message.chat.id, state, message)
    else:
        await message.answer("Нечего отменять.")


def _forwarded_chat(message: Message) -> tuple[int, str] | None:
    chat = getattr(message, "forward_from_chat", None)
    if chat is not None:
        return int(chat.id), getattr(chat, "title", "") or ""
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        origin_chat = getattr(origin, "chat", None)
        if origin_chat is not None:
            return int(origin_chat.id), getattr(origin_chat, "title", "") or ""
        sender_chat = getattr(origin, "sender_chat", None)
        if sender_chat is not None:
            return int(sender_chat.id), getattr(sender_chat, "title", "") or ""
    return None


def _forwarded_user(message: Message) -> tuple[int, str, str] | None:
    user = getattr(message, "forward_from", None)
    if user is not None:
        return int(user.id), user.username or "", user.full_name or ""
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        sender = getattr(origin, "sender_user", None)
        if sender is not None:
            return int(sender.id), sender.username or "", sender.full_name or ""
    return None


def _parse_int(text: str) -> int | None:
    match = re.search(r"-?\d+", text or "")
    if not match:
        return None
    try:
        return int(match.group(0))
    except Exception:
        return None


async def _safe_delete_message(chat_id: int, message_id: int | None) -> None:
    """Удаляет сообщение, не падая, если его уже нет."""
    if not message_id:
        return
    try:
        await bot.delete_message(chat_id, message_id)
    except Exception:
        pass


async def _cleanup_admin_input(message: Message, state: dict | None) -> None:
    """Убирает подсказку, прошлые попытки ввода и само сообщение."""
    ids: list[int | None] = list((state or {}).get("extra_ids") or [])
    ids.append((state or {}).get("prompt_id"))
    ids.append(getattr(message, "message_id", None))
    for message_id in dict.fromkeys(ids):
        await _safe_delete_message(message.chat.id, message_id)
    if not getattr(message, "message_id", None):
        try:
            await message.delete()
        except Exception:
            pass


async def _cancel_admin_input(
    chat_id: int, state: dict | None, message: Message | None = None
) -> None:
    """Отмена ввода: удаляет подсказку и все сообщения, отправленные для ввода."""
    ids: list[int | None] = list((state or {}).get("extra_ids") or [])
    ids.append((state or {}).get("prompt_id"))
    if message is not None:
        ids.append(getattr(message, "message_id", None))
    for message_id in dict.fromkeys(ids):
        await _safe_delete_message(chat_id, message_id)
    if message is not None and not getattr(message, "message_id", None):
        try:
            await message.delete()
        except Exception:
            pass


async def maybe_admin_input(message: Message) -> bool:
    """Перехватывает ввод для админ-панели. Возвращает True, если сообщение съедено."""
    if not is_private(message) or not message.from_user:
        return False
    if message.from_user.id != OWNER_ID:
        return False
    state = _admin_input.get(OWNER_ID)
    if not state:
        return False

    text = (message.text or "").strip()
    message_id = getattr(message, "message_id", None)
    if message_id is not None:
        extra_ids = state.setdefault("extra_ids", [])
        if message_id not in extra_ids:
            extra_ids.append(message_id)
    if text.lower() in ("отмена", "cancel") or text.startswith("/"):
        _admin_input.pop(OWNER_ID, None)
        await _cancel_admin_input(message.chat.id, state, message)
        return True

    action = state.get("action")
    try:
        if action == "group_id":
            forwarded = _forwarded_chat(message)
            if forwarded:
                chat_id, title = forwarded
            else:
                chat_id = _parse_int(text)
                title = ""
            if chat_id is None or chat_id >= 0:
                await message.answer(
                    "Нужен ID группы (отрицательное число, например <code>-100...</code>) "
                    "или пересланное сообщение из группы. Попробуй ещё раз.",
                )
                return True
            await storage.add_group(chat_id, title or f"Группа {chat_id}", OWNER_ID)
            ALLOWED_GROUPS.add(chat_id)
            _groups_cache[chat_id] = {
                "chat_id": chat_id,
                "title": title or f"Группа {chat_id}",
                "added_at": msk_now(),
            }
            await storage.add_admin_action(OWNER_ID, "group_add", f"{chat_id} {title}")
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            text, kb = await admin_section("groups")
            await send_admin_article(
                message.chat.id, text, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True

        if action == "blacklist_id":
            forwarded = _forwarded_user(message)
            if forwarded:
                user_id, uname, full_name = forwarded
            elif re.fullmatch(r"-?\d+", text):
                user_id = _parse_int(text)
                uname, full_name = "", ""
            else:
                found = find_user_id_by_username(text)
                if not found:
                    await message.answer(
                        "Не нашёл пользователя с таким @ником среди известных боту. "
                        "Укажи числовой ID или перешли сообщение от него."
                    )
                    return True
                user_id = found
                uname, full_name = cached_user_name(found)
            if user_id is None or user_id <= 0:
                await message.answer(
                    "Нужен ID пользователя (положительное число), @ник "
                    "известного боту или пересланное сообщение от него."
                )
                return True
            await storage.add_blacklist(user_id, uname, full_name, OWNER_ID)
            _dm_blacklist[user_id] = {
                "user_id": user_id,
                "username": uname,
                "full_name": full_name,
                "added_at": msk_now(),
            }
            await clear_chat_context(user_id)
            await storage.add_admin_action(OWNER_ID, "blacklist_add", str(user_id))
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            await message.answer(
                f"✅ Пользователь <code>{user_id}</code> заблокирован в ЛС. "
                "Его контекст удалён. В группах он не блокируется.",
                reply_markup=admin_main_kb(),
            )
            return True

        if action == "whitelist_id":
            forwarded = _forwarded_user(message)
            if forwarded:
                user_id, uname, full_name = forwarded
            elif re.fullmatch(r"-?\d+", text):
                user_id = _parse_int(text)
                uname, full_name = "", ""
            else:
                found = find_user_id_by_username(text)
                if not found:
                    await message.answer(
                        "Не нашёл пользователя с таким @ником среди известных боту. "
                        "Укажи числовой ID или перешли сообщение от него."
                    )
                    return True
                user_id = found
                uname, full_name = cached_user_name(found)
            if user_id is None or user_id <= 0:
                await message.answer(
                    "Нужен ID пользователя (положительное число), @ник "
                    "известного боту или пересланное сообщение от него."
                )
                return True
            if int(user_id) == OWNER_ID:
                _admin_input.pop(OWNER_ID, None)
                await _cleanup_admin_input(message, state)
                await message.answer("Владелец и так имеет доступ.")
                return True
            await storage.add_allowed_user(user_id, uname, full_name, OWNER_ID)
            ALLOWED_USERS.add(int(user_id))
            _allowed_users_cache[int(user_id)] = {
                "user_id": int(user_id),
                "username": uname,
                "full_name": full_name,
                "added_at": msk_now(),
            }
            await storage.add_admin_action(OWNER_ID, "whitelist_add", str(user_id))
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            text, kb = await admin_section("wl")
            await send_admin_article(
                message.chat.id, text, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True

        if action == "grant_note":
            await message.answer(
                "Доступ к шлюзу открыт всем: 25 запросов в день, "
                "у владельца без лимита. Выдавать ничего не надо.",
                reply_markup=admin_main_kb(),
            )
            return True

        if action == "cleanup_days":
            days = _parse_int(text)
            if days is None or days < 1 or days > 3650:
                await message.answer("Введи число дней от 1 до 3650.")
                return True
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            await message.answer(
                f"Удалить логи старше <b>{days}</b> дней? Контексты и списки останутся.",
                reply_markup=confirm_kb(f"adm:cleanok:{days}", "adm:cleanupcancel"),
            )
            return True

        if action == "req_user":
            user_id = _parse_int(text)
            if user_id is None:
                await message.answer("Нужен числовой ID пользователя или 0, чтобы сбросить.")
                return True
            flt = admin_filters(OWNER_ID)
            flt["user_id"] = None if user_id == 0 else user_id
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            txt, kb = await requests_view_async(0, flt)
            await send_admin_article(
                message.chat.id, txt, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True

        if action == "req_date":
            raw = text.strip()
            day = None
            for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d"):
                try:
                    day = datetime.strptime(raw, fmt).date()
                    break
                except Exception:
                    continue
            if day is None:
                await message.answer("Введи дату как <code>22.11.2026</code> или <code>2026-11-22</code>.")
                return True
            flt = admin_filters(OWNER_ID)
            flt["date_from"] = day.isoformat()
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            txt, kb = await requests_view_async(0, flt)
            await send_admin_article(
                message.chat.id, txt, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True
        if action == "stats_date":
            raw = text.strip()
            day = None
            for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d"):
                try:
                    day = datetime.strptime(raw, fmt).date()
                    break
                except Exception:
                    continue
            if day is None:
                await message.answer(
                    "Введи дату как <code>22.11.2026</code> или <code>2026-11-22</code>."
                )
                return True
            flt = admin_filters(OWNER_ID)
            flt["date_from"] = day.isoformat()
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            txt, kb = await stats_view(0)
            await send_admin_article(
                message.chat.id, txt, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True

        if action == "page_jump":
            prefix = state.get("prefix") or "adm:groups"
            page_num = _parse_int(text)
            # Некорректный ввод (0, минус, буквы) — просто открываем первую.
            if page_num is None or page_num < 1:
                page_num = 1
            _admin_input.pop(OWNER_ID, None)
            await _cleanup_admin_input(message, state)
            txt, kb = await admin_page_view(prefix, page_num - 1)
            await send_admin_article(
                message.chat.id, txt, kb, old_id=_ADMIN_SCREENS.get(OWNER_ID)
            )
            return True
    except Exception as e:
        logging.exception("Admin input error")
        _admin_input.pop(OWNER_ID, None)
        await message.answer(
            f"⚠️ Ошибка: <code>{esc(e)}</code>", reply_markup=admin_main_kb()
        )
        return True
    return False


@dp.callback_query(F.data.startswith("adm:"))
async def on_admin_callback(callback: CallbackQuery):
    if not callback.from_user or callback.message is None:
        return
    if callback.from_user.id != OWNER_ID:
        await callback.answer("Нет доступа.", show_alert=True)
        return
    if callback.message.chat.type != ChatType.PRIVATE:
        await callback.answer("Админ-панель работает только в ЛС.", show_alert=True)
        return

    data = callback.data or ""
    parts = data.split(":")
    action = parts[1] if len(parts) > 1 else ""

    try:
        # Любая кнопка панели отменяет незавершённый текстовый ввод.
        pending_input = _admin_input.pop(OWNER_ID, None)
        if pending_input and action != "cancelinput":
            await _cancel_admin_input(callback.message.chat.id, pending_input)
        if action == "noop":
            await callback.answer()
            return
        if action == "main":
            _admin_input.pop(OWNER_ID, None)
            text, kb = await admin_section("main")
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "stats":
            period = parts[2] if len(parts) > 2 else "t"
            text, kb = await admin_section("stats", period=period)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "stp":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await stats_view(page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "srefresh":
            text, kb = await stats_view(0)
            await edit_admin(callback, text, kb)
            await callback.answer("Обновлено.")
            return
        if action == "sdate":
            sent = await callback.message.answer(
                "Введи дату в формате <code>ДД.ММ.ГГГГ</code>, "
                "например <code>22.11.2026</code>.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "stats_date",
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "pg":
            prefix = ":".join(parts[2:])
            sent = await callback.message.answer(
                "Введи номер страницы.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "page_jump",
                "prefix": prefix,
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "cancelinput":
            await _cancel_admin_input(
                callback.message.chat.id, pending_input, callback.message
            )
            await callback.answer("Отменено.")
            return
        if action == "dash":
            end = datetime.now(timezone.utc)
            start = end - timedelta(hours=24)
            data = await storage.stats(start, end)
            data = dict(data)
            data["models"] = merge_stats_models(data.get("models"), limit=6)
            try:
                mode = await send_dashboard_message(OWNER_ID, data, "24 часа")
                await callback.answer(
                    "Дашборд отправлен."
                    if mode == "widget"
                    else "Виджеты недоступны — отправил текстом."
                )
            except Exception as e:
                logging.warning(f"admin dashboard failed: {e}")
                await callback.answer(
                    plain_text(f"Не удалось собрать дашборд: {e}")[:180],
                    show_alert=True,
                )
            return
        if action == "groups":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await admin_section("groups", page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "bl":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await admin_section("bl", page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "wl":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await admin_section("wl", page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "acc":
            page = int(parts[3]) if len(parts) > 3 else 0
            provider = parts[2] if len(parts) > 2 else "gateway"
            text, kb = await admin_section("acc", page, provider=provider)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "gws":
            refresh = len(parts) > 2 and parts[2] == "refresh"
            text, kb = await gateways_view(refresh=refresh)
            await edit_admin(callback, text, kb)
            await callback.answer("Балансы обновлены." if refresh else "")
            return
        if action == "bal":
            await refresh_all_balances()
            text = balance_block()
            kb = admin_kb(
                [
                    [
                        InlineKeyboardButton(
                            text="🔄 Обновить", callback_data="adm:bal"
                        ),
                        InlineKeyboardButton(text="🏠 Меню", callback_data="adm:main"),
                    ]
                ]
            )
            await edit_admin(callback, text, kb)
            await callback.answer("Балансы обновлены.")
            return
        if action == "req":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await admin_section("req", page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "logs":
            mode = parts[2] if len(parts) > 2 else "0"
            if mode == "md":
                md = await storage.export_events_md()
                filename = f"mokh-logs-{msk_now().strftime('%Y%m%d-%H%M')}.md"
                await callback.message.answer_document(
                    BufferedInputFile(md.encode("utf-8"), filename=filename),
                    caption="📥 Журнал событий в Markdown.",
                )
                await callback.answer("Файл отправлен.")
                return
            if mode == "clear":
                await edit_admin(
                    callback,
                    "🧹 <b>Очистить логи?</b>\n\n"
                    "Будет удалён только журнал событий. Запросы, статистика "
                    "и контекст останутся.",
                    confirm_kb("adm:logs:clearok", "adm:logs:0"),
                )
                await callback.answer()
                return
            if mode == "clearok":
                removed = await storage.clear_events()
                await storage.add_admin_action(
                    OWNER_ID, "logs_clear", f"removed={removed}"
                )
                text, kb = await logs_view(0)
                await edit_admin(callback, text, kb)
                await callback.answer(f"Удалено событий: {fmt_int(removed)}")
                return
            try:
                page = int(mode)
            except (TypeError, ValueError):
                page = 0
            text, kb = await logs_view(page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "set":
            text, kb = await settings_view(refresh=True)
            await edit_admin(callback, text, kb)
            await callback.answer("Баланс обновлён.")
            return
        if action == "filter":
            text, kb = filter_view(admin_filters(OWNER_ID))
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "tools":
            page = int(parts[2]) if len(parts) > 2 else 0
            text, kb = await tools_view(page)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "fprov":
            code = parts[2] if len(parts) > 2 else "all"
            flt = admin_filters(OWNER_ID)
            flt["provider"] = None if code == "all" else code
            text, kb = filter_view(flt)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "gadd":
            sent = await callback.message.answer(
                "Отправь ID группы (например <code>-1001234567890</code>) "
                "или перешли любое сообщение из этой группы.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {"action": "group_id", "prompt_id": sent.message_id}
            await callback.answer()
            return
        if action == "gdel":
            chat_id = int(parts[2])
            title = (_groups_cache.get(chat_id) or {}).get("title") or str(chat_id)
            await edit_admin(
                callback,
                f"Удалить группу <b>{esc(title)}</b> из белого списка?\n\n"
                "Бот останется в группе, но перестанет отвечать. Контекст группы будет удалён.",
                confirm_kb(f"adm:gdelok:{chat_id}", "adm:groups:0"),
            )
            await callback.answer()
            return
        if action == "gdelok":
            chat_id = int(parts[2])
            await storage.remove_group(chat_id)
            ALLOWED_GROUPS.discard(chat_id)
            _groups_cache.pop(chat_id, None)
            await clear_chat_context(chat_id)
            await storage.add_admin_action(OWNER_ID, "group_remove", str(chat_id))
            text, kb = await admin_section("groups")
            await edit_admin(callback, text, kb)
            await callback.answer("Группа убрана из белого списка.")
            return

        if action == "bladd":
            sent = await callback.message.answer(
                "Отправь ID, @ник известного боту пользователя или перешли его сообщение.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "blacklist_id",
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "bldel":
            user_id = int(parts[2])
            item = _dm_blacklist.get(user_id) or {}
            name = item.get("full_name") or item.get("username") or str(user_id)
            await edit_admin(
                callback,
                f"Разблокировать <b>{esc(name)}</b> в ЛС?",
                confirm_kb(f"adm:bldelok:{user_id}", "adm:bl:0"),
            )
            await callback.answer()
            return
        if action == "bldelok":
            user_id = int(parts[2])
            await storage.remove_blacklist(user_id)
            _dm_blacklist.pop(user_id, None)
            await storage.add_admin_action(OWNER_ID, "blacklist_remove", str(user_id))
            text, kb = await admin_section("bl")
            await edit_admin(callback, text, kb)
            await callback.answer("Разблокирован.")
            return

        if action == "wladd":
            sent = await callback.message.answer(
                "Отправь ID, @ник известного боту пользователя или перешли его сообщение.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {"action": "whitelist_id", "prompt_id": sent.message_id}
            await callback.answer()
            return
        if action == "wldel":
            user_id = int(parts[2])
            item = _allowed_users_cache.get(user_id) or {}
            name = item.get("full_name") or item.get("username") or str(user_id)
            await edit_admin(
                callback,
                f"Убрать <b>{esc(name)}</b> из белого списка ЛС?",
                confirm_kb(f"adm:wldelok:{user_id}", "adm:wl:0"),
            )
            await callback.answer()
            return
        if action == "wldelok":
            user_id = int(parts[2])
            await storage.remove_allowed_user(user_id)
            ALLOWED_USERS.discard(user_id)
            _allowed_users_cache.pop(user_id, None)
            await storage.add_admin_action(OWNER_ID, "whitelist_remove", str(user_id))
            text, kb = await admin_section("wl")
            await edit_admin(callback, text, kb)
            await callback.answer("Убран из белого списка.")
            return

        if action == "accadd":
            await callback.answer()
            await callback.message.answer(
                "Доступ к шлюзу открыт всем: 25 запросов в день, "
                "у владельца без лимита. Выдавать доступ вручную "
                "больше не нужно — список выше показывает расход "
                "за сегодня."
            )
            return
        if action == "accdel":
            provider = parts[2] if len(parts) > 2 else "gateway"
            user_id = int(parts[3]) if len(parts) > 3 else 0
            item = _grants.get((user_id, provider)) or {}
            item_name = item.get("full_name") or item.get("username") or str(user_id)
            provider_name = PROVIDER_NAMES.get(provider, provider)
            await edit_admin(
                callback,
                f"Отозвать доступ к {provider_name} у <b>{esc(item_name)}</b>?\n\n"
                "Модель переключится на Groq, контекст сохранится.",
                confirm_kb(
                    f"adm:accdelok:{provider}:{user_id}",
                    f"adm:acc:{provider}:0",
                ),
            )
            await callback.answer()
            return
        if action == "accdelok":
            provider = parts[2] if len(parts) > 2 else "gateway"
            user_id = int(parts[3]) if len(parts) > 3 else 0
            provider_name = PROVIDER_NAMES.get(provider, provider)
            await storage.remove_grant(user_id, provider)
            _grants.pop((user_id, provider), None)
            if provider_of(selected_model(user_id)) == provider:
                await storage.save_user_settings(user_id, model="groq")
            await storage.add_admin_action(
                OWNER_ID, "grant_remove", f"{provider}:{user_id}"
            )
            await refresh_user_commands(user_id)
            try:
                await bot.send_message(
                    user_id,
                    f"🔒 Доступ к {provider_name} отозван. "
                    "Модель переключена на Groq, контекст сохранён.",
                )
            except Exception:
                pass
            text, kb = await admin_section("acc", 0, provider=provider)
            await edit_admin(callback, text, kb)
            await callback.answer("Доступ отозван.")
            return

        if action == "fperiod":
            period = parts[2] if len(parts) > 2 else "7"
            flt = admin_filters(OWNER_ID)
            flt["period"] = period if period in ("t", "7", "a") else "7"
            flt["date_from"] = None
            text, kb = filter_view(flt)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "fmodel":
            model = parts[2] if len(parts) > 2 else "all"
            flt = admin_filters(OWNER_ID)
            flt["model"] = None if model == "all" else model
            text, kb = filter_view(flt)
            await edit_admin(callback, text, kb)
            await callback.answer()
            return
        if action == "fuser":
            sent = await callback.message.answer(
                "Введи ID пользователя или 0, чтобы сбросить.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "req_user",
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "fdate":
            sent = await callback.message.answer(
                "Введи дату: <code>22.11.2026</code> или <code>2026-11-22</code>.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "req_date",
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "fclear":
            _admin_filter[OWNER_ID] = {
                "period": "7",
                "user_id": None,
                "model": None,
                "provider": None,
                "date_from": None,
            }
            text, kb = filter_view(admin_filters(OWNER_ID))
            await edit_admin(callback, text, kb)
            await callback.answer("Фильтры сброшены.")
            return

        if action == "reqcsv":
            flt = admin_filters(OWNER_ID)
            start, end = admin_period_bounds(flt)
            csv_text = await storage.export_requests(
                user_id=flt.get("user_id"),
                model=flt.get("model"),
                models=provider_models(flt.get("provider")),
                start=start,
                end=end,
            )
            filename = f"mox_requests_{msk_now().strftime('%Y%m%d_%H%M')}.csv"
            await bot.send_document(
                callback.message.chat.id,
                BufferedInputFile(csv_text.encode("utf-8"), filename=filename),
                caption="📄 Экспорт запросов по текущим фильтрам.",
            )
            await callback.answer("CSV отправлен.")
            return
        if action == "csvall":
            csv_text = await storage.export_requests(limit=50000)
            filename = f"mox_all_requests_{msk_now().strftime('%Y%m%d_%H%M')}.csv"
            await bot.send_document(
                callback.message.chat.id,
                BufferedInputFile(csv_text.encode("utf-8"), filename=filename),
                caption="📄 Все запросы (до 50 000 строк).",
            )
            await callback.answer("CSV отправлен.")
            return
        if action == "cleanup":
            sent = await callback.message.answer(
                "За сколько дней удалить логи? Введи число, например 30.",
                reply_markup=input_cancel_kb(),
            )
            _admin_input[OWNER_ID] = {
                "action": "cleanup_days",
                "prompt_id": sent.message_id,
            }
            await callback.answer()
            return
        if action == "cleanupcancel":
            await _safe_delete_message(
                callback.message.chat.id, callback.message.message_id
            )
            await callback.answer("Отменено.")
            return
        if action == "cleanok":
            days = int(parts[2])
            deleted = await storage.cleanup_logs(days)
            await storage.add_admin_action(OWNER_ID, "logs_cleanup", f"{days} дней")
            text, kb = await admin_section("set")
            await edit_admin(
                callback,
                f"✅ Удалено записей: <b>{fmt_int(deleted)}</b> (старше {days} дней).\n\n" + text,
                kb,
            )
            await _safe_delete_message(
                callback.message.chat.id, callback.message.message_id
            )
            await callback.answer("Готово.")
            return

        await callback.answer()
    except Exception as e:
        logging.exception("Admin callback error")
        await callback.answer(plain_text(f"Ошибка: {e}")[:180], show_alert=True)


class DMBlacklistMiddleware(BaseMiddleware):
    async def __call__(self, handler, event, data):
        if isinstance(event, Message) and event.from_user:
            # Запоминаем имя, чтобы в статистике были не только ID.
            await remember_user(event.from_user)
        if (
            isinstance(event, Message)
            and event.chat.type == ChatType.PRIVATE
            and event.from_user
        ):
            blocked = is_blacklisted(event.from_user.id) or not is_allowed_user(
                event.from_user.id
            )
            if blocked:
                await record_blocked(event)
                now = time.time()
                if now - _block_reply_last.get(event.from_user.id, 0) >= BLOCK_REPLY_COOLDOWN:
                    _block_reply_last[event.from_user.id] = now
                    try:
                        await event.answer("доступ закрыт")
                    except Exception:
                        pass
                return
        return await handler(event, data)


# ============================================================
# СЛУЖЕБНЫЕ СОБЫТИЯ
# ============================================================


@dp.my_chat_member()
async def on_my_chat_member(update: ChatMemberUpdated):
    chat = update.chat
    if chat.type not in GROUP_TYPES:
        return
    old_status = update.old_chat_member.status
    new_status = update.new_chat_member.status
    if old_status in ("left", "kicked") and new_status in ("member", "administrator"):
        if chat.id in ALLOWED_GROUPS:
            logging.info(f"Добавлен в разрешённую группу {chat.title} ({chat.id})")
            return
        logging.info(f"Добавлен в неизвестную группу {chat.title} ({chat.id})")
        try:
            await bot.send_message(
                OWNER_ID,
                "Меня добавили в новую группу.\n"
                f"Название: <b>{esc(chat.title)}</b>\n"
                f"ID: <code>{chat.id}</code>\n"
                "Чтобы включить бота, добавь группу через /admin.",
            )
        except Exception as e:
            logging.warning(f"Owner notify failed: {e}")


@dp.message(F.new_chat_members)
async def on_users_join(message: Message):
    if is_private(message) or not is_whitelisted(message.chat.id):
        return
    for user in message.new_chat_members or []:
        if BOT_ID is not None and user.id == BOT_ID:
            continue
        await add_to_history(message.chat.id, "user", f"[в чат вошёл {display_user(user)}]")


@dp.message(F.left_chat_member)
async def on_user_leave(message: Message):
    if is_private(message) or not is_whitelisted(message.chat.id):
        return
    user = message.left_chat_member
    if user is None:
        return
    if BOT_ID is not None and user.id == BOT_ID:
        return
    await add_to_history(message.chat.id, "user", f"[из чата вышел {display_user(user)}]")


# ============================================================
# INLINE
# ============================================================


async def simple_answer(prompt: str, *, track: Track | None = None) -> str:
    messages = [
        {
            "role": "system",
            "content": system_prompt(
                custom_prompt=user_custom_prompt(track.user_id if track else None)
            ),
        },
        {"role": "user", "content": prompt},
    ]

    async def executor(name: str, args: dict) -> str:
        if name == "web_search":
            query = (args.get("query") or "").strip()
            return render_results(await search_web(query))
        return "Инструмент недоступен."

    forced = None
    if has_search_verb(prompt):
        forced = {"type": "function", "function": {"name": "web_search"}}

    return await run_tools(
        messages, SEARCH_TOOLS, executor, forced, provider="groq", track=track, effort="low"
    )


@dp.inline_query()
async def on_inline(query: InlineQuery):
    prompt = (query.query or "").strip()

    if not prompt:
        await query.answer(
            results=[
                InlineQueryResultArticle(
                    id="hint",
                    title="Напиши запрос после @M0XAIBOT",
                    description="Например: @M0XAIBOT расскажи про Python",
                    input_message_content=InputTextMessageContent(
                        message_text="Пример: @M0XAIBOT расскажи про Python",
                        link_preview_options=LinkPreviewOptions(is_disabled=True),
                    ),
                )
            ],
            cache_time=0,
            is_personal=True,
        )
        return

    user = query.from_user
    request_id = await storage.create_request(
        user_id=user.id if user else None,
        username=username_of(user),
        chat_id=None,
        chat_type="inline",
        kind="inline",
        is_request=True,
        model="groq",
        prompt_preview=prompt,
    )
    track = Track(request_id=request_id, user_id=user.id if user else None, chat_id=None)
    started = time.perf_counter()
    status = "ok"
    error_text = ""
    try:
        answer = await simple_answer(prompt, track=track)
    except Exception as e:
        logging.exception("Inline error")
        status = "error"
        error_text = str(e)
        answer = f"⚠️ Ошибка: {e}"
    finally:
        await finish_track(
            track,
            status=status,
            error=error_text,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model="groq",
        )

    answer = sanitize_html(answer)[:3800] or "Пустой ответ."
    # Для inline надёжнее отправить чистый текст: обрезанный HTML может
    # оказаться битым и Telegram отклонит сообщение.
    plain_answer = html.unescape(re.sub(r"<[^>]+>", "", answer)).strip() or "Пустой ответ."
    try:
        await query.answer(
            results=[
                InlineQueryResultArticle(
                    id=f"ai_{int(time.time() * 1000)}",
                    title=f"Мох: {prompt[:55]}",
                    description=plain_answer[:120].replace("\n", " "),
                    input_message_content=InputTextMessageContent(
                        message_text=truncate_utf16(plain_answer, 4000),
                        link_preview_options=LinkPreviewOptions(is_disabled=True),
                    ),
                )
            ],
            cache_time=0,
            is_personal=True,
        )
        logging.info(f"[INLINE] {query.from_user.id if query.from_user else '?'} | {prompt[:80]}")
    except Exception:
        logging.exception("Inline answer error")


# ============================================================
# ФОТО
# ============================================================


async def photo_session_worker(
    key: tuple[int, int], generation: int, delay: float = PHOTO_SESSION_DELAY
) -> None:
    try:
        await asyncio.sleep(delay)
        if _photo_generation.get(key) != generation:
            return
        messages = _photo_sessions.pop(key, [])
    finally:
        if _photo_generation.get(key) == generation:
            _photo_tasks.pop(key, None)
    if messages:
        try:
            await process_photos(messages)
        except Exception:
            logging.exception("Photo session processing error")


def enqueue_photo(message: Message, delay: float = PHOTO_SESSION_DELAY) -> None:
    if not message.from_user:
        return
    key = (message.chat.id, message.from_user.id)
    _photo_sessions.setdefault(key, []).append(message)
    _photo_generation[key] = _photo_generation.get(key, 0) + 1
    generation = _photo_generation[key]
    old_task = _photo_tasks.pop(key, None)
    if old_task and not old_task.done():
        old_task.cancel()
    if len(_photo_sessions[key]) >= PHOTO_LIMIT:
        delay = 0.15
    _photo_tasks[key] = asyncio.create_task(photo_session_worker(key, generation, delay))


@dp.message(F.photo)
async def on_photo(message: Message):
    user = message.from_user
    if not user or user.is_bot:
        return
    if await maybe_admin_input(message):
        return

    if not is_private(message) and not is_whitelisted(message.chat.id):
        if is_addressed(message, message.caption) and can_send_fallback(message.chat.id):
            await message.reply(FALLBACK_TEXT)
        else:
            await log_group_event(message, message.caption or "")
        return

    enqueue_photo(message)


async def process_photos(messages: list[Message]) -> None:
    messages = messages[:PHOTO_LIMIT]
    first = messages[0]
    chat_id = first.chat.id
    private = is_private(first)
    user = first.from_user

    if not private and not is_whitelisted(chat_id):
        if any(is_addressed(m, m.caption) for m in messages) and can_send_fallback(chat_id):
            await first.reply(FALLBACK_TEXT)
        else:
            for m in messages:
                await log_group_event(m, m.caption or "")
        return

    addressed = private or any(is_addressed(m, m.caption) for m in messages)
    if not addressed:
        for m in messages:
            await log_group_event(m, m.caption or "")
        return

    if not private:
        for m in messages:
            await log_group_event(m, m.caption or "")

    if is_on_cooldown(first):
        return

    model = await resolve_model(user.id if user else None, private)
    if not model:
        await notify_pool_exhausted(
            first,
            user_section(user.id if user else None) if private else studio.FREE,
        )
        return
    provider = provider_of(model)

    caption = next((m.caption.strip() for m in messages if m.caption), "")
    question = strip_triggers(caption) if caption else ""
    if not question:
        question = "реши подробно" if provider == "gateway" else "Что на фото?"

    track = await begin_request(
        first,
        kind="photo",
        prompt=question,
        model=model,
    )
    started = time.perf_counter()

    info = MODEL_REGISTRY.get(normalize_model_key(model)) or {}
    section = info.get("section", studio.FREE)

    if info.get("kind") == "image":
        # Image-модели не «смотрят» фото: они его редактируют.
        edit_source: tuple[str, bytes] | None = None
        for m in messages:
            try:
                data = await download_image_bytes(m)
                mime = image_mime(
                    data, (m.document.mime_type if m.document else None)
                )
                edit_source = (mime, data)
                break
            except Exception as e:
                logging.warning(f"Image edit download failed: {e}")
        edit_prompt = question or "Улучши это фото, сохрани содержание и композицию."
        if edit_source is None:
            await send_text(
                Turn(
                    message=first,
                    chat_id=chat_id,
                    is_private=private,
                    user_text=edit_prompt,
                    model=model,
                    section=section,
                    track=track,
                ),
                "⚠️ Не удалось скачать фото для редактирования. Попробуй ещё раз.",
            )
            await finish_track(
                track,
                status="error",
                error="image source download failed",
                latency_ms=int((time.perf_counter() - started) * 1000),
                model=model,
            )
            return
        turn = Turn(
            message=first,
            chat_id=chat_id,
            is_private=private,
            user_text=edit_prompt,
            model=model,
            section=section,
            track=track,
        )
        logging.info(f"[{chat_id}] РЕДАКТИРОВАНИЕ ФОТО {model} | {edit_prompt[:80]}")
        async with chat_lock(chat_id):
            await run_image_generation(turn, info, edit_source=edit_source)
        return

    if provider == "gateway" and private:
        async with chat_lock(chat_id):
            await process_gateway_photos(
                messages, question, track, started, model,
                provider=provider, section=section,
            )
        return

    if info.get("vision"):
        async with chat_lock(chat_id):
            await process_gateway_photos(
                messages, question, track, started, model,
                provider=provider, section=section,
            )
        return

    await process_groq_photos(messages, question, track, started, model, section)


async def process_groq_photos(
    messages: list[Message],
    question: str,
    track: Track,
    started: float,
    model_key: str = "groq",
    section: str = studio.FREE,
) -> None:
    first = messages[0]
    chat_id = first.chat.id
    private = is_private(first)
    turn = Turn(
        message=first,
        chat_id=chat_id,
        is_private=private,
        model=model_key,
        section=section,
        track=track,
    )
    await turn.status.show("👁 Смотрю фото…")

    descriptions: list[str] = []
    failed: list[int] = []
    for index, m in enumerate(messages, 1):
        try:
            data = await download_image_bytes(m)
            desc = await describe_image(data, track=track, section=studio.FREE)
            if desc:
                descriptions.append(desc)
                _media_cache[(chat_id, m.message_id)] = desc
            else:
                failed.append(index)
        except Exception as e:
            failed.append(index)
            logging.warning(f"Photo describe failed: {e}")

    if not descriptions:
        await turn.status.clear()
        await send_text(
            turn,
            "⚠️ Не удалось посмотреть фото. Попробуй отправить ещё раз.",
        )
        await finish_track(
            track,
            status="error",
            error="all photos failed",
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model_key,
        )
        return

    if len(descriptions) == 1:
        photo_block = descriptions[0]
    else:
        photo_block = "\n".join(f"{i}) {d}" for i, d in enumerate(descriptions, 1))
    if failed:
        photo_block += "\n\nНе удалось прочитать фото: " + ", ".join(str(i) for i in failed)

    quote = ""
    for m in messages:
        if m.reply_to_message:
            quote, _ = await build_reply_block(m, need_media=True, track=track)
            break

    if private:
        entry = (
            f"{quote}Пользователь прислал фото:\n{photo_block}\n\n"
            f"Вопрос/подпись: {question}"
        )
    else:
        entry = (
            f"{display_user(first.from_user)}: {quote}прислал фото:\n{photo_block}\n\n"
            f"Вопрос/подпись: {question}"
        )
    await add_to_history(chat_id, "user", entry)

    turn.user_text = question
    turn.history_entry = entry

    if failed:
        await send_text(
            turn,
            "⚠️ Не удалось прочитать фото: <b>"
            + ", ".join(str(i) for i in failed)
            + "</b>. Остальные обработал.",
        )

    logging.info(f"[{chat_id}] ФОТО Groq ({len(descriptions)}) | {question[:80]}")
    async with chat_lock(chat_id):
        await run_ai(turn)


def _photo_content_messages(images: list[tuple[str, bytes]], text: str) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": text}]
    for mime, data in images:
        b64 = base64.b64encode(data).decode()
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            }
        )
    return [{"role": "user", "content": content}]


async def process_gateway_photos(
    messages: list[Message],
    question: str,
    track: Track,
    started: float,
    model_key: str,
    *,
    provider: str | None = None,
    section: str = studio.PAID,
) -> None:
    """Модели со зрением сами видят фото.

    Paid-фото распознаёт DeepSeek нативно. Free-фото идут этим путём, только
    если у выбранной модели есть vision. Если модель не приняла картинки,
    для free-раздела срабатывает запасной путь через Groq.
    """
    info = MODEL_REGISTRY[model_key]
    provider = provider or info["provider"]
    section = info.get("section", section)
    first = messages[0]
    chat_id = first.chat.id
    private = is_private(first)
    user = first.from_user
    user_id = user.id if user else None
    rich = bool(RICH_SUPPORTED and private and user_rich(user_id))
    turn = Turn(
        message=first,
        chat_id=chat_id,
        is_private=private,
        user_text=question,
        model=model_key,
        section=section,
        track=track,
    )
    streamer = RichStreamer(turn) if rich else None
    status = "ok"
    error_text = ""
    try:
        await turn.status.show("👁 Смотрю фото…")
        images: list[tuple[str, bytes]] = []
        failed: list[int] = []
        for index, m in enumerate(messages, 1):
            try:
                data = await download_image_bytes(m)
                mime = image_mime(
                    data,
                    (m.document.mime_type if m.document else None),
                )
                images.append((mime, data))
            except Exception as e:
                failed.append(index)
                logging.warning(f"Gateway photo download failed: {e}")

        if not images:
            await send_text(turn, "⚠️ Не удалось скачать ни одного фото.")
            status = "error"
            error_text = "all photos failed"
            return

        length = user_length(user_id) if private else "normal"
        formatting = user_formatting(user_id) if private else True
        user_question = question or "Что на фото? Реши подробно."
        prompt_text = f"Пользователь прислал фото. Вопрос/подпись: {user_question}"
        if failed:
            prompt_text += (
                "\n\nВнимание: фото " + ", ".join(str(i) for i in failed)
                + " не удалось прочитать. Оцени остальные."
            )

        vision_messages = _photo_content_messages(images, prompt_text)
        model_messages = [
            {
                "role": "system",
                "content": system_prompt(
                    info,
                    rich=rich,
                    length=length,
                    formatting=formatting,
                    custom_prompt=user_custom_prompt(user_id) if private else "",
                ),
            }
        ] + [dict(m) for m in history_for_model(chat_id, model_key)] + vision_messages

        search_on = user_search_on(user_id) if private else True
        turn.search_allowed = search_on
        tools = TOOLS if info.get("tools", True) else None

        if tools and search_on and has_search_verb(user_question):
            forced = {"type": "function", "function": {"name": "web_search"}}
        else:
            forced = None

        effort = user_effort(user_id) if private else "off"
        max_tokens = LENGTH_TOKENS.get(length, LENGTH_TOKENS["normal"])

        async def executor(name, args):
            return await execute_tool(turn, name, args)

        async def ask_with(payload_messages: list[dict]) -> str:
            return await run_tools(
                with_length_hint(payload_messages, length),
                tools,
                executor,
                forced,
                provider=provider,
                track=track,
                effort=effort,
                model=MODEL_REGISTRY[model_key]["model"],
                model_key=model_key,
                on_delta=streamer.on_delta if streamer else None,
                reset_cb=streamer.reset if streamer else None,
                max_tokens=max_tokens,
            )

        try:
            answer = await ask_with(model_messages)
        except Exception as e:
            # apilsin/octava: no silent substitution, the model answers itself.
            if (
                section != studio.FREE
                or provider in ("apilsin", "octava")
                or not _is_image_rejected(e)
            ):
                raise
            # Free-модель не приняла картинки: описываем их через Groq
            # и повторяем запрос уже текстом.
            logging.warning(
                f"Free vision rejected photos ({type(e).__name__}: {e}); "
                f"перехожу на Groq"
            )
            if streamer is not None:
                streamer.reset()
            await turn.status.show("🧩 Описываю фото…")
            descriptions: list[tuple[int, str]] = []
            for index, (mime, data) in enumerate(images, 1):
                try:
                    desc = await describe_image(
                        data, mime, track=track, section=studio.FREE
                    )
                except Exception as exc:
                    logging.warning(f"Photo {index} describe failed: {exc}")
                    desc = ""
                if desc:
                    descriptions.append((index, desc.strip()))
            if not descriptions:
                raise
            text_parts = [prompt_text]
            for index, desc in descriptions:
                text_parts.append(f"Описание фото {index}:\n{desc}")
            text_messages = [
                {
                    "role": "system",
                    "content": system_prompt(
                        info,
                        rich=rich,
                        length=length,
                        formatting=formatting,
                        custom_prompt=user_custom_prompt(user_id) if private else "",
                    ),
                }
            ] + [
                dict(m) for m in history_for_model(chat_id, model_key)
            ] + [{"role": "user", "content": "\n\n".join(text_parts)}]
            answer = await ask_with(text_messages)

        photo_label = "фото" if len(images) == 1 else f"фото ({len(images)})"
        history_entry = (
            f"{display_user(first.from_user)}: прислал {photo_label}. "
            f"Вопрос/подпись: {user_question}"
        )
        await add_to_history(chat_id, "user", history_entry)

        if failed:
            await send_text(
                turn,
                "⚠️ Не удалось прочитать фото: <b>"
                + ", ".join(str(i) for i in failed)
                + "</b>. Остальные обработал.",
            )

        if turn.track is not None:
            turn.track.elapsed = time.perf_counter() - started
        footer = usage_footer(turn, rich, user_footer(user_id), user_id)
        if answer:
            answer = strip_think_tags(strip_text_tool_calls(answer))
        note = silent_reasoning_note(
            streamer, effective_reasoning_effort(info, effort)
        )
        if answer and note:
            footer = note + ("\n\n" + footer if footer else "")
        if answer:
            if streamer is not None:
                await streamer.finish(answer, footer=footer)
            else:
                await send_text(turn, answer + footer)
            await add_to_history(chat_id, "assistant", answer)
        elif not turn.tools_used:
            fallback_text = "Не смог разобрать задание. Попробуй сфотографировать чётче."
            if streamer is not None:
                await streamer.finish(fallback_text, footer=footer)
            else:
                await send_text(turn, fallback_text + footer)
            await add_to_history(chat_id, "assistant", fallback_text)

        _stats[chat_id] = _stats.get(chat_id, 0) + 1
        logging.info(f"[{chat_id}] ФОТО {model_key} ({len(images)}) | {question[:80]}")
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as e:
        status = "error"
        error_text = str(e)
        logging.exception("Gateway photo error")
        await send_switch_button(turn, friendly_ai_error(e))
    finally:
        await finish_track(
            track,
            status=status,
            error=error_text,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model_key,
            tools=",".join(turn.tools_used),
        )
        await pool_charge(user_id, section, model_key, track.total_tokens)
        await turn.status.clear()


# ============================================================
# ДОКУМЕНТЫ
# ============================================================


async def handle_document(message: Message) -> None:
    """Читает присланный файл и либо отвечает на подпись, либо ждёт вопрос."""
    user = message.from_user
    doc = message.document
    if doc is None or user is None:
        return

    chat_id = message.chat.id
    private = is_private(message)
    caption = (message.caption or "").strip()

    if not DOCUMENTS_SUPPORTED:
        await reply_any(
            message,
            "⚠️ Чтение документов отключено на сервере: не установлены парсеры. "
            "Сообщи владельцу бота.",
        )
        return

    name = doc.file_name or "документ"
    mime = doc.mime_type or ""
    if not docs_reader.is_supported(name, mime):
        await reply_any(
            message,
            "📄 Пока не читаю такой формат. Поддерживаю "
            f"<code>{docs_reader.SUPPORTED_HINT}</code> и другие текстовые файлы.",
        )
        await log_other(message)
        return

    if is_on_cooldown(message):
        return

    model = await resolve_model(user.id, private)
    if not model:
        await notify_pool_exhausted(
            message, user_section(user.id) if private else studio.FREE
        )
        return
    section = (MODEL_REGISTRY.get(normalize_model_key(model)) or {}).get(
        "section", studio.FREE
    )
    if (MODEL_REGISTRY.get(normalize_model_key(model)) or {}).get("kind") == "image":
        await reply_any(
            message,
            "📄 В режиме картинок документы не читаю. "
            "Переключись на текстовую модель: /models.",
        )
        return

    question = strip_triggers(caption) if caption else ""
    prompt = name + (f" | {question}" if question else "")
    track = await begin_request(
        message, kind="document", prompt=prompt, model=model
    )
    started = time.perf_counter()

    turn = Turn(
        message=message,
        chat_id=chat_id,
        is_private=private,
        user_text=question,
        model=model,
        section=section,
        track=track,
    )
    # Файлы в группах тоже получают живой статус.
    turn.status.enabled = True

    try:
        await turn.status.show("📥 Скачиваю…", force=True)
        data = await download_document_bytes(message)
        await turn.status.show("📄 Читаю…", force=True)
        extracted = extract_document_text(data, name, mime)

        if extracted.needs_ocr and docs_reader.extension_of(name, mime) == ".pdf":
            await turn.status.show("👁 Распознаю скан…", force=True)
            try:
                pages = docs_reader.render_pdf_pages(data)
                ocr_parts: list[str] = []
                for index, png in enumerate(pages, 1):
                    text = await describe_image(
                        png,
                        "image/png",
                        track=track,
                        prompt=OCR_PROMPT,
                        max_tokens=2000,
                    )
                    cleaned = (text or "").strip()
                    if cleaned and "ТЕКСТ НЕ РАСПОЗНАН" not in cleaned.upper():
                        ocr_parts.append(f"[Страница {index}, распознано]\n{cleaned}")
                if ocr_parts:
                    ocr_text = "\n\n".join(ocr_parts)
                    combined = (
                        f"{extracted.text}\n\n{ocr_text}"
                        if extracted.text and len(extracted.text) >= 120
                        else ocr_text
                    )
                    if len(combined) > DOC_TEXT_LIMIT:
                        combined = (
                            combined[:DOC_TEXT_LIMIT].rstrip()
                            + "\n\n[…текст обрезан]"
                        )
                        extracted.truncated = True
                    extracted.text = combined
                    extracted.needs_ocr = False
                    if (
                        extracted.pages
                        and extracted.pages > docs_reader.OCR_MAX_PAGES
                    ):
                        extracted.note = (
                            f"распознаны первые {docs_reader.OCR_MAX_PAGES} "
                            f"страниц из {extracted.pages}"
                        )
            except Exception as e:
                logging.warning(f"OCR failed for {name}: {e}")
                if not extracted.text:
                    raise docs_reader.DocumentError(
                        "не удалось распознать скан"
                    ) from e

        if not (extracted.text or "").strip():
            raise docs_reader.DocumentError(
                "в документе не нашлось текста (возможно, это скан без "
                "распознавания)"
            )
    except Exception as e:
        reason = str(e) or "неизвестная ошибка"
        logging.warning(f"document read failed: {name} | {reason}")
        await turn.status.clear()
        if not private:
            await log_group_event(message, f"(документ, ошибка): {name}")
        await reply_any(
            message,
            f"⚠️ Не удалось прочитать «{name}»: <code>{esc(reason)}</code>",
        )
        await finish_track(
            track,
            status="error",
            error=reason,
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model,
        )
        return

    block = document_block(name, extracted)
    cache_source(chat_id, message.message_id, name, block)

    if not question:
        # Без подписи не пересказываем: сохраняем текст и ждём вопрос.
        history_block = block if private else f"{display_user(user)}: {block}"
        await add_to_history(chat_id, "user", history_block)
        await turn.status.clear()
        if not private:
            await log_group_event(message, f"(документ прочитан): {name}")
        await reply_any(
            message,
            f"✅ Прочитал «{name}». Спроси что-нибудь по содержимому.",
        )
        await finish_track(
            track,
            status="ok",
            latency_ms=int((time.perf_counter() - started) * 1000),
            model=model,
        )
        return

    label = "" if private else f"{display_user(user)}: "
    entry = f"{label}{block}\n\nВопрос: {question}"
    await add_to_history(chat_id, "user", entry)
    turn.user_text = question
    turn.history_entry = entry

    logging.info(f"[{chat_id}] ДОКУМЕНТ «{name}» | model={model} | {question[:60]}")
    async with chat_lock(chat_id):
        await run_ai(turn)


@dp.message(F.document)
async def on_document(message: Message):
    user = message.from_user
    if not user or user.is_bot:
        return
    if await maybe_admin_input(message):
        return
    mime = (message.document.mime_type or "") if message.document else ""
    if mime.startswith("image/"):
        if not is_private(message) and not is_whitelisted(message.chat.id):
            if is_addressed(message, message.caption) and can_send_fallback(message.chat.id):
                await message.reply(FALLBACK_TEXT)
            else:
                await log_group_event(message, message.caption or "")
            return
        enqueue_photo(message)
        return

    if not is_private(message) and not is_whitelisted(message.chat.id):
        if is_addressed(message, message.caption) and can_send_fallback(message.chat.id):
            await message.reply(FALLBACK_TEXT)
        return
    if not is_addressed(message, message.caption):
        await log_other(message)
        return
    await handle_document(message)


# ============================================================
# ГОЛОС
# ============================================================


@dp.message(F.voice | F.audio)
async def on_voice(message: Message):
    user = message.from_user
    if not user or user.is_bot:
        return
    if await maybe_admin_input(message):
        return

    chat_id = message.chat.id
    private = is_private(message)

    if not private and not is_whitelisted(chat_id):
        if is_reply_to_bot(message) and can_send_fallback(chat_id):
            await message.reply(FALLBACK_TEXT)
        return

    if private and is_on_cooldown(message):
        return

    await safe_typing(chat_id)

    model = await resolve_model(user.id, private)
    if not model:
        await notify_pool_exhausted(
            message, user_section(user.id) if private else studio.FREE
        )
        return
    voice_section = (MODEL_REGISTRY.get(normalize_model_key(model)) or {}).get(
        "section", studio.FREE
    )
    track: Track | None = None
    if private:
        # Запрос создаём до расшифровки, чтобы вызов Whisper попал в лог,
        # а превью обновим распознанным текстом сразу после транскрипции.
        track = await begin_request(
            message,
            kind="voice",
            prompt="(голосовое)",
            model=model,
        )

    path = None
    voice_status = Status(message, enabled=private)
    await voice_status.show("🎙 Распознаю…", force=True)
    whisper_started = time.perf_counter()
    try:
        path = await download_media_to_temp(message)
        transcript = await transcribe_voice(
            path,
            track=track,
            section=voice_section,
            user_id=user.id if user else None,
        )
    except Exception as e:
        logging.warning(f"Voice transcription failed: {e}")
        await voice_status.clear()
        if track is not None:
            await finish_track(
                track,
                status="error",
                error=str(e),
                latency_ms=int((time.perf_counter() - whisper_started) * 1000),
                model=model,
            )
        await storage.add_tool(
            request_id=track.request_id if track is not None else None,
            user_id=user.id if user else None,
            chat_id=chat_id,
            tool="whisper",
            provider="groq",
            model=WHISPER_MODEL,
            args_preview="(голосовое)",
            status="error",
            latency_ms=int((time.perf_counter() - whisper_started) * 1000),
            error=str(e),
        )
        if not private:
            await log_group_event(message, "(голосовое, не удалось расшифровать)")
        if private or is_reply_to_bot(message):
            await reply_any(message, f"⚠️ Не удалось расшифровать голосовое: <code>{esc(friendly_ai_error(e))}</code>")
        return
    finally:
        if path:
            try:
                os.unlink(path)
            except Exception:
                pass

    whisper_ms = int((time.perf_counter() - whisper_started) * 1000)
    await voice_status.clear()
    await storage.add_tool(
        request_id=track.request_id if track is not None else None,
        user_id=user.id if user else None,
        chat_id=chat_id,
        tool="whisper",
        provider="groq",
        model=WHISPER_MODEL,
        args_preview="(голосовое)",
        status="ok" if transcript else "error",
        latency_ms=whisper_ms,
        error="" if transcript else "empty transcript",
    )

    if not transcript:
        if track is not None:
            await finish_track(
                track,
                status="error",
                error="empty transcript",
                latency_ms=whisper_ms,
                model=model,
            )
        if not private:
            await log_group_event(message, "(голосовое, не удалось распознать)")
        if private or is_reply_to_bot(message):
            await reply_any(message, "🤔 Не удалось распознать голосовое.")
        return

    addressed = private or is_reply_to_bot(message) or starts_with_trigger(transcript)
    if not addressed:
        await log_group_event(message, f"(голосовое, расшифровка): {transcript}")
        # В неадресованных сообщениях запроса нет, но Whisper уже вызван —
        # фиксируем его как отдельный вызов модели.
        await storage.add_call(
            request_id=None,
            user_id=user.id,
            chat_id=chat_id,
            provider="groq",
            model=WHISPER_MODEL,
            latency_ms=whisper_ms,
        )
        return

    cleaned = strip_triggers(transcript) if starts_with_trigger(transcript) else transcript
    if not cleaned:
        cleaned = "реши подробно" if private else "(обратился без вопроса)"
    _media_cache[(chat_id, message.message_id)] = cleaned

    if not private:
        await log_group_event(message, f"(голосовое, расшифровка): {cleaned}")

    if not private and is_on_cooldown(message):
        # Whisper уже отработал, поэтому фиксируем вызов даже без ответа.
        await storage.add_call(
            request_id=None,
            user_id=user.id,
            chat_id=chat_id,
            provider="groq",
            model=WHISPER_MODEL,
            latency_ms=whisper_ms,
        )
        return

    if not private:
        track = await begin_request(
            message,
            kind="voice",
            prompt=cleaned,
            model=model,
        )
        await storage.add_call(
            request_id=track.request_id,
            user_id=user.id,
            chat_id=chat_id,
            provider="groq",
            model=WHISPER_MODEL,
            latency_ms=whisper_ms,
        )
    else:
        await storage.update_request_preview(track.request_id, cleaned)
        # Журнал событий берёт текст из track.prompt, а не из превью запроса.
        # Обновляем его расшифровкой (с обрезкой), иначе в логе останется
        # безликое «(голосовое)».
        if track is not None:
            track.prompt = cleaned[:200] + ("…" if len(cleaned) > 200 else "")
    quote, media_desc = await build_reply_block(
        message, need_media=True, track=track, provider=provider_of(model)
    )
    label = "" if private else f"{display_user(user)}: "
    entry = f"{label}{quote}(голосовое, расшифровка, возможны ошибки): {cleaned}"
    await add_to_history(chat_id, "user", entry)

    turn = Turn(
        message=message,
        chat_id=chat_id,
        is_private=private,
        user_text=cleaned,
        history_entry=entry,
        model=model,
        section=voice_section,
        track=track,
    )

    logging.info(f"[{chat_id}] ГОЛОС | model={model} | {cleaned[:80]}")
    async with chat_lock(chat_id):
        await run_ai(turn)


# ============================================================
# ТЕКСТ
# ============================================================


async def handle_private_text(message: Message) -> None:
    if is_on_cooldown(message):
        return

    text = (message.text or "").strip()
    if not text:
        return

    chat_id = message.chat.id
    user = message.from_user
    if user is None or not is_allowed_user(user.id):
        return
    model = await resolve_model(user.id, True)
    if not model:
        await notify_pool_exhausted(message, user_section(user.id))
        return
    info = MODEL_REGISTRY.get(normalize_model_key(model)) or {}
    section = info.get("section", studio.FREE)
    is_image_model = info.get("kind") == "image"

    urls = (
        [] if is_image_model or not DOCUMENTS_SUPPORTED
        else extract_urls(message)
    )
    request_kind = "image" if is_image_model else ("link" if urls else "text")
    track = await begin_request(
        message, kind=request_kind, prompt=text, model=model
    )

    # Документ из прошлого сообщения нужен, когда контекст выключен или
    # пользователь отвечает на сам файл.
    extra_entries = await cached_document_entries(
        message, include_last=(not urls and not user_context(user.id))
    )

    link_blocks: list[str] = []
    link_ok = 0
    if urls:
        link_status = Status(message, enabled=True)
        await link_status.show("🔍 Открываю ссылку…", force=True)
        try:
            link_blocks, link_ok = await read_link_blocks(urls)
        finally:
            await link_status.clear()

    question = strip_triggers(text)
    if urls:
        question = strip_urls(question, urls)

    if urls and not question:
        # Ссылка без вопроса: сохраняем текст и ждём вопрос.
        combined = "\n\n".join(link_blocks)
        cache_source(chat_id, message.message_id, urls[0], combined)
        await add_to_history(chat_id, "user", combined)
        if link_ok:
            await reply_any(
                message,
                "✅ Прочитал ссылку. Спроси что-нибудь по содержимому.",
            )
        else:
            await reply_any(
                message,
                "⚠️ Не удалось прочитать ссылку: сайт мог закрыться, "
                "требовать вход или блокировать бота.",
            )
        await finish_track(
            track,
            status="ok" if link_ok else "error",
            error="" if link_ok else "link read failed",
            model=model,
        )
        return

    if link_blocks and link_ok:
        # Ссылка с вопросом: текст тоже сохраняем для следующих вопросов.
        cache_source(
            chat_id, message.message_id, urls[0], "\n\n".join(link_blocks)
        )

    quote, media_desc = await build_reply_block(
        message, need_media=True, track=track, provider=provider_of(model)
    )
    entry_core = question or text
    parts = [f"{quote}{entry_core}".strip()]
    if link_blocks:
        parts.append("\n\n".join(link_blocks))
    entry = "\n\n".join(part for part in parts if part)
    await add_to_history(chat_id, "user", entry)

    turn = Turn(
        message=message,
        chat_id=chat_id,
        is_private=True,
        user_text=entry_core,
        history_entry=entry,
        extra_entries=extra_entries,
        model=model,
        section=section,
        track=track,
    )
    logging.info(f"[{chat_id}] ЛС | model={model} | {entry_core[:100]}")
    async with chat_lock(chat_id):
        await run_ai(turn)


async def handle_group_text(message: Message) -> None:
    chat_id = message.chat.id
    text = message.text or ""
    user = message.from_user

    if not is_whitelisted(chat_id):
        if is_addressed(message, text) and can_send_fallback(chat_id):
            await message.reply(FALLBACK_TEXT)
        return

    # В белых группах логируем каждое сообщение отдельно.
    await log_group_event(message, text)

    addressed = is_addressed(message, text)

    if not addressed:
        quote, _ = await build_reply_block(message, need_media=False)
        await add_to_history(chat_id, "user", f"{display_user(user)}: {quote}{text}")
        return

    if is_on_cooldown(message):
        return

    group_model = await resolve_model(user.id if user else None, False)
    if not group_model:
        await notify_pool_exhausted(message, studio.FREE)
        return
    info = MODEL_REGISTRY.get(normalize_model_key(group_model)) or {}
    is_image_model = info.get("kind") == "image"

    urls = (
        [] if is_image_model or not DOCUMENTS_SUPPORTED
        else extract_urls(message)
    )
    track = await begin_request(
        message,
        kind=(
            "image"
            if is_image_model
            else ("link" if urls else "group_request")
        ),
        prompt=text,
        model=group_model,
    )

    quote, media_desc = await build_reply_block(message, need_media=True)
    extra_entries = await cached_document_entries(message)

    link_blocks: list[str] = []
    link_ok = 0
    if urls:
        link_status = Status(message, enabled=True)
        await link_status.show("🔍 Открываю ссылку…", force=True)
        try:
            link_blocks, link_ok = await read_link_blocks(urls)
        finally:
            await link_status.clear()

    cleaned = strip_triggers(text)
    if urls:
        cleaned = strip_urls(cleaned, urls)

    if urls and not cleaned:
        combined = "\n\n".join(link_blocks)
        cache_source(chat_id, message.message_id, urls[0], combined)
        await add_to_history(
            chat_id, "user", f"{display_user(user)}: {combined}"
        )
        if link_ok:
            await reply_any(
                message,
                "✅ Прочитал ссылку. Спроси что-нибудь по содержимому.",
            )
        else:
            await reply_any(
                message,
                "⚠️ Не удалось прочитать ссылку: сайт мог закрыться, "
                "требовать вход или блокировать бота.",
            )
        await finish_track(
            track,
            status="ok" if link_ok else "error",
            error="" if link_ok else "link read failed",
            model=group_model,
        )
        return

    if link_blocks and link_ok:
        # Ссылка с вопросом: текст сохраняем для следующих вопросов.
        cache_source(
            chat_id, message.message_id, urls[0], "\n\n".join(link_blocks)
        )

    entry_text = cleaned or "(обратился без вопроса)"
    if not cleaned:
        cleaned = "реши подробно"
    parts = [f"{display_user(user)}: {quote}{entry_text}".strip()]
    if link_blocks:
        parts.append("\n\n".join(link_blocks))
    entry = "\n\n".join(part for part in parts if part)
    await add_to_history(chat_id, "user", entry)

    logging.info(f"{display_user(user)} | {text[:100]}")

    turn = Turn(
        message=message,
        chat_id=chat_id,
        is_private=False,
        user_text=cleaned,
        history_entry=entry,
        extra_entries=extra_entries,
        model=group_model,
        section=studio.FREE,
        track=track,
    )
    # В группах живой статус — только для документов и ссылок.
    turn.status.enabled = bool(urls) or bool(extra_entries)
    async with chat_lock(chat_id):
        await run_ai(turn)


@dp.message(F.text)
async def on_text(message: Message):
    user = message.from_user
    if not user or user.is_bot:
        return
    if await maybe_admin_input(message):
        return
    if is_private(message):
        await handle_private_text(message)
    else:
        await handle_group_text(message)


# ============================================================
# ПРОЧИЕ СООБЩЕНИЯ
# ============================================================


async def log_other(message: Message) -> None:
    placeholder = media_placeholder(message)
    if not placeholder:
        return
    caption = f" (подпись: {message.caption[:200]})" if message.caption else ""
    if is_private(message):
        await add_to_history(message.chat.id, "user", f"{placeholder}{caption}")
    elif is_whitelisted(message.chat.id):
        await add_to_history(
            message.chat.id,
            "user",
            f"{display_user(message.from_user)}: {placeholder}{caption}",
        )
        await log_group_event(message, f"{placeholder}{caption}")


@dp.message()
async def on_other(message: Message):
    user = message.from_user
    if not user or user.is_bot:
        return
    if await maybe_admin_input(message):
        return
    if (
        not is_private(message)
        and not is_whitelisted(message.chat.id)
        and is_reply_to_bot(message)
        and can_send_fallback(message.chat.id)
    ):
        await message.reply(FALLBACK_TEXT)
        return
    await log_other(message)


# ============================================================
# ЗАПУСК
# ============================================================


GROUP_COMMANDS = [
    BotCommand(command="start", description="Приветствие"),
    BotCommand(command="info", description="Инфо обо мне и моделях"),
    BotCommand(command="clear", description="Очистить контекст чата"),
    BotCommand(command="profile", description="Профиль и статистика"),
]
PRIVATE_COMMANDS = [
    BotCommand(command="start", description="Приветствие"),
    BotCommand(command="info", description="Инфо обо мне и моделях"),
    BotCommand(command="models", description="Модели и режимы"),
    BotCommand(command="app", description="Код для входа в приложение"),
    BotCommand(command="appreset", description="Закрыть все входы в приложение"),
    BotCommand(command="profile", description="Профиль и лимиты"),
    BotCommand(command="clear", description="Очистить контекст чата"),
]
BASE_COMMANDS = GROUP_COMMANDS


async def refresh_user_commands(user_id: int) -> None:
    commands = list(PRIVATE_COMMANDS)
    if int(user_id) == OWNER_ID:
        commands.append(BotCommand(command="admin", description="Админ-панель"))
    try:
        await bot.set_my_commands(
            commands, scope=BotCommandScopeChat(chat_id=int(user_id))
        )
    except Exception as e:
        logging.info(f"set commands for {user_id} skipped: {e}")


async def set_commands() -> None:
    await bot.set_my_commands(GROUP_COMMANDS, scope=BotCommandScopeDefault())
    await bot.set_my_commands(PRIVATE_COMMANDS, scope=BotCommandScopeAllPrivateChats())
    await refresh_user_commands(OWNER_ID)


async def load_runtime_state() -> None:
    await storage.connect()
    groups = await storage.load_groups()
    _groups_cache.clear()
    _groups_cache.update(groups)
    ALLOWED_GROUPS.clear()
    ALLOWED_GROUPS.update(groups.keys())

    blacklist = await storage.load_blacklist()
    _dm_blacklist.clear()
    _dm_blacklist.update(blacklist)

    grants = await storage.load_grants()
    _grants.clear()
    _grants.update(grants)

    allowed_users = await storage.load_allowed_users()
    ALLOWED_USERS.clear()
    ALLOWED_USERS.update(int(uid) for uid in allowed_users)
    _allowed_users_cache.clear()
    _allowed_users_cache.update({int(uid): info for uid, info in allowed_users.items()})

    known_users = await storage.load_known_users()
    _known_users.clear()
    _known_users.update(known_users)
    _user_names.clear()
    for uid, info in known_users.items():
        _user_names[int(uid)] = {
            "user_id": int(uid),
            "username": info.get("username") or "",
            "full_name": info.get("full_name") or "",
        }

    settings = await storage.load_user_settings()
    _user_settings.clear()
    _user_settings.update(settings)

    contexts = await storage.load_contexts()
    _history.clear()
    for chat_id, messages in contexts.items():
        if isinstance(messages, list):
            _trim_history(messages)
            _history[int(chat_id)] = messages

    # Живой каталог моделей: Pollinations / Groq / Gemini / OpenRouter.
    # Cloudflare Workers AI — проверенный фиксированный список Free-плана.
    catalog = await studio.refresh_catalog()
    rebuild_model_registry(catalog)

    # Диагностика деплоя: если семейства нет в каталоге, оно не появится
    # в /models даже при настроенном коде. В Render видно в логах.
    paid_families = studio.families(studio.PAID)
    logging.info(f"Платные семейства: {paid_families}")
    if "octava" not in paid_families:
        logging.warning(
            "Семейство octava скрыто: моделей нет в каталоге. "
            "Проверь переменную окружения OCTAVA_API."
        )
    if "zexkora" not in paid_families:
        logging.warning(
            "Семейство zexkora скрыто: моделей нет в каталоге. "
            "Проверь переменную окружения ZEXKORA_API."
        )

    logging.info(
        f"Загружено: групп={len(_groups_cache)}, ЛС в блоке={len(_dm_blacklist)}, "
        f"доступов={len(_grants)}, whitelist={len(ALLOWED_USERS)}, "
        f"настроек={len(_user_settings)}, контекстов={len(_history)}, "
        f"моделей={len(MODEL_REGISTRY)} (каталог: {studio.CATALOG_SOURCE})"
    )


def _provider_ready(name: str) -> bool:
    """Настроен ли провайдер: есть клиент и API-ключ."""
    if name == "groq":
        return bool(GROQ_API_KEY)
    client = PROVIDER_CLIENTS.get(name)
    return bool(client is not None and getattr(client, "configured", False))


async def health_server() -> None:
    try:
        from aiohttp import web
    except Exception as e:
        logging.warning(f"aiohttp недоступен, health server выключен: {e}")
        return

    async def health(_request):
        return web.json_response(
            {
                "status": "ok",
                "build": APP_BUILD,
                "uptime": format_uptime(),
                "models": len(PREMIUM_MODELS),
                "gateway": bool(gateway_client.configured),
                "paid_families": studio.families(studio.PAID),
                "octava": _provider_ready("octava"),
                "zexkora": _provider_ready("zexkora"),
                "tokenwave": _provider_ready("tokenwave"),
                "storage": "postgres" if storage.available else "memory",
                "rich": RICH_SUPPORTED,
            }
        )

    try:
        app = web.Application(client_max_size=24 * 1024 * 1024)
        app.middlewares.append(_api_cookie_guard)
        app.router.add_get("/health", health)
        app.router.add_get("/", health)
        # API мобильного приложения и сайта. Настройки и чаты общие:
        # сервер хранит их и отдаёт на любое устройство после входа.
        app.router.add_post("/api/auth/pair", _api_pair)
        app.router.add_post("/api/auth/cookie", _api_auth_cookie)
        app.router.add_post("/api/auth/logout", _api_logout)
        app.router.add_post("/api/auth/logout-all", _api_logout_all)
        app.router.add_get("/api/sessions", _api_sessions)
        app.router.add_delete("/api/sessions/{id}", _api_session_delete)
        app.router.add_get("/api/memories", _api_memories)
        app.router.add_post("/api/memories", _api_memory_add)
        app.router.add_post("/api/format", _api_format)
        app.router.add_delete("/api/memories", _api_memories_clear)
        app.router.add_delete("/api/memories/{id}", _api_memory_delete)
        app.router.add_get("/api/me", _api_me)
        app.router.add_get("/api/models", _api_models)
        app.router.add_get("/api/settings", _api_settings)
        app.router.add_post("/api/settings", _api_settings_save)
        app.router.add_get("/api/stats", _api_stats)
        app.router.add_post("/api/sync", _api_sync)
        app.router.add_post("/api/attachments", _api_attachment_upload)
        app.router.add_get("/api/attachments/{id}", _api_attachment_get)
        app.router.add_post("/api/chat", _api_chat)
        app.router.add_post("/api/image", _api_image)
        runner = web.AppRunner(app)
        await runner.setup()
        port = int(os.environ.get("PORT", "8080"))
        site = web.TCPSite(runner, "0.0.0.0", port)
        await site.start()
        logging.info(f"Health server запущен на порту {port}")
    except Exception as e:
        logging.error(f"Health server error: {e}")


async def main() -> None:
    global BOT_ID, BOT_USERNAME

    # Health server поднимаем сразу: Render ждёт открытый порт, не дожидаясь Telegram.
    tasks = []
    if os.getenv("PORT"):
        tasks.append(asyncio.create_task(health_server()))

    me = await bot.get_me()
    BOT_ID = me.id
    BOT_USERNAME = me.username or ""
    logging.info(f"Бот запущен: @{BOT_USERNAME} (id={BOT_ID})")
    logging.info(f"Build: {APP_BUILD}")
    logging.info(f"Chat: {CHAT_MODEL} (Groq), fast: {FAST_MODEL}")
    logging.info(
        f"Шлюз: {len(PREMIUM_MODELS)} "
        f"{plural_ru(len(PREMIUM_MODELS), 'модель', 'модели', 'моделей')}, "
        f"{'настроен' if gateway_client.configured else 'нет GATEWAY_API'}"
    )
    logging.info(f"Vision: {VISION_MODEL} (Gemini), fallback: {GROQ_VISION_MODEL} (Groq)")
    logging.info(f"Voice: {WHISPER_MODEL} (Groq)")
    logging.info("Search: Tavily + DDG fallback")

    await load_runtime_state()
    dp.message.outer_middleware(DMBlacklistMiddleware())

    logging.info(f"Allowed groups: {sorted(ALLOWED_GROUPS)}")

    try:
        await set_commands()
    except Exception:
        logging.exception("set_commands failed")
    try:
        await bot.delete_webhook(drop_pending_updates=True)
    except Exception:
        logging.exception("delete_webhook failed")
    try:
        # Раньше тут висела кнопка «Админка» (Mini App). Возвращаем обычное
        # меню команд — иначе Telegram продолжает показывать кнопку.
        await bot.set_chat_menu_button(menu_button=MenuButtonCommands())
        await bot.set_chat_menu_button(
            chat_id=OWNER_ID, menu_button=MenuButtonCommands()
        )
        logging.info("Menu button reset to commands")
    except Exception:
        logging.exception("set_chat_menu_button failed")

    tasks.append(asyncio.create_task(balances_loop()))
    tasks.append(asyncio.create_task(dp.start_polling(bot)))
    try:
        await asyncio.gather(*tasks)
    finally:
        try:
            await http_client.aclose()
        except Exception:
            pass
        await storage.close()


if __name__ == "__main__":
    asyncio.run(main())
