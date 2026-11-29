"""Премиум-иконки Telegram (custom emoji) для всех исходящих сообщений.

Идея: единая точка перехвата — ``BaseSession.make_request``. Перед отправкой
любого метода мы:

* превращаем обычные эмодзи в ``<tg-emoji emoji-id="...">эмодзи</tg-emoji>``
  (только для HTML-сообщений);
* выносим эмодзи из текста inline-кнопок в ``icon_custom_emoji_id`` и
  добавляем цвет (``style``) там, где это уместно.

Если владелец бота потерял Premium и Telegram отклоняет custom emoji,
сессия автоматически повторяет запрос без иконок — обычными эмодзи.

Модуль намеренно не импортирует ``bot.py`` (без циклических зависимостей).
"""

from __future__ import annotations

import logging
import re

from aiogram.client.default import Default
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import (
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from premium_emoji_data import EMOJI_MAP

logger = logging.getLogger(__name__)

# ============================================================
# СОСТОЯНИЕ
# ============================================================

_premium_enabled = True
_disable_reason: str | None = None


def is_enabled() -> bool:
    return _premium_enabled


def set_enabled(value: bool, reason: str | None = None) -> None:
    """Ручное управление (например, из настроек или тестов)."""
    global _premium_enabled, _disable_reason
    _premium_enabled = bool(value)
    _disable_reason = reason
    logger.info("premium emoji: %s%s", "on" if value else "off",
                f" ({reason})" if reason else "")


def _disable_after_error(error: Exception) -> None:
    global _premium_enabled, _disable_reason
    if _premium_enabled:
        _disable_reason = str(error)[:200]
        _premium_enabled = False
        logger.warning(
            "Премиум-эмодзи отключены: Telegram отклонил custom emoji (%s). "
            "Дальше шлём обычные эмодзи.",
            _disable_reason,
        )


# ============================================================
# РАЗМЕТКА: ТЕКСТ
# ============================================================

# Ключи — эмодзи без VS16. VS16 (U+FE0F) разрешаем опционально после каждого.
_KEYS = sorted(EMOJI_MAP, key=len, reverse=True)
_EMOJI_RE = re.compile("|".join(re.escape(k) + "\ufe0f?" for k in _KEYS))

# Внутри этих тегов custom emoji недопустимы/нежелательны.
_TAG_RE = re.compile(r"<[^>]+>")
_SKIP_TAGS = {"code", "pre", "tg-emoji", "a"}


def _tag_info(tag: str) -> tuple[str, bool, bool]:
    inner = tag[1:-1].strip()
    selfclose = inner.endswith("/")
    if selfclose:
        inner = inner[:-1].strip()
    closing = inner.startswith("/")
    if closing:
        inner = inner[1:].strip()
    name = re.split(r"[\s/>]", inner, 1)[0].lower()
    return name, closing, selfclose


def _replace_emoji(segment: str) -> str:
    def repl(match: re.Match[str]) -> str:
        emoji = match.group(0)
        key = emoji.replace("\ufe0f", "")
        entry = EMOJI_MAP.get(key)
        if not entry:
            return emoji
        emoji_id, fallback = entry
        return '<tg-emoji emoji-id="%s">%s</tg-emoji>' % (emoji_id, fallback)

    return _EMOJI_RE.sub(repl, segment)


def premiumize_html(text: str) -> str:
    """Заменяет обычные эмодзи на ``<tg-emoji>``, не трогая код/ссылки."""
    if not text or not _premium_enabled or "<tg-emoji" in text:
        # Если тег уже есть — считаем текст подготовленным и не рискуем
        # вложенными тегами. Внешний вид уже правильный.
        return text

    out: list[str] = []
    pos = 0
    skip = 0

    for match in _TAG_RE.finditer(text):
        chunk = text[pos:match.start()]
        if chunk:
            out.append(chunk if skip else _replace_emoji(chunk))

        tag = match.group(0)
        name, closing, selfclose = _tag_info(tag)
        if not selfclose and name in _SKIP_TAGS:
            if closing:
                skip = max(0, skip - 1)
            else:
                skip += 1
        out.append(tag)
        pos = match.end()

    tail = text[pos:]
    if tail:
        out.append(tail if skip else _replace_emoji(tail))
    return "".join(out)


# ============================================================
# РАЗМЕТКА: КНОПКИ
# ============================================================

_TRASH_ICON = EMOJI_MAP["🗑"][0]
_CHECK_ICON = EMOJI_MAP["✅"][0]
_NAV_ICONS = {
    EMOJI_MAP["◀"][0],  # ⬅
    EMOJI_MAP["▶"][0],  # ➡
    EMOJI_MAP["🏠"][0],
    EMOJI_MAP["🔄"][0],
}

_DANGER_WORDS = ("удал", "очист", "заблок", "стереть", "выйти")
_NAV_WORDS = (
    "назад",
    "меню",
    "обновить",
    "разделы",
    "семействам",
    "фильтры",
    "далее",
    "к запросам",
    "сегодня",
    "7 дней",
    "всё",
)


def _pick_style(button, text: str, icon: str | None, active: bool = False) -> str | None:
    low = (text or "").lower()
    callback = (getattr(button, "callback_data", "") or "").lower()

    # 1) Опасные действия — всегда красные (важнее «активности»).
    if (
        icon == _TRASH_ICON
        or any(word in low for word in _DANGER_WORDS)
        or callback.endswith(":clear")
        or callback.endswith(":cleanup")
        or callback.startswith("adm:gdel")
        or callback.startswith("adm:bldel")
        or callback.startswith("adm:wldel")
    ):
        return "danger"

    # 2) Активная/выбранная кнопка (✅ или «•») — зелёная.
    #    Это красит активную вкладку (Модели/Режимы), активный раздел
    #    (Free/Paid) и включённые тумблеры.
    if active or icon == _CHECK_ICON:
        return "success"

    # 3) Навигация и неактивные вкладки/разделы — синие.
    if (
        icon in _NAV_ICONS
        or (text or "").strip() in ("←", "→")
        or (text or "").strip().startswith(("← ", "→ "))
        or any(word in low for word in _NAV_WORDS)
        or callback.startswith("models:tab:")
        or callback.startswith("models:sec:")
        or callback.startswith("adm:main")
    ):
        return "primary"

    # Сохраняем явно заданный цвет, если он был.
    return getattr(button, "style", None)


def _premiumize_button(button):
    text = getattr(button, "text", "") or ""
    matches = list(_EMOJI_RE.finditer(text))
    if not matches:
        # Навигационные стрелки — обычные символы, не эмодзи. Красим их
        # в «синий», чтобы они не выбивались из остальной навигации.
        stripped = text.strip()
        if stripped in ("←", "→") or stripped.startswith(("← ", "→ ")):
            style = _pick_style(button, text, None)
            if style != getattr(button, "style", None):
                return button.model_copy(update={"style": style}), True
        return button, False

    first_key = matches[0].group(0).replace("\ufe0f", "")
    icon = EMOJI_MAP.get(first_key, (None, None))[0]
    if not icon:
        return button, False

    stripped = _EMOJI_RE.sub("", text)
    stripped = re.sub(r"[ \t]{2,}", " ", stripped).strip()

    if not stripped:
        # Кнопка состояла только из эмодзи → делаем чисто иконочную.
        stripped = "\u00a0"

    # Активная вкладка помечается «•», выбранный раздел/тумблер — «✅».
    active = ("✅" in text) or ("•" in text)
    style = _pick_style(button, stripped, icon, active)
    new_button = button.model_copy(
        update={
            "text": stripped,
            "icon_custom_emoji_id": icon,
            "style": style,
        }
    )
    return new_button, True


def premiumize_markup(markup) -> tuple[object, bool]:
    """Возвращает (новая клавиатура, изменилась ли она)."""
    if markup is None:
        return markup, False

    if isinstance(markup, InlineKeyboardMarkup):
        changed = False
        rows = []
        for row in markup.inline_keyboard:
            new_row = []
            for button in row:
                new_button, did = _premiumize_button(button)
                changed = changed or did
                new_row.append(new_button)
            rows.append(new_row)
        if not changed:
            return markup, False
        return InlineKeyboardMarkup(inline_keyboard=rows), True

    if isinstance(markup, ReplyKeyboardMarkup):
        changed = False
        rows = []
        for row in markup.keyboard:
            new_row = []
            for button in row:
                if isinstance(button, KeyboardButton):
                    new_button, did = _premiumize_button(button)
                    changed = changed or did
                    new_row.append(new_button)
                else:
                    new_row.append(button)
            rows.append(new_row)
        if not changed:
            return markup, False
        return markup.model_copy(update={"keyboard": rows}), True

    return markup, False


# ============================================================
# МЕТОДЫ API
# ============================================================


def _effective_parse_mode(bot, method) -> object:
    mode = getattr(method, "parse_mode", None)
    if isinstance(mode, Default):
        try:
            return bot.default[mode.name]
        except Exception:  # pragma: no cover - защита от смены API aiogram
            return None
    return mode


def _is_html(mode) -> bool:
    return str(mode).strip().upper() == "HTML"


def premiumize_method(bot, method) -> tuple[object, bool]:
    """Возвращает (метод, изменён ли). Метод может быть копией."""
    if not _premium_enabled:
        return method, False

    updates: dict[str, object] = {}

    # --- обычный текст ---
    text = getattr(method, "text", None)
    if isinstance(text, str) and text:
        html_mode = _is_html(_effective_parse_mode(bot, method))
        if html_mode and not getattr(method, "entities", None):
            new_text = premiumize_html(text)
            if new_text != text:
                updates["text"] = new_text

    # --- подпись к медиа ---
    caption = getattr(method, "caption", None)
    if isinstance(caption, str) and caption:
        html_mode = _is_html(_effective_parse_mode(bot, method))
        if html_mode and not getattr(method, "caption_entities", None):
            new_caption = premiumize_html(caption)
            if new_caption != caption:
                updates["caption"] = new_caption

    # --- Rich-сообщения (html всегда) ---
    rich = getattr(method, "rich_message", None)
    if rich is not None:
        html_text = getattr(rich, "html", None)
        if isinstance(html_text, str) and html_text:
            new_html = premiumize_html(html_text)
            if new_html != html_text:
                try:
                    updates["rich_message"] = rich.model_copy(
                        update={"html": new_html}
                    )
                except Exception:  # pragma: no cover
                    pass

    # --- клавиатуры ---
    markup = getattr(method, "reply_markup", None)
    if markup is not None:
        new_markup, changed = premiumize_markup(markup)
        if changed:
            updates["reply_markup"] = new_markup

    if not updates:
        return method, False

    try:
        return method.model_copy(update=updates), True
    except Exception:  # pragma: no cover
        logger.exception("premiumize_method: не удалось скопировать метод %s", type(method).__name__)
        return method, False


_PREMIUM_ERROR_HINTS = (
    "custom emoji",
    "custom_emoji",
    "custom-emoji",
    "tg-emoji",
    "premium emoji",
    "custom emoji identifier",
    "icon_custom_emoji",
)


# ============================================================
# СЕССИЯ
# ============================================================


class PremiumSession(AiohttpSession):
    """AiohttpSession, который Premium-ит исходящие сообщения и умеет откат."""

    async def make_request(self, bot, method, timeout=None):
        if not _premium_enabled:
            return await super().make_request(bot, method, timeout)

        prepared, changed = premiumize_method(bot, method)
        if not changed:
            return await super().make_request(bot, method, timeout)

        try:
            return await super().make_request(bot, prepared, timeout)
        except TelegramBadRequest as error:
            message = str(error).lower()
            if any(hint in message for hint in _PREMIUM_ERROR_HINTS):
                _disable_after_error(error)
                # Повторяем исходный метод: обычные эмодзи, без иконок и цветов.
                return await super().make_request(bot, method, timeout)
            if "style" in message:
                # Цвет кнопки не приняли — шлём без него, Premium не отключаем.
                logger.warning("Telegram отклонил style кнопки: повтор без Premium. %s", error)
                return await super().make_request(bot, method, timeout)
            raise