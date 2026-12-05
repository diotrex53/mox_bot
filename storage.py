"""Хранилище бота: Neon Postgres (asyncpg) с fallback в память.

Все методы намеренно не бросают исключения наружу: бот должен продолжать
работать, даже если база временно недоступна. Ошибки только логируются.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any

try:
    import asyncpg
except Exception:  # pragma: no cover - локальный запуск без asyncpg
    asyncpg = None

MSK = timezone(timedelta(hours=3))
DEFAULT_GROUP_ID = -1002495961136
DB_LIMIT_BYTES = 1024 ** 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS bot_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS allowed_groups (
    chat_id BIGINT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    added_by BIGINT,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dm_blacklist (
    user_id BIGINT PRIMARY KEY,
    username TEXT,
    full_name TEXT,
    added_by BIGINT,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Белый список личных сообщений: бот отвечает в ЛС только этим людям.
CREATE TABLE IF NOT EXISTS allowed_users (
    user_id BIGINT PRIMARY KEY,
    username TEXT,
    full_name TEXT,
    added_by BIGINT,
    added_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Кто вообще писал боту: имена и ники для админки и поиска по @username.
CREATE TABLE IF NOT EXISTS known_users (
    user_id BIGINT PRIMARY KEY,
    username TEXT NOT NULL DEFAULT '',
    full_name TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Старые таблицы DeepSeek оставлены для миграции данных.
CREATE TABLE IF NOT EXISTS deepseek_grants (
    user_id BIGINT PRIMARY KEY,
    username TEXT,
    full_name TEXT,
    granted_by BIGINT,
    granted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS deepseek_usage (
    user_id BIGINT NOT NULL,
    day DATE NOT NULL,
    requests INT NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, day)
);

CREATE TABLE IF NOT EXISTS provider_grants (
    user_id BIGINT NOT NULL,
    provider TEXT NOT NULL,
    username TEXT,
    full_name TEXT,
    granted_by BIGINT,
    granted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, provider)
);

CREATE TABLE IF NOT EXISTS usage_daily (
    user_id BIGINT NOT NULL,
    provider TEXT NOT NULL,
    day DATE NOT NULL,
    requests INT NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, provider, day)
);

CREATE TABLE IF NOT EXISTS user_settings (
    user_id BIGINT PRIMARY KEY,
    model TEXT NOT NULL DEFAULT 'groq',
    rich BOOLEAN NOT NULL DEFAULT TRUE,
    deepthink TEXT NOT NULL DEFAULT 'off',
    search TEXT NOT NULL DEFAULT 'auto',
    length TEXT NOT NULL DEFAULT 'normal',
    agent BOOLEAN NOT NULL DEFAULT FALSE,
    model_free TEXT NOT NULL DEFAULT '',
    model_paid TEXT NOT NULL DEFAULT '',
    model_section TEXT NOT NULL DEFAULT 'free',
    context BOOLEAN NOT NULL DEFAULT TRUE,
    footer BOOLEAN NOT NULL DEFAULT TRUE,
    footer_parts TEXT NOT NULL DEFAULT '',
    temperature REAL NOT NULL DEFAULT 0.7,
    custom_prompt TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS contexts (
    chat_id BIGINT PRIMARY KEY,
    messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    message_count INT NOT NULL DEFAULT 0,
    char_count INT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS requests (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id BIGINT,
    username TEXT,
    chat_id BIGINT,
    chat_type TEXT,
    kind TEXT NOT NULL,
    is_request BOOLEAN NOT NULL DEFAULT TRUE,
    model TEXT,
    prompt_preview TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    error TEXT,
    latency_ms INT,
    tools TEXT,
    request_ref TEXT
);

CREATE INDEX IF NOT EXISTS idx_requests_created ON requests (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_requests_user ON requests (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_requests_model ON requests (model, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_requests_kind ON requests (kind, created_at DESC);

CREATE TABLE IF NOT EXISTS model_calls (
    id BIGSERIAL PRIMARY KEY,
    request_id BIGINT REFERENCES requests(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id BIGINT,
    chat_id BIGINT,
    provider TEXT,
    model TEXT,
    prompt_tokens INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    reasoning_tokens INT NOT NULL DEFAULT 0,
    cached_tokens INT NOT NULL DEFAULT 0,
    total_tokens INT NOT NULL DEFAULT 0,
    credit DOUBLE PRECISION NOT NULL DEFAULT 0,
    latency_ms INT,
    status TEXT NOT NULL DEFAULT 'ok',
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_calls_created ON model_calls (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_calls_model ON model_calls (model, created_at DESC);

CREATE TABLE IF NOT EXISTS tool_calls (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id BIGINT REFERENCES requests(id) ON DELETE SET NULL,
    user_id BIGINT,
    chat_id BIGINT,
    tool TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    args_preview TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    latency_ms INT,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_tools_created ON tool_calls (created_at DESC);

CREATE TABLE IF NOT EXISTS admin_actions (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    admin_id BIGINT,
    action TEXT NOT NULL,
    details TEXT
);

-- Журнал всех событий бота: запросы, медиа, картинки, админ-действия.
-- Это отдельная лента для экрана «Логи», не связанная с requests/model_calls.
CREATE TABLE IF NOT EXISTS events (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    user_id BIGINT,
    username TEXT,
    chat_id BIGINT,
    kind TEXT NOT NULL,
    model TEXT,
    text TEXT,
    tokens INT NOT NULL DEFAULT 0,
    latency_ms INT,
    status TEXT NOT NULL DEFAULT 'ok',
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_created ON events (created_at DESC);

-- Чаты приложения и сайта. Источник истины — сервер: клиенты держат
-- локальный кэш и синхронизируются по sync_ts.
CREATE TABLE IF NOT EXISTS app_conversations (
    user_id BIGINT NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    pinned BOOLEAN NOT NULL DEFAULT FALSE,
    deleted BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    sync_ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, id)
);

CREATE INDEX IF NOT EXISTS idx_app_conversations_sync
    ON app_conversations (user_id, sync_ts);

CREATE TABLE IF NOT EXISTS app_messages (
    user_id BIGINT NOT NULL,
    conversation_id TEXT NOT NULL,
    id TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    sync_ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (user_id, conversation_id, id)
);

CREATE INDEX IF NOT EXISTS idx_app_messages_sync
    ON app_messages (user_id, sync_ts);
CREATE INDEX IF NOT EXISTS idx_app_messages_conv
    ON app_messages (user_id, conversation_id);

-- Вложения (фото). Пока Postgres, позже за той же абстракцией — S3/R2.
CREATE TABLE IF NOT EXISTS app_attachments (
    id TEXT PRIMARY KEY,
    user_id BIGINT NOT NULL,
    mime TEXT NOT NULL DEFAULT 'image/jpeg',
    size INT NOT NULL DEFAULT 0,
    data BYTEA NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_app_attachments_user
    ON app_attachments (user_id, created_at DESC);

-- Входы в приложение и на сайт. Токен хранится только как SHA-256,
-- поэтому утечка базы не даёт войти. session_id — короткий id для списка
-- «Устройства и входы»; отзыв одной сессии не трогает остальные.
CREATE TABLE IF NOT EXISTS app_sessions (
    token_hash TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id BIGINT NOT NULL,
    device TEXT NOT NULL DEFAULT '',
    platform TEXT NOT NULL DEFAULT '',
    ip TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    seen_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_app_sessions_sid
    ON app_sessions (user_id, session_id);
CREATE INDEX IF NOT EXISTS idx_app_sessions_user
    ON app_sessions (user_id, revoked, seen_at DESC);

-- Долгая память: факты, которые пользователь рассказал о себе. Их видит
-- и Telegram-бот, и приложение, и сайт — контекст у них общий.
CREATE TABLE IF NOT EXISTS app_memories (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    text TEXT NOT NULL,
    norm TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, norm)
);

CREATE INDEX IF NOT EXISTS idx_app_memories_user
    ON app_memories (user_id, created_at DESC);

-- Сжатая история длинных чатов: чтобы старые сообщения не пропадали,
-- когда окно контекста заканчивается.
CREATE TABLE IF NOT EXISTS app_summaries (
    user_id BIGINT NOT NULL,
    conversation_id TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    upto TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, conversation_id)
);
"""

# Миграция старых данных DeepSeek в общие таблицы. После успешного копирования
# старые строки удаляются, чтобы отозванные гранты не возвращались при рестарте.
MIGRATIONS = """
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS length TEXT NOT NULL DEFAULT 'normal';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS agent BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS model_free TEXT NOT NULL DEFAULT '';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS model_paid TEXT NOT NULL DEFAULT '';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS model_section TEXT NOT NULL DEFAULT 'free';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS format TEXT NOT NULL DEFAULT 'on';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS context BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS footer BOOLEAN NOT NULL DEFAULT TRUE;
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS footer_parts TEXT NOT NULL DEFAULT '';
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS temperature REAL NOT NULL DEFAULT 0.7;
ALTER TABLE user_settings ADD COLUMN IF NOT EXISTS custom_prompt TEXT NOT NULL DEFAULT '';
ALTER TABLE tool_calls ADD COLUMN IF NOT EXISTS provider TEXT;
ALTER TABLE tool_calls ADD COLUMN IF NOT EXISTS model TEXT;
ALTER TABLE allowed_groups ADD COLUMN IF NOT EXISTS member_count INT;

INSERT INTO provider_grants (user_id, provider, username, full_name, granted_by, granted_at)
SELECT user_id, 'deepseek', username, full_name, granted_by, granted_at
FROM deepseek_grants
WHERE TRUE
ON CONFLICT (user_id, provider) DO NOTHING;

INSERT INTO usage_daily (user_id, provider, day, requests)
SELECT user_id, 'deepseek', day, requests
FROM deepseek_usage
WHERE TRUE
ON CONFLICT (user_id, provider, day) DO NOTHING;

DELETE FROM deepseek_grants;
DELETE FROM deepseek_usage;
"""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str:
    """Время в ISO-8601 с зоной UTC — так его понимают оба клиента."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return ""


_SECRET_RE = re.compile(
    r"(?i)(sk-[a-z0-9_\-]{8,}|"
    r"(?:api[_ -]?key|bearer|authorization|token)\s*[:=]\s*[a-z0-9_\-\.]{8,})"
)


def _mask_secrets(text: str) -> str:
    """Маскирует только API-ключи. ID и токены-счётчики остаются видимы."""
    return _SECRET_RE.sub("[ключ скрыт]", text or "")


def _char_count(messages: list[dict]) -> int:
    return sum(len(str(m.get("content") or "")) for m in messages)


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except Exception:
        return default


class Storage:
    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = (database_url or "").strip()
        self.pool: Any = None
        self.memory = False

        # Fallback-хранилище
        self._groups: dict[int, dict] = {
            DEFAULT_GROUP_ID: {
                "chat_id": DEFAULT_GROUP_ID,
                "title": "Мудрый Мох",
                "added_at": _now(),
            }
        }
        self._blacklist: dict[int, dict] = {}
        self._allowed: dict[int, dict] = {}
        self._known_users: dict[int, dict] = {}
        self._grants: dict[tuple[int, str], dict] = {}
        self._usage: dict[tuple[int, str, str], int] = {}
        self._user_settings: dict[int, dict] = {}
        self._contexts: dict[int, list[dict]] = {}
        self._requests: list[dict] = []
        self._calls: list[dict] = []
        self._tools: list[dict] = []
        self._actions: list[dict] = []
        self._events: list[dict] = []
        self._settings: dict[str, str] = {}
        self._request_seq = 0
        # Синхронизация чатов (fallback в память, если Postgres недоступен).
        self._app_conversations: dict[tuple[int, str], dict] = {}
        self._app_messages: dict[tuple[int, str, str], dict] = {}
        self._app_attachments: dict[str, dict] = {}
        self._app_sessions: dict[str, dict] = {}
        self._app_memories: dict[tuple[int, str], dict] = {}
        self._app_summaries: dict[tuple[int, str], dict] = {}
        self._memory_seq = 0
        self._sync_clock = _now()

    # ------------------------------------------------------------------
    # Подключение
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        if not self.database_url:
            logging.warning(
                "DATABASE_URL не задан — статистика и контекст будут только в памяти. "
                "Для Neon добавь DATABASE_URL в Render."
            )
            self.memory = True
            return
        if asyncpg is None:
            logging.error("asyncpg не установлен — работаю без Postgres")
            self.memory = True
            return

        try:
            dsn = self.database_url
            # Neon иногда даёт строку с ?sslmode=require&channel_binding=require.
            # asyncpg не понимает channel_binding, а SSL мы задаём отдельно.
            if "?" in dsn:
                dsn = dsn.split("?", 1)[0]
            self.pool = await asyncpg.create_pool(
                dsn,
                min_size=1,
                max_size=5,
                command_timeout=30,
                ssl="require",
                statement_cache_size=0,
            )
            async with self.pool.acquire() as conn:
                await conn.execute(SCHEMA)
                try:
                    await conn.execute(MIGRATIONS)
                except Exception as e:
                    logging.warning(f"Миграция старых данных не удалась: {e}")
                count = await conn.fetchval("SELECT count(*) FROM allowed_groups")
                if not count:
                    await conn.execute(
                        "INSERT INTO allowed_groups (chat_id, title) VALUES ($1, $2) "
                        "ON CONFLICT (chat_id) DO NOTHING",
                        DEFAULT_GROUP_ID,
                        "Мудрый Мох",
                    )
            self.memory = False
            logging.info("Postgres подключён, схема готова")
        except Exception as e:
            logging.exception(f"Postgres connection failed: {e}")
            self.pool = None
            self.memory = True

    async def close(self) -> None:
        if self.pool is not None:
            try:
                await self.pool.close()
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return not self.memory and self.pool is not None

    # ------------------------------------------------------------------
    # Настройки
    # ------------------------------------------------------------------

    async def get_setting(self, key: str, default: str | None = None) -> str | None:
        try:
            if self.available:
                value = await self.pool.fetchval(
                    "SELECT value FROM bot_settings WHERE key = $1", key
                )
                return value if value is not None else default
            return self._settings.get(key, default)
        except Exception as e:
            logging.warning(f"get_setting failed: {e}")
            return default

    async def set_setting(self, key: str, value: str) -> None:
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO bot_settings (key, value) VALUES ($1, $2) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                    key,
                    value,
                )
            else:
                self._settings[key] = value
        except Exception as e:
            logging.warning(f"set_setting failed: {e}")

    async def delete_setting(self, key: str) -> None:
        """Удаляет один ключ. Используется для отзыва токена при выходе."""
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM bot_settings WHERE key = $1", key
                )
            self._settings.pop(key, None)
        except Exception as e:
            logging.warning(f"delete_setting failed: {e}")

    async def delete_user_tokens(self, user_id: int) -> int:
        """Отзывает все токены приложения пользователя (выход со всех устройств)."""
        removed = await self.revoke_user_sessions(user_id)
        value = str(int(user_id))
        try:
            if self.available:
                status = await self.pool.execute(
                    "DELETE FROM bot_settings "
                    "WHERE left(key, 10) = 'app_token:' AND value = $1",
                    value,
                )
                try:
                    removed += int(str(status).split()[-1])
                except Exception:
                    pass
            stale = [
                k
                for k, v in self._settings.items()
                if k.startswith("app_token:") and v == value
            ]
            for key in stale:
                self._settings.pop(key, None)
                removed += 1
        except Exception as e:
            logging.warning(f"delete_user_tokens failed: {e}")
        return removed

    # ------------------------------------------------------------------
    # Сессии приложения и сайта
    # ------------------------------------------------------------------

    async def create_session(
        self,
        user_id: int,
        session_id: str,
        token_hash: str,
        device: str = "",
        platform: str = "",
        ip: str = "",
    ) -> None:
        """Запоминает вход. В базе только хэш токена, не сам токен."""
        user_id = int(user_id)
        session_id = str(session_id)[:64]
        token_hash = str(token_hash)[:128]
        device = str(device or "")[:120]
        platform = str(platform or "")[:40]
        ip = str(ip or "")[:64]
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO app_sessions "
                    "(token_hash, session_id, user_id, device, platform, ip) "
                    "VALUES ($1,$2,$3,$4,$5,$6) "
                    "ON CONFLICT (token_hash) DO UPDATE SET "
                    "device = EXCLUDED.device, platform = EXCLUDED.platform, "
                    "ip = EXCLUDED.ip, seen_at = now(), revoked = FALSE",
                    token_hash,
                    session_id,
                    user_id,
                    device,
                    platform,
                    ip,
                )
            now = _now()
            self._app_sessions[token_hash] = {
                "session_id": session_id,
                "user_id": user_id,
                "device": device,
                "platform": platform,
                "ip": ip,
                "created": now,
                "seen": now,
                "revoked": False,
            }
        except Exception as e:
            logging.warning(f"create_session failed: {e}")

    async def session_user(self, token_hash: str) -> int | None:
        """Пользователь по хэшу токена. Отозванная сессия не пускает."""
        token_hash = str(token_hash or "")[:128]
        if not token_hash:
            return None
        try:
            if self.available:
                row = await self.pool.fetchrow(
                    "SELECT user_id, revoked FROM app_sessions "
                    "WHERE token_hash = $1",
                    token_hash,
                )
                if row is None or row["revoked"]:
                    return None
                return int(row["user_id"])
            item = self._app_sessions.get(token_hash)
            if item is None or item.get("revoked"):
                return None
            return int(item["user_id"])
        except Exception as e:
            logging.warning(f"session_user failed: {e}")
            return None

    async def touch_session(self, token_hash: str) -> None:
        """Отмечает активность входа, чтобы список показывал свежее время."""
        token_hash = str(token_hash or "")[:128]
        if not token_hash:
            return
        try:
            if self.available:
                await self.pool.execute(
                    "UPDATE app_sessions SET seen_at = now() "
                    "WHERE token_hash = $1 AND revoked = FALSE",
                    token_hash,
                )
            item = self._app_sessions.get(token_hash)
            if item is not None and not item.get("revoked"):
                item["seen"] = _now()
        except Exception as e:
            logging.warning(f"touch_session failed: {e}")

    async def list_sessions(
        self,
        user_id: int,
        current_hash: str = "",
    ) -> list[dict]:
        """Активные входы пользователя. current_hash помечает это устройство."""
        user_id = int(user_id)
        current_hash = str(current_hash or "")[:128]
        items: list[dict] = []
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT token_hash, session_id, device, platform, ip, "
                    "created_at, seen_at FROM app_sessions "
                    "WHERE user_id = $1 AND revoked = FALSE "
                    "ORDER BY seen_at DESC LIMIT 50",
                    user_id,
                )
                for row in rows:
                    items.append(
                        {
                            "id": row["session_id"],
                            "device": row["device"] or "",
                            "platform": row["platform"] or "",
                            "ip": row["ip"] or "",
                            "created": _iso(row["created_at"]),
                            "seen": _iso(row["seen_at"]),
                            "current": bool(
                                current_hash
                                and str(row["token_hash"]) == current_hash
                            ),
                        }
                    )
                return items
            for token_hash, item in self._app_sessions.items():
                if item.get("user_id") != user_id or item.get("revoked"):
                    continue
                items.append(
                    {
                        "id": item["session_id"],
                        "device": item.get("device") or "",
                        "platform": item.get("platform") or "",
                        "ip": item.get("ip") or "",
                        "created": _iso(item.get("created")),
                        "seen": _iso(item.get("seen")),
                        "current": bool(
                            current_hash and token_hash == current_hash
                        ),
                    }
                )
        except Exception as e:
            logging.warning(f"list_sessions failed: {e}")
            return []
        items.sort(key=lambda x: x.get("seen") or "", reverse=True)
        return items

    async def revoke_session(self, user_id: int, session_id: str) -> bool:
        """Завершает один вход по его id. Чужие сессии не трогает."""
        user_id = int(user_id)
        session_id = str(session_id or "")[:64]
        if not session_id:
            return False
        try:
            if self.available:
                status = await self.pool.execute(
                    "UPDATE app_sessions SET revoked = TRUE "
                    "WHERE user_id = $1 AND session_id = $2 AND revoked = FALSE",
                    user_id,
                    session_id,
                )
                return not str(status).endswith(" 0")
            found = False
            for item in self._app_sessions.values():
                if (
                    item.get("user_id") == user_id
                    and item.get("session_id") == session_id
                    and not item.get("revoked")
                ):
                    item["revoked"] = True
                    found = True
            return found
        except Exception as e:
            logging.warning(f"revoke_session failed: {e}")
            return False

    async def revoke_token(self, token_hash: str) -> None:
        """Завершает вход по хэшу токена (обычный выход на этом устройстве)."""
        token_hash = str(token_hash or "")[:128]
        if not token_hash:
            return
        try:
            if self.available:
                await self.pool.execute(
                    "UPDATE app_sessions SET revoked = TRUE "
                    "WHERE token_hash = $1",
                    token_hash,
                )
            item = self._app_sessions.get(token_hash)
            if item is not None:
                item["revoked"] = True
        except Exception as e:
            logging.warning(f"revoke_token failed: {e}")

    async def revoke_user_sessions(
        self,
        user_id: int,
        except_session_id: str = "",
    ) -> int:
        """Завершает все входы пользователя, кроме указанного."""
        user_id = int(user_id)
        except_session_id = str(except_session_id or "")[:64]
        removed = 0
        try:
            if self.available:
                status = await self.pool.execute(
                    "UPDATE app_sessions SET revoked = TRUE "
                    "WHERE user_id = $1 AND revoked = FALSE "
                    "AND ($2 = '' OR session_id <> $2)",
                    user_id,
                    except_session_id,
                )
                try:
                    removed = int(str(status).split()[-1])
                except Exception:
                    removed = 0
                return removed
            for item in self._app_sessions.values():
                if item.get("user_id") != user_id or item.get("revoked"):
                    continue
                if except_session_id and item.get("session_id") == except_session_id:
                    continue
                item["revoked"] = True
                removed += 1
        except Exception as e:
            logging.warning(f"revoke_user_sessions failed: {e}")
        return removed

    # ------------------------------------------------------------------
    # Долгая память и сжатая история
    # ------------------------------------------------------------------

    @staticmethod
    def _memory_norm(text: str) -> str:
        """Нормализация для дедупликации: регистр, пробелы, пунктуация."""
        raw = str(text or "").strip().lower()
        raw = re.sub(r"\s+", " ", raw)
        raw = re.sub(r"^[\s\-–—•*]+|[\s.!?,;:]+$", "", raw)
        return raw[:300]

    async def add_memory(
        self,
        user_id: int,
        text: str,
        source: str = "",
    ) -> dict | None:
        """Сохраняет факт о пользователе. Повторы не дублируются."""
        user_id = int(user_id)
        clean = str(text or "").strip()
        clean = re.sub(r"\s+", " ", clean)[:400]
        norm = self._memory_norm(clean)
        if len(norm) < 4:
            return None
        source = str(source or "")[:40]
        try:
            if self.available:
                row = await self.pool.fetchrow(
                    "INSERT INTO app_memories (user_id, text, norm, source) "
                    "VALUES ($1,$2,$3,$4) "
                    "ON CONFLICT (user_id, norm) DO UPDATE SET "
                    "text = EXCLUDED.text, updated_at = now() "
                    "RETURNING id, text, source, created_at",
                    user_id,
                    clean,
                    norm,
                    source,
                )
                if row is None:
                    return None
                return {
                    "id": str(row["id"]),
                    "text": row["text"] or "",
                    "source": row["source"] or "",
                    "created": _iso(row["created_at"]),
                }
            key = (user_id, norm)
            existing = self._app_memories.get(key)
            if existing is not None:
                existing["text"] = clean
                existing["source"] = source
                return dict(existing)
            self._memory_seq += 1
            item = {
                "id": str(self._memory_seq),
                "text": clean,
                "source": source,
                "created": _now(),
            }
            self._app_memories[key] = item
            # Держим память компактной: старые факты не должны раздувать промпт.
            if len(self._app_memories) > 4000:
                cutoff = _now() - timedelta(days=365)
                for old_key in [
                    k
                    for k, v in self._app_memories.items()
                    if v.get("created") and v["created"] < cutoff
                ][:500]:
                    self._app_memories.pop(old_key, None)
            return dict(item)
        except Exception as e:
            logging.warning(f"add_memory failed: {e}")
            return None

    async def list_memories(self, user_id: int, limit: int = 50) -> list[dict]:
        """Факты пользователя: свежие сверху."""
        user_id = int(user_id)
        limit = max(1, min(int(limit or 50), 200))
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT id, text, source, created_at FROM app_memories "
                    "WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2",
                    user_id,
                    limit,
                )
                return [
                    {
                        "id": str(r["id"]),
                        "text": r["text"] or "",
                        "source": r["source"] or "",
                        "created": _iso(r["created_at"]),
                    }
                    for r in rows
                ]
            items = [
                dict(v)
                for (uid, _norm), v in self._app_memories.items()
                if uid == user_id
            ]
            items.sort(key=lambda x: x.get("created") or _now(), reverse=True)
            return items[:limit]
        except Exception as e:
            logging.warning(f"list_memories failed: {e}")
            return []

    async def delete_memory(self, user_id: int, memory_id: str) -> bool:
        """Удаляет один факт. Чужие записи не трогает."""
        user_id = int(user_id)
        memory_id = str(memory_id or "").strip()[:64]
        if not memory_id:
            return False
        try:
            if self.available:
                status = await self.pool.execute(
                    "DELETE FROM app_memories WHERE user_id = $1 AND id::text = $2",
                    user_id,
                    memory_id,
                )
                return not str(status).endswith(" 0")
            for key, item in list(self._app_memories.items()):
                if key[0] == user_id and item.get("id") == memory_id:
                    self._app_memories.pop(key, None)
                    return True
            return False
        except Exception as e:
            logging.warning(f"delete_memory failed: {e}")
            return False

    async def clear_memories(self, user_id: int) -> int:
        """Полностью очищает память пользователя."""
        user_id = int(user_id)
        removed = 0
        try:
            if self.available:
                status = await self.pool.execute(
                    "DELETE FROM app_memories WHERE user_id = $1", user_id
                )
                try:
                    removed = int(str(status).split()[-1])
                except Exception:
                    removed = 0
                return removed
            for key in [k for k in self._app_memories if k[0] == user_id]:
                self._app_memories.pop(key, None)
                removed += 1
        except Exception as e:
            logging.warning(f"clear_memories failed: {e}")
        return removed

    async def get_summary(self, user_id: int, conversation_id: str) -> dict:
        """Сжатая история чата и id последнего сжатого сообщения."""
        user_id = int(user_id)
        conversation_id = str(conversation_id or "")[:128]
        if not conversation_id:
            return {}
        try:
            if self.available:
                row = await self.pool.fetchrow(
                    "SELECT summary, upto, updated_at FROM app_summaries "
                    "WHERE user_id = $1 AND conversation_id = $2",
                    user_id,
                    conversation_id,
                )
                if row is None:
                    return {}
                return {
                    "summary": row["summary"] or "",
                    "upto": row["upto"] or "",
                    "updated": _iso(row["updated_at"]),
                }
            item = self._app_summaries.get((user_id, conversation_id))
            return dict(item) if item else {}
        except Exception as e:
            logging.warning(f"get_summary failed: {e}")
            return {}

    async def save_summary(
        self,
        user_id: int,
        conversation_id: str,
        summary: str,
        upto: str = "",
    ) -> None:
        """Сохраняет сжатую историю, чтобы она пережила рестарт."""
        user_id = int(user_id)
        conversation_id = str(conversation_id or "")[:128]
        if not conversation_id:
            return
        summary = str(summary or "")[:12000]
        upto = str(upto or "")[:128]
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO app_summaries "
                    "(user_id, conversation_id, summary, upto, updated_at) "
                    "VALUES ($1,$2,$3,$4,now()) "
                    "ON CONFLICT (user_id, conversation_id) DO UPDATE SET "
                    "summary = EXCLUDED.summary, upto = EXCLUDED.upto, "
                    "updated_at = now()",
                    user_id,
                    conversation_id,
                    summary,
                    upto,
                )
            self._app_summaries[(user_id, conversation_id)] = {
                "summary": summary,
                "upto": upto,
                "updated": _now(),
            }
        except Exception as e:
            logging.warning(f"save_summary failed: {e}")

    async def delete_summary(self, user_id: int, conversation_id: str) -> None:
        user_id = int(user_id)
        conversation_id = str(conversation_id or "")[:128]
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM app_summaries "
                    "WHERE user_id = $1 AND conversation_id = $2",
                    user_id,
                    conversation_id,
                )
            self._app_summaries.pop((user_id, conversation_id), None)
        except Exception as e:
            logging.warning(f"delete_summary failed: {e}")

    async def app_messages_for(
        self,
        user_id: int,
        conversation_id: str,
        limit: int = 400,
    ) -> list[dict]:
        """Последние сообщения чата с сервера — полная история для контекста."""
        user_id = int(user_id)
        conversation_id = str(conversation_id or "")[:128]
        limit = max(1, min(int(limit or 400), 2000))
        if not conversation_id:
            return []
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT payload FROM app_messages "
                    "WHERE user_id = $1 AND conversation_id = $2 AND deleted = FALSE "
                    "ORDER BY created_at DESC LIMIT $3",
                    user_id,
                    conversation_id,
                    limit,
                )
                items: list[dict] = []
                for row in reversed(rows):
                    payload = row["payload"]
                    if isinstance(payload, str):
                        try:
                            payload = json.loads(payload)
                        except Exception:
                            payload = {}
                    if isinstance(payload, dict):
                        items.append(payload)
                return items
            items = []
            for (uid, cid, _mid), item in self._app_messages.items():
                if uid != user_id or cid != conversation_id or item.get("deleted"):
                    continue
                payload = dict(item.get("payload") or {})
                payload.setdefault("role", item.get("role") or "")
                payload.setdefault("id", item.get("id") or "")
                items.append(payload)
            items.sort(key=lambda x: x.get("created") or _now())
            return items[-limit:]
        except Exception as e:
            logging.warning(f"app_messages_for failed: {e}")
            return []

    # ------------------------------------------------------------------
    # Группы
    # ------------------------------------------------------------------

    async def load_groups(self) -> dict[int, dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT chat_id, title, member_count, added_at "
                    "FROM allowed_groups ORDER BY added_at"
                )
                self._groups = {
                    int(r["chat_id"]): {
                        "chat_id": int(r["chat_id"]),
                        "title": r["title"] or "",
                        "member_count": r["member_count"],
                        "added_at": r["added_at"],
                    }
                    for r in rows
                }
            return dict(self._groups)
        except Exception as e:
            logging.warning(f"load_groups failed: {e}")
            return dict(self._groups)

    async def add_group(
        self,
        chat_id: int,
        title: str,
        added_by: int | None = None,
        member_count: int | None = None,
    ) -> None:
        self._groups[int(chat_id)] = {
            "chat_id": int(chat_id),
            "title": title or "",
            "member_count": member_count,
            "added_at": _now(),
        }
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO allowed_groups (chat_id, title, added_by, member_count) "
                    "VALUES ($1, $2, $3, $4) "
                    "ON CONFLICT (chat_id) DO UPDATE SET title = EXCLUDED.title, "
                    "member_count = COALESCE(EXCLUDED.member_count, allowed_groups.member_count)",
                    int(chat_id),
                    title or "",
                    added_by,
                    member_count,
                )
        except Exception as e:
            logging.warning(f"add_group failed: {e}")

    async def set_group_meta(
        self,
        chat_id: int,
        title: str | None = None,
        member_count: int | None = None,
    ) -> None:
        """Обновляет название и число участников группы в памяти и в БД."""
        item = self._groups.setdefault(
            int(chat_id),
            {"chat_id": int(chat_id), "title": "", "member_count": None, "added_at": _now()},
        )
        if title:
            item["title"] = title
        if member_count is not None:
            item["member_count"] = int(member_count)
        try:
            if self.available:
                if title:
                    await self.pool.execute(
                        "UPDATE allowed_groups SET title = $2 WHERE chat_id = $1",
                        int(chat_id),
                        title,
                    )
                if member_count is not None:
                    await self.pool.execute(
                        "UPDATE allowed_groups SET member_count = $2 WHERE chat_id = $1",
                        int(chat_id),
                        int(member_count),
                    )
        except Exception as e:
            logging.warning(f"set_group_meta failed: {e}")

    async def remove_group(self, chat_id: int) -> None:
        self._groups.pop(int(chat_id), None)
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM allowed_groups WHERE chat_id = $1", int(chat_id)
                )
        except Exception as e:
            logging.warning(f"remove_group failed: {e}")

    # ------------------------------------------------------------------
    # Чёрный список ЛС
    # ------------------------------------------------------------------

    async def load_blacklist(self) -> dict[int, dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT user_id, username, full_name, added_at FROM dm_blacklist ORDER BY added_at"
                )
                self._blacklist = {
                    int(r["user_id"]): {
                        "user_id": int(r["user_id"]),
                        "username": r["username"] or "",
                        "full_name": r["full_name"] or "",
                        "added_at": r["added_at"],
                    }
                    for r in rows
                }
            return dict(self._blacklist)
        except Exception as e:
            logging.warning(f"load_blacklist failed: {e}")
            return dict(self._blacklist)

    async def add_blacklist(
        self,
        user_id: int,
        username: str = "",
        full_name: str = "",
        added_by: int | None = None,
    ) -> None:
        self._blacklist[int(user_id)] = {
            "user_id": int(user_id),
            "username": username or "",
            "full_name": full_name or "",
            "added_at": _now(),
        }
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO dm_blacklist (user_id, username, full_name, added_by) "
                    "VALUES ($1, $2, $3, $4) "
                    "ON CONFLICT (user_id) DO UPDATE SET username = EXCLUDED.username, "
                    "full_name = EXCLUDED.full_name",
                    int(user_id),
                    username or "",
                    full_name or "",
                    added_by,
                )
        except Exception as e:
            logging.warning(f"add_blacklist failed: {e}")

    async def remove_blacklist(self, user_id: int) -> None:
        self._blacklist.pop(int(user_id), None)
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM dm_blacklist WHERE user_id = $1", int(user_id)
                )
        except Exception as e:
            logging.warning(f"remove_blacklist failed: {e}")

    async def set_blacklist_info(
        self, user_id: int, username: str = "", full_name: str = ""
    ) -> None:
        """Сохраняет уточнённые имя/ник, не меняя дату добавления."""
        item = self._blacklist.setdefault(
            int(user_id), {"user_id": int(user_id), "added_at": _now()}
        )
        if username:
            item["username"] = username
        if full_name:
            item["full_name"] = full_name
        try:
            if self.available:
                await self.pool.execute(
                    "UPDATE dm_blacklist SET username = $2, full_name = $3 WHERE user_id = $1",
                    int(user_id),
                    item.get("username") or "",
                    item.get("full_name") or "",
                )
        except Exception as e:
            logging.warning(f"set_blacklist_info failed: {e}")

    # ------------------------------------------------------------------
    # Белый список ЛС
    # ------------------------------------------------------------------

    async def load_allowed_users(self) -> dict[int, dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT user_id, username, full_name, added_at FROM allowed_users"
                )
                self._allowed = {
                    int(r["user_id"]): {
                        "user_id": int(r["user_id"]),
                        "username": r["username"] or "",
                        "full_name": r["full_name"] or "",
                        "added_at": r["added_at"],
                    }
                    for r in rows
                }
        except Exception as e:
            logging.warning(f"load_allowed_users failed: {e}")
        return dict(self._allowed)

    async def add_allowed_user(
        self,
        user_id: int,
        username: str = "",
        full_name: str = "",
        added_by: int | None = None,
    ) -> None:
        self._allowed[int(user_id)] = {
            "user_id": int(user_id),
            "username": username or "",
            "full_name": full_name or "",
            "added_at": _now(),
        }
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO allowed_users (user_id, username, full_name, added_by) "
                    "VALUES ($1, $2, $3, $4) "
                    "ON CONFLICT (user_id) DO UPDATE SET "
                    "username = EXCLUDED.username, full_name = EXCLUDED.full_name",
                    int(user_id),
                    username or "",
                    full_name or "",
                    added_by,
                )
        except Exception as e:
            logging.warning(f"add_allowed_user failed: {e}")

    async def remove_allowed_user(self, user_id: int) -> None:
        self._allowed.pop(int(user_id), None)
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM allowed_users WHERE user_id = $1", int(user_id)
                )
        except Exception as e:
            logging.warning(f"remove_allowed_user failed: {e}")

    async def set_allowed_user_info(
        self, user_id: int, username: str = "", full_name: str = ""
    ) -> None:
        """Сохраняет уточнённые имя/ник, не меняя дату добавления."""
        item = self._allowed.setdefault(
            int(user_id), {"user_id": int(user_id), "added_at": _now()}
        )
        if username:
            item["username"] = username
        if full_name:
            item["full_name"] = full_name
        try:
            if self.available:
                await self.pool.execute(
                    "UPDATE allowed_users SET username = $2, full_name = $3 WHERE user_id = $1",
                    int(user_id),
                    item.get("username") or "",
                    item.get("full_name") or "",
                )
        except Exception as e:
            logging.warning(f"set_allowed_user_info failed: {e}")

    # ------------------------------------------------------------------
    # Известные пользователи (имена для админки)
    # ------------------------------------------------------------------

    async def load_known_users(self) -> dict[int, dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT user_id, username, full_name FROM known_users"
                )
                self._known_users = {
                    int(r["user_id"]): {
                        "user_id": int(r["user_id"]),
                        "username": r["username"] or "",
                        "full_name": r["full_name"] or "",
                    }
                    for r in rows
                }
            return dict(self._known_users)
        except Exception as e:
            logging.warning(f"load_known_users failed: {e}")
            return dict(self._known_users)

    async def save_known_user(
        self, user_id: int, username: str = "", full_name: str = ""
    ) -> None:
        """Запоминает имя и ник пользователя в БД."""
        uid = int(user_id)
        item = self._known_users.setdefault(
            uid, {"user_id": uid, "username": "", "full_name": ""}
        )
        if username:
            item["username"] = username
        if full_name:
            item["full_name"] = full_name
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO known_users (user_id, username, full_name) "
                    "VALUES ($1, $2, $3) "
                    "ON CONFLICT (user_id) DO UPDATE SET "
                    "username = COALESCE(NULLIF(EXCLUDED.username, ''), known_users.username), "
                    "full_name = COALESCE(NULLIF(EXCLUDED.full_name, ''), known_users.full_name), "
                    "updated_at = now()",
                    uid,
                    username or "",
                    full_name or "",
                )
        except Exception as e:
            logging.warning(f"save_known_user failed: {e}")

    # ------------------------------------------------------------------
    # Доступ к провайдерам (DeepSeek / Qwen)
    # ------------------------------------------------------------------

    async def load_grants(self) -> dict[tuple[int, str], dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT user_id, provider, username, full_name, granted_at "
                    "FROM provider_grants ORDER BY granted_at"
                )
                self._grants = {
                    (int(r["user_id"]), str(r["provider"])): {
                        "user_id": int(r["user_id"]),
                        "provider": str(r["provider"]),
                        "username": r["username"] or "",
                        "full_name": r["full_name"] or "",
                        "granted_at": r["granted_at"],
                    }
                    for r in rows
                }
            return dict(self._grants)
        except Exception as e:
            logging.warning(f"load_grants failed: {e}")
            return dict(self._grants)

    async def add_grant(
        self,
        user_id: int,
        provider: str = "deepseek",
        username: str = "",
        full_name: str = "",
        granted_by: int | None = None,
    ) -> None:
        self._grants[(int(user_id), provider)] = {
            "user_id": int(user_id),
            "provider": provider,
            "username": username or "",
            "full_name": full_name or "",
            "granted_at": _now(),
        }
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO provider_grants "
                    "(user_id, provider, username, full_name, granted_by) "
                    "VALUES ($1, $2, $3, $4, $5) "
                    "ON CONFLICT (user_id, provider) DO UPDATE SET "
                    "username = EXCLUDED.username, full_name = EXCLUDED.full_name",
                    int(user_id),
                    provider,
                    username or "",
                    full_name or "",
                    granted_by,
                )
        except Exception as e:
            logging.warning(f"add_grant failed: {e}")

    async def remove_grant(self, user_id: int, provider: str = "deepseek") -> None:
        self._grants.pop((int(user_id), provider), None)
        try:
            if self.available:
                await self.pool.execute(
                    "DELETE FROM provider_grants WHERE user_id = $1 AND provider = $2",
                    int(user_id),
                    provider,
                )
        except Exception as e:
            logging.warning(f"remove_grant failed: {e}")

    async def get_usage(self, user_id: int, provider: str, day: date) -> int:
        key = (int(user_id), provider, day.isoformat())
        if key in self._usage:
            return self._usage[key]
        try:
            if self.available:
                value = await self.pool.fetchval(
                    "SELECT requests FROM usage_daily "
                    "WHERE user_id = $1 AND provider = $2 AND day = $3",
                    int(user_id),
                    provider,
                    day,
                )
                self._usage[key] = int(value or 0)
                return self._usage[key]
        except Exception as e:
            logging.warning(f"get_usage failed: {e}")
        return 0

    async def inc_usage(self, user_id: int, provider: str, day: date) -> int:
        key = (int(user_id), provider, day.isoformat())
        current = self._usage.get(key)
        if current is None:
            current = await self.get_usage(user_id, provider, day)
        current += 1
        self._usage[key] = current
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO usage_daily (user_id, provider, day, requests) "
                    "VALUES ($1, $2, $3, 1) "
                    "ON CONFLICT (user_id, provider, day) DO UPDATE SET "
                    "requests = usage_daily.requests + 1",
                    int(user_id),
                    provider,
                    day,
                )
        except Exception as e:
            logging.warning(f"inc_usage failed: {e}")
        return current

    async def add_tokens(
        self, user_id: int, pool: str, day: date, tokens: int
    ) -> int:
        """Прибавляет токены к дневному пулу (free/paid)."""
        tokens = max(0, int(tokens))
        provider = f"pool_{pool}"
        key = (int(user_id), provider, day.isoformat())
        current = self._usage.get(key)
        if current is None:
            current = await self.get_usage(user_id, provider, day)
        current += tokens
        self._usage[key] = current
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO usage_daily (user_id, provider, day, requests) "
                    "VALUES ($1, $2, $3, $4) "
                    "ON CONFLICT (user_id, provider, day) DO UPDATE SET "
                    "requests = usage_daily.requests + EXCLUDED.requests",
                    int(user_id),
                    provider,
                    day,
                    tokens,
                )
        except Exception as e:
            logging.warning(f"add_tokens failed: {e}")
        return current

    async def usage_for_day(
        self, day: date, provider: str | None = None
    ) -> dict[tuple[int, str], int]:
        try:
            if self.available:
                if provider:
                    rows = await self.pool.fetch(
                        "SELECT user_id, provider, requests FROM usage_daily "
                        "WHERE day = $1 AND provider = $2",
                        day,
                        provider,
                    )
                else:
                    rows = await self.pool.fetch(
                        "SELECT user_id, provider, requests FROM usage_daily "
                        "WHERE day = $1",
                        day,
                    )
                return {
                    (int(r["user_id"]), str(r["provider"])): int(r["requests"])
                    for r in rows
                }
        except Exception as e:
            logging.warning(f"usage_for_day failed: {e}")
        prefix = day.isoformat()
        return {
            (user_id, prov): count
            for (user_id, prov, d), count in self._usage.items()
            if d == prefix and (provider is None or prov == provider)
        }

    async def usage_total(self, provider: str) -> int:
        """Сумма значений провайдера за всё время (для локального баланса)."""
        try:
            if self.available:
                value = await self.pool.fetchval(
                    "SELECT coalesce(sum(requests), 0) FROM usage_daily "
                    "WHERE provider = $1",
                    provider,
                )
                return int(value or 0)
        except Exception as e:
            logging.warning(f"usage_total failed: {e}")
        return sum(
            count
            for (user_id, prov, day), count in self._usage.items()
            if prov == provider
        )

    # ------------------------------------------------------------------
    # Настройки пользователей
    # ------------------------------------------------------------------

    async def load_user_settings(self) -> dict[int, dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT user_id, model, rich, deepthink, search, length, agent, "
                    "model_free, model_paid, model_section, format, context, footer, "
                    "footer_parts, temperature, custom_prompt FROM user_settings"
                )
                self._user_settings = {
                    int(r["user_id"]): {
                        "model": r["model"] or "groq",
                        "rich": bool(r["rich"]),
                        "deepthink": r["deepthink"] or "off",
                        "search": r["search"] or "on",
                        "length": r["length"] or "normal",
                        "agent": bool(r["agent"]),
                        "model_free": r["model_free"] or "",
                        "model_paid": r["model_paid"] or "",
                        "model_section": r["model_section"] or "free",
                        "format": r["format"] or "on",
                        "context": bool(r["context"]),
                        "footer": bool(r["footer"]),
                        "footer_parts": r["footer_parts"] or "",
                        "temperature": float(r["temperature"])
                        if r["temperature"] is not None
                        else 0.7,
                        "custom_prompt": r["custom_prompt"] or "",
                    }
                    for r in rows
                }
            return dict(self._user_settings)
        except Exception as e:
            logging.warning(f"load_user_settings failed: {e}")
            return dict(self._user_settings)

    async def save_user_settings(self, user_id: int, **fields) -> None:
        allowed = {
            "model",
            "rich",
            "deepthink",
            "search",
            "length",
            "agent",
            "model_free",
            "model_paid",
            "model_section",
            "format",
            "context",
            "footer",
            "footer_parts",
            "temperature",
            "custom_prompt",
        }
        values = {k: v for k, v in fields.items() if k in allowed}
        if not values:
            return
        current = self._user_settings.setdefault(
            int(user_id),
            {
                "model": "groq",
                "rich": True,
                "deepthink": "off",
                "search": "on",
                "length": "normal",
                "agent": False,
                "model_free": "",
                "model_paid": "",
                "model_section": "free",
                "format": "on",
                "context": True,
                "footer": True,
                "footer_parts": "",
                "temperature": 0.7,
                "custom_prompt": "",
            },
        )
        current.update(values)
        try:
            if not self.available:
                return
            columns = list(values.keys())
            placeholders = ", ".join(f"${i + 2}" for i in range(len(columns)))
            updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in columns)
            sql = (
                f"INSERT INTO user_settings (user_id, {', '.join(columns)}) "
                f"VALUES ($1, {placeholders}) "
                f"ON CONFLICT (user_id) DO UPDATE SET {updates}, updated_at = now()"
            )
            await self.pool.execute(sql, int(user_id), *[values[c] for c in columns])
        except Exception as e:
            logging.warning(f"save_user_settings failed: {e}")

    # ------------------------------------------------------------------
    # Контекст
    # ------------------------------------------------------------------

    async def load_contexts(self) -> dict[int, list[dict]]:
        try:
            if self.available:
                rows = await self.pool.fetch("SELECT chat_id, messages FROM contexts")
                loaded: dict[int, list[dict]] = {}
                for r in rows:
                    raw = r["messages"]
                    if isinstance(raw, str):
                        try:
                            raw = json.loads(raw)
                        except Exception:
                            raw = []
                    if isinstance(raw, list):
                        loaded[int(r["chat_id"])] = raw
                self._contexts = loaded
            return dict(self._contexts)
        except Exception as e:
            logging.warning(f"load_contexts failed: {e}")
            return dict(self._contexts)

    async def save_context(self, chat_id: int, messages: list[dict]) -> None:
        messages = list(messages)
        self._contexts[int(chat_id)] = messages
        try:
            if self.available:
                payload = json.dumps(messages, ensure_ascii=False)
                await self.pool.execute(
                    "INSERT INTO contexts (chat_id, messages, message_count, char_count, updated_at) "
                    "VALUES ($1, $2::jsonb, $3, $4, now()) "
                    "ON CONFLICT (chat_id) DO UPDATE SET messages = EXCLUDED.messages, "
                    "message_count = EXCLUDED.message_count, char_count = EXCLUDED.char_count, "
                    "updated_at = now()",
                    int(chat_id),
                    payload,
                    len(messages),
                    _char_count(messages),
                )
        except Exception as e:
            logging.warning(f"save_context failed: {e}")

    async def delete_context(self, chat_id: int) -> None:
        self._contexts.pop(int(chat_id), None)
        try:
            if self.available:
                await self.pool.execute("DELETE FROM contexts WHERE chat_id = $1", int(chat_id))
        except Exception as e:
            logging.warning(f"delete_context failed: {e}")

    # ------------------------------------------------------------------
    # Запросы и вызовы моделей
    # ------------------------------------------------------------------

    async def create_request(
        self,
        *,
        user_id: int | None,
        username: str,
        chat_id: int | None,
        chat_type: str,
        kind: str,
        is_request: bool,
        model: str | None,
        prompt_preview: str,
        status: str = "running",
    ) -> int | None:
        now = _now()
        if not self.available:
            self._request_seq += 1
            rid = self._request_seq
            self._requests.append(
                {
                    "id": rid,
                    "created_at": now,
                    "user_id": user_id,
                    "username": username,
                    "chat_id": chat_id,
                    "chat_type": chat_type,
                    "kind": kind,
                    "is_request": is_request,
                    "model": model,
                    "prompt_preview": (prompt_preview or "")[:300],
                    "status": status,
                    "error": "",
                    "latency_ms": None,
                    "tools": "",
                }
            )
            return rid
        try:
            rid = await self.pool.fetchval(
                "INSERT INTO requests (user_id, username, chat_id, chat_type, kind, "
                "is_request, model, prompt_preview, status) "
                "VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) RETURNING id",
                user_id,
                username,
                chat_id,
                chat_type,
                kind,
                is_request,
                model,
                (prompt_preview or "")[:300],
                status,
            )
            return int(rid) if rid is not None else None
        except Exception as e:
            logging.warning(f"create_request failed: {e}")
            return None

    async def finish_request(
        self,
        request_id: int | None,
        *,
        status: str = "ok",
        error: str = "",
        latency_ms: int | None = None,
        model: str | None = None,
        tools: str = "",
    ) -> None:
        if request_id is None:
            return
        try:
            if not self.available:
                for row in self._requests:
                    if row["id"] == request_id:
                        row["status"] = status
                        row["error"] = (error or "")[:1000]
                        row["latency_ms"] = latency_ms
                        if model:
                            row["model"] = model
                        row["tools"] = tools or ""
                        break
                return
            await self.pool.execute(
                "UPDATE requests SET status = $2, error = $3, latency_ms = $4, "
                "model = COALESCE($5, model), tools = $6 WHERE id = $1",
                int(request_id),
                status,
                (error or "")[:1000],
                latency_ms,
                model,
                tools or "",
            )
        except Exception as e:
            logging.warning(f"finish_request failed: {e}")

    async def update_request_preview(
        self, request_id: int | None, prompt_preview: str
    ) -> None:
        if request_id is None:
            return
        preview = (prompt_preview or "")[:300]
        try:
            if not self.available:
                for row in self._requests:
                    if row["id"] == request_id:
                        row["prompt_preview"] = preview
                        break
                return
            await self.pool.execute(
                "UPDATE requests SET prompt_preview = $2 WHERE id = $1",
                int(request_id),
                preview,
            )
        except Exception as e:
            logging.warning(f"update_request_preview failed: {e}")

    async def add_call(
        self,
        *,
        request_id: int | None,
        user_id: int | None,
        chat_id: int | None,
        provider: str,
        model: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int = 0,
        credit: float = 0,
        latency_ms: int | None = None,
        status: str = "ok",
        error: str = "",
    ) -> None:
        row = {
            "request_id": request_id,
            "created_at": _now(),
            "user_id": user_id,
            "chat_id": chat_id,
            "provider": provider,
            "model": model,
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "reasoning_tokens": int(reasoning_tokens or 0),
            "cached_tokens": int(cached_tokens or 0),
            "total_tokens": int(total_tokens or 0),
            "credit": float(credit or 0),
            "latency_ms": latency_ms,
            "status": status,
            "error": (error or "")[:1000],
        }
        if not self.available:
            self._calls.append(row)
            return
        try:
            await self.pool.execute(
                "INSERT INTO model_calls (request_id, user_id, chat_id, provider, model, "
                "prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, "
                "total_tokens, credit, latency_ms, status, error) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)",
                row["request_id"],
                row["user_id"],
                row["chat_id"],
                row["provider"],
                row["model"],
                row["prompt_tokens"],
                row["completion_tokens"],
                row["reasoning_tokens"],
                row["cached_tokens"],
                row["total_tokens"],
                row["credit"],
                row["latency_ms"],
                row["status"],
                row["error"],
            )
        except Exception as e:
            logging.warning(f"add_call failed: {e}")

    async def add_tool(
        self,
        *,
        request_id: int | None,
        user_id: int | None,
        chat_id: int | None,
        tool: str,
        provider: str = "",
        model: str = "",
        args_preview: str = "",
        status: str = "ok",
        latency_ms: int | None = None,
        error: str = "",
    ) -> None:
        row = {
            "request_id": request_id,
            "created_at": _now(),
            "user_id": user_id,
            "chat_id": chat_id,
            "tool": tool,
            "provider": (provider or "")[:100],
            "model": (model or "")[:200],
            "args_preview": (args_preview or "")[:300],
            "status": status,
            "latency_ms": latency_ms,
            "error": (error or "")[:1000],
        }
        if not self.available:
            self._tools.append(row)
            return
        try:
            await self.pool.execute(
                "INSERT INTO tool_calls (request_id, user_id, chat_id, tool, provider, model, "
                "args_preview, status, latency_ms, error) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
                row["request_id"],
                row["user_id"],
                row["chat_id"],
                row["tool"],
                row["provider"],
                row["model"],
                row["args_preview"],
                row["status"],
                row["latency_ms"],
                row["error"],
            )
        except Exception as e:
            logging.warning(f"add_tool failed: {e}")

    async def add_admin_action(self, admin_id: int, action: str, details: str = "") -> None:
        row = {
            "created_at": _now(),
            "admin_id": admin_id,
            "action": action,
            "details": (details or "")[:1000],
        }
        if not self.available:
            self._actions.append(row)
        else:
            try:
                await self.pool.execute(
                    "INSERT INTO admin_actions (admin_id, action, details) VALUES ($1,$2,$3)",
                    admin_id,
                    action,
                    (details or "")[:1000],
                )
            except Exception as e:
                logging.warning(f"add_admin_action failed: {e}")
        # Действия владельца тоже попадают в общий журнал событий.
        await self.add_event(
            kind="admin",
            user_id=admin_id,
            text=f"{action}: {details or ''}".strip(),
            status="ok",
        )

    # ------------------------------------------------------------------
    # Журнал событий (экран «Логи» в админке)
    # ------------------------------------------------------------------

    async def add_event(
        self,
        *,
        kind: str,
        user_id: int | None = None,
        username: str = "",
        chat_id: int | None = None,
        model: str = "",
        text: str = "",
        tokens: int = 0,
        latency_ms: int | None = None,
        status: str = "ok",
        error: str = "",
    ) -> None:
        row = {
            "created_at": _now(),
            "user_id": user_id,
            "username": username or "",
            "chat_id": chat_id,
            "kind": kind or "event",
            "model": model or "",
            "text": (text or "")[:2000],
            "tokens": int(tokens or 0),
            "latency_ms": latency_ms,
            "status": status or "ok",
            "error": (error or "")[:2000],
        }
        self._events.append(row)
        if len(self._events) > 5000:
            del self._events[: len(self._events) - 5000]
        if not self.available:
            return
        try:
            await self.pool.execute(
                "INSERT INTO events (user_id, username, chat_id, kind, model, text, "
                "tokens, latency_ms, status, error) "
                "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)",
                row["user_id"],
                row["username"],
                row["chat_id"],
                row["kind"],
                row["model"],
                row["text"],
                row["tokens"],
                row["latency_ms"],
                row["status"],
                row["error"],
            )
        except Exception as e:
            logging.warning(f"add_event failed: {e}")

    async def count_events(self) -> int:
        try:
            if self.available:
                return int(await self.pool.fetchval("SELECT count(*) FROM events") or 0)
            return len(self._events)
        except Exception as e:
            logging.warning(f"count_events failed: {e}")
            return len(self._events)

    async def list_events(self, limit: int = 50, offset: int = 0) -> list[dict]:
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT created_at, user_id, username, chat_id, kind, model, text, "
                    "tokens, latency_ms, status, error FROM events "
                    "ORDER BY id DESC LIMIT $1 OFFSET $2",
                    max(1, int(limit)),
                    max(0, int(offset)),
                )
                return [dict(r) for r in rows]
            items = list(reversed(self._events))
            return [dict(r) for r in items[max(0, offset): max(0, offset) + limit]]
        except Exception as e:
            logging.warning(f"list_events failed: {e}")
            return []

    async def clear_events(self) -> int:
        count = len(self._events)
        self._events.clear()
        try:
            if self.available:
                result = await self.pool.execute("DELETE FROM events")
                # asyncpg возвращает строку вида "DELETE 42".
                try:
                    return int(str(result).split()[-1])
                except Exception:
                    return count
            return count
        except Exception as e:
            logging.warning(f"clear_events failed: {e}")
            return 0

    async def export_events_md(self) -> str:
        """Все события журнала в Markdown. Маскируются только API-ключи."""
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT created_at, user_id, username, chat_id, kind, model, text, "
                    "tokens, latency_ms, status, error FROM events ORDER BY id"
                )
                items = [dict(r) for r in rows]
            else:
                items = [dict(r) for r in self._events]
        except Exception as e:
            logging.warning(f"export_events_md failed: {e}")
            items = [dict(r) for r in self._events]

        lines = [
            "# Журнал событий",
            "",
            f"Всего событий: {len(items)}",
            "",
        ]
        for row in items:
            created = row.get("created_at")
            if isinstance(created, datetime):
                created = created.astimezone(MSK).strftime("%d.%m.%Y %H:%M:%S")
            else:
                created = str(created or "—")
            lines.append(f"## {created} · {row.get('kind') or '—'}")
            lines.append("")
            lines.append(f"- Статус: {row.get('status') or '—'}")
            if row.get("model"):
                lines.append(f"- Модель: {row.get('model')}")
            if row.get("user_id"):
                who = row.get("username") or ""
                lines.append(f"- Пользователь: {who} ({row.get('user_id')})".strip())
            if row.get("chat_id"):
                lines.append(f"- Чат: {row.get('chat_id')}")
            lines.append(f"- Токены: {int(row.get('tokens') or 0)}")
            if row.get("latency_ms") is not None:
                lines.append(f"- Время: {int(row.get('latency_ms'))} мс")
            if row.get("text"):
                safe_text = _mask_secrets(str(row.get("text")))
                lines.append(f"- Текст: {safe_text}")
            if row.get("error"):
                safe_error = _mask_secrets(str(row.get("error")))
                lines.append(f"- Ошибка: {safe_error}")
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Аналитика
    # ------------------------------------------------------------------

    def _period_filter(self, rows: list[dict], start: datetime | None, end: datetime | None):
        for row in rows:
            created = row.get("created_at")
            if created is None:
                continue
            if start is not None and created < start:
                continue
            if end is not None and created >= end:
                continue
            yield row

    async def stats(self, start: datetime | None, end: datetime | None = None) -> dict:
        contexts = await self.context_summary()
        result: dict[str, Any] = {
            "requests": 0,
            "dm_messages": 0,
            "group_messages": 0,
            "request_errors": 0,
            "running": 0,
            "avg_latency": 0,
            "calls": 0,
            "call_errors": 0,
            "models": [],
            "top_users": [],
            "people": [],
            "unique_users": 0,
            "top_chats": [],
            "chats_total": 0,
            "tools": [],
            "credits": 0.0,
            "contexts": contexts,
        }

        if not self.available:
            reqs = list(self._period_filter(self._requests, start, end))
            calls = list(self._period_filter(self._calls, start, end))
            tools = list(self._period_filter(self._tools, start, end))

            result["requests"] = sum(1 for r in reqs if r.get("is_request"))
            result["dm_messages"] = sum(
                1
                for r in reqs
                if r.get("is_request") and r.get("chat_type") == "private"
            )
            events = list(self._period_filter(self._events, start, end))
            result["group_messages"] = sum(
                1 for e in events if e.get("kind") == "group_message"
            )
            result["request_errors"] = sum(
                1 for r in reqs if r.get("is_request") and r.get("status") == "error"
            )
            result["running"] = sum(1 for r in reqs if r.get("status") == "running")
            lat = [r["latency_ms"] for r in reqs if r.get("is_request") and r.get("latency_ms")]
            result["avg_latency"] = int(sum(lat) / len(lat)) if lat else 0
            result["calls"] = len(calls)
            result["call_errors"] = sum(1 for c in calls if c.get("status") == "error")
            result["credits"] = round(sum(float(c.get("credit") or 0) for c in calls), 4)

            by_model: dict[tuple[str, str], dict] = {}
            for c in calls:
                key = (c.get("provider") or "", c.get("model") or "")
                item = by_model.setdefault(
                    key,
                    {
                        "provider": key[0],
                        "model": key[1],
                        "calls": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "cached_tokens": 0,
                        "total_tokens": 0,
                        "credit": 0.0,
                    },
                )
                item["calls"] += 1
                for field in (
                    "prompt_tokens",
                    "completion_tokens",
                    "reasoning_tokens",
                    "cached_tokens",
                    "total_tokens",
                ):
                    item[field] += int(c.get(field) or 0)
                item["credit"] += float(c.get("credit") or 0)
            result["models"] = sorted(
                by_model.values(), key=lambda r: (r["total_tokens"], r["calls"]), reverse=True
            )

            users: dict[int, dict] = {}
            chats: dict[int, dict] = {}
            user_chats: dict[int, set[int]] = {}
            for r in reqs:
                if not r.get("is_request"):
                    continue
                uid = r.get("user_id")
                if uid is not None:
                    item = users.setdefault(
                        int(uid),
                        {"user_id": int(uid), "username": r.get("username") or "", "requests": 0},
                    )
                    item["requests"] += 1
                    if r.get("chat_id") is not None:
                        user_chats.setdefault(int(uid), set()).add(int(r["chat_id"]))
                cid = r.get("chat_id")
                if cid is not None:
                    item = chats.setdefault(
                        int(cid),
                        {"chat_id": int(cid), "chat_type": r.get("chat_type") or "", "requests": 0},
                    )
                    item["requests"] += 1
            tokens_by_user: dict[int, int] = {}
            for c in calls:
                cid = c.get("user_id")
                if cid is not None:
                    tokens_by_user[int(cid)] = tokens_by_user.get(
                        int(cid), 0
                    ) + int(c.get("total_tokens") or 0)
            for uid, item in users.items():
                item["chats"] = len(user_chats.get(uid, ()))
                item["tokens"] = tokens_by_user.get(uid, 0)
            people = sorted(
                users.values(), key=lambda x: x["requests"], reverse=True
            )
            result["unique_users"] = len(people)
            result["people"] = people[:20]
            result["top_users"] = people[:7]
            result["top_chats"] = sorted(
                chats.values(), key=lambda x: x["requests"], reverse=True
            )[:7]
            result["chats_total"] = len(chats)

            tool_counts: dict[str, int] = {}
            for t in tools:
                tool_counts[t.get("tool") or "?"] = tool_counts.get(t.get("tool") or "?", 0) + 1
            result["tools"] = sorted(
                [{"tool": k, "count": v} for k, v in tool_counts.items()],
                key=lambda x: x["count"],
                reverse=True,
            )
            return result

        try:
            req_row = await self.pool.fetchrow(
                "SELECT "
                "count(*) FILTER (WHERE is_request) AS requests, "
                "count(*) FILTER (WHERE is_request AND chat_type = 'private') "
                "AS dm_messages, "
                "count(*) FILTER (WHERE is_request AND status = 'error') AS request_errors, "
                "count(*) FILTER (WHERE status = 'running') AS running, "
                "count(DISTINCT chat_id) FILTER "
                "(WHERE is_request AND chat_id IS NOT NULL) AS chats_total, "
                "avg(latency_ms) FILTER (WHERE is_request) AS avg_latency "
                "FROM requests WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2)",
                start,
                end,
            )
            if req_row:
                result["requests"] = int(req_row["requests"] or 0)
                result["dm_messages"] = int(req_row["dm_messages"] or 0)
                result["request_errors"] = int(req_row["request_errors"] or 0)
                result["running"] = int(req_row["running"] or 0)
                result["avg_latency"] = int(req_row["avg_latency"] or 0)
                result["chats_total"] = int(req_row["chats_total"] or 0)

            event_row = await self.pool.fetchrow(
                "SELECT count(*) FILTER (WHERE kind = 'group_message') "
                "AS group_messages FROM events "
                "WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2)",
                start,
                end,
            )
            if event_row:
                result["group_messages"] = int(event_row["group_messages"] or 0)

            call_row = await self.pool.fetchrow(
                "SELECT count(*) AS calls, "
                "count(*) FILTER (WHERE status = 'error') AS call_errors, "
                "coalesce(sum(credit), 0) AS credits "
                "FROM model_calls WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2)",
                start,
                end,
            )
            if call_row:
                result["calls"] = int(call_row["calls"] or 0)
                result["call_errors"] = int(call_row["call_errors"] or 0)
                result["credits"] = round(float(call_row["credits"] or 0), 4)

            model_rows = await self.pool.fetch(
                "SELECT provider, model, count(*) AS calls, "
                "coalesce(sum(prompt_tokens),0) AS prompt_tokens, "
                "coalesce(sum(completion_tokens),0) AS completion_tokens, "
                "coalesce(sum(reasoning_tokens),0) AS reasoning_tokens, "
                "coalesce(sum(cached_tokens),0) AS cached_tokens, "
                "coalesce(sum(total_tokens),0) AS total_tokens, "
                "coalesce(sum(credit),0) AS credit "
                "FROM model_calls WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2) "
                "GROUP BY provider, model ORDER BY total_tokens DESC, calls DESC",
                start,
                end,
            )
            result["models"] = [
                {
                    "provider": r["provider"] or "",
                    "model": r["model"] or "",
                    "calls": int(r["calls"] or 0),
                    "prompt_tokens": int(r["prompt_tokens"] or 0),
                    "completion_tokens": int(r["completion_tokens"] or 0),
                    "reasoning_tokens": int(r["reasoning_tokens"] or 0),
                    "cached_tokens": int(r["cached_tokens"] or 0),
                    "total_tokens": int(r["total_tokens"] or 0),
                    "credit": float(r["credit"] or 0),
                }
                for r in model_rows
            ]

            token_rows = await self.pool.fetch(
                "SELECT user_id, coalesce(sum(total_tokens),0) AS tokens "
                "FROM model_calls WHERE user_id IS NOT NULL "
                "AND ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2) "
                "GROUP BY user_id",
                start,
                end,
            )
            tokens_by_user = {
                int(r["user_id"]): int(r["tokens"] or 0) for r in token_rows
            }
            user_rows = await self.pool.fetch(
                "SELECT user_id, max(username) AS username, count(*) AS requests, "
                "count(DISTINCT chat_id) AS chats "
                "FROM requests WHERE is_request AND user_id IS NOT NULL "
                "AND ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2) "
                "GROUP BY user_id ORDER BY requests DESC LIMIT 20",
                start,
                end,
            )
            people = [
                {
                    "user_id": int(r["user_id"]),
                    "username": r["username"] or "",
                    "requests": int(r["requests"] or 0),
                    "chats": int(r["chats"] or 0),
                    "tokens": tokens_by_user.get(int(r["user_id"]), 0),
                }
                for r in user_rows
            ]
            unique_row = await self.pool.fetchval(
                "SELECT count(DISTINCT user_id) FROM requests "
                "WHERE is_request AND user_id IS NOT NULL "
                "AND ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2)",
                start,
                end,
            )
            result["unique_users"] = int(unique_row or 0)
            result["people"] = people
            result["top_users"] = people[:7]

            chat_rows = await self.pool.fetch(
                "SELECT chat_id, max(chat_type) AS chat_type, count(*) AS requests "
                "FROM requests WHERE is_request AND chat_id IS NOT NULL "
                "AND ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2) "
                "GROUP BY chat_id ORDER BY requests DESC LIMIT 7",
                start,
                end,
            )
            result["top_chats"] = [
                {
                    "chat_id": int(r["chat_id"]),
                    "chat_type": r["chat_type"] or "",
                    "requests": int(r["requests"] or 0),
                }
                for r in chat_rows
            ]

            tool_rows = await self.pool.fetch(
                "SELECT tool, count(*) AS count FROM tool_calls "
                "WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
                "AND ($2::timestamptz IS NULL OR created_at < $2) "
                "GROUP BY tool ORDER BY count DESC",
                start,
                end,
            )
            result["tools"] = [
                {"tool": r["tool"], "count": int(r["count"] or 0)} for r in tool_rows
            ]
        except Exception as e:
            logging.exception(f"stats failed: {e}")
        return result

    async def user_stats(
        self,
        user_id: int,
        start: datetime | None,
        end: datetime | None,
        *,
        series_start: date,
        series_end: date,
    ) -> dict:
        """Личная статистика: запросы, токены, модели и график по дням.

        ``start``/``end`` задают период итогов (``None`` — всё время), а
        ``series_start``/``series_end`` — окно графика. Дни считаем по Москве,
        чтобы полночь в приложении и в боте совпадала.
        """
        uid = int(user_id)
        result: dict[str, Any] = {
            "requests": 0,
            "chats": 0,
            "errors": 0,
            "calls": 0,
            "tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "free_tokens": 0,
            "paid_tokens": 0,
            "first_day": None,
            "models": [],
            "series": [],
        }

        series_days: dict[str, dict] = {}
        cursor = series_start
        while cursor <= series_end:
            key = cursor.isoformat()
            series_days[key] = {"day": key, "tokens": 0, "requests": 0}
            cursor += timedelta(days=1)

        if not self.available:
            reqs = [
                r
                for r in self._period_filter(self._requests, start, end)
                if r.get("user_id") == uid and r.get("is_request")
            ]
            calls = [
                c
                for c in self._period_filter(self._calls, start, end)
                if c.get("user_id") == uid
            ]
            result["requests"] = len(reqs)
            result["chats"] = len(
                {r.get("chat_id") for r in reqs if r.get("chat_id") is not None}
            )
            result["errors"] = sum(1 for r in reqs if r.get("status") == "error")
            result["calls"] = len(calls)
            result["tokens"] = sum(int(c.get("total_tokens") or 0) for c in calls)
            result["prompt_tokens"] = sum(
                int(c.get("prompt_tokens") or 0) for c in calls
            )
            result["completion_tokens"] = sum(
                int(c.get("completion_tokens") or 0) for c in calls
            )

            request_models = {
                r.get("id"): (r.get("model") or "") for r in self._requests
            }
            by_model: dict[str, dict] = {}
            for call in calls:
                key = (
                    request_models.get(call.get("request_id"))
                    or call.get("model")
                    or "?"
                )
                item = by_model.setdefault(
                    key,
                    {"model": key, "calls": 0, "tokens": 0},
                )
                item["calls"] += 1
                item["tokens"] += int(call.get("total_tokens") or 0)
            result["models"] = sorted(
                by_model.values(),
                key=lambda row: (row["tokens"], row["calls"]),
                reverse=True,
            )[:10]

            first = None
            for row in self._requests:
                if row.get("user_id") != uid or not row.get("is_request"):
                    continue
                created = row.get("created_at")
                if created is None:
                    continue
                day = created.astimezone(MSK).date()
                if first is None or day < first:
                    first = day
            result["first_day"] = first.isoformat() if first else None

            for row in reqs:
                created = row.get("created_at")
                if created is None:
                    continue
                key = created.astimezone(MSK).date().isoformat()
                if key in series_days:
                    series_days[key]["requests"] += 1
            for call in calls:
                created = call.get("created_at")
                if created is None:
                    continue
                key = created.astimezone(MSK).date().isoformat()
                if key in series_days:
                    series_days[key]["tokens"] += int(call.get("total_tokens") or 0)

            period_from = start.astimezone(MSK).date() if start else None
            period_to = (end.astimezone(MSK) - timedelta(seconds=1)).date() if end else None
            for (usage_uid, provider, day_text), amount in self._usage.items():
                if usage_uid != uid:
                    continue
                try:
                    day = date.fromisoformat(day_text)
                except ValueError:
                    continue
                if period_from is not None and day < period_from:
                    continue
                if period_to is not None and day > period_to:
                    continue
                if provider == "pool_free":
                    result["free_tokens"] += int(amount)
                elif provider == "pool_paid":
                    result["paid_tokens"] += int(amount)

            result["series"] = list(series_days.values())
            return result

        try:
            req_row = await self.pool.fetchrow(
                "SELECT count(*) AS requests, "
                "count(DISTINCT chat_id) AS chats, "
                "count(*) FILTER (WHERE status = 'error') AS errors, "
                "min((created_at AT TIME ZONE 'Europe/Moscow')::date) AS first_day "
                "FROM requests WHERE user_id = $1 AND is_request "
                "AND ($2::timestamptz IS NULL OR created_at >= $2) "
                "AND ($3::timestamptz IS NULL OR created_at < $3)",
                uid,
                start,
                end,
            )
            if req_row:
                result["requests"] = int(req_row["requests"] or 0)
                result["chats"] = int(req_row["chats"] or 0)
                result["errors"] = int(req_row["errors"] or 0)
                first = req_row["first_day"]
                result["first_day"] = first.isoformat() if first else None

            call_row = await self.pool.fetchrow(
                "SELECT count(*) AS calls, "
                "coalesce(sum(total_tokens),0) AS tokens, "
                "coalesce(sum(prompt_tokens),0) AS prompt_tokens, "
                "coalesce(sum(completion_tokens),0) AS completion_tokens "
                "FROM model_calls WHERE user_id = $1 "
                "AND ($2::timestamptz IS NULL OR created_at >= $2) "
                "AND ($3::timestamptz IS NULL OR created_at < $3)",
                uid,
                start,
                end,
            )
            if call_row:
                result["calls"] = int(call_row["calls"] or 0)
                result["tokens"] = int(call_row["tokens"] or 0)
                result["prompt_tokens"] = int(call_row["prompt_tokens"] or 0)
                result["completion_tokens"] = int(
                    call_row["completion_tokens"] or 0
                )

            model_rows = await self.pool.fetch(
                "SELECT coalesce(r.model, c.model) AS model, "
                "count(*) AS calls, "
                "coalesce(sum(c.total_tokens),0) AS tokens "
                "FROM model_calls c LEFT JOIN requests r ON r.id = c.request_id "
                "WHERE c.user_id = $1 "
                "AND ($2::timestamptz IS NULL OR c.created_at >= $2) "
                "AND ($3::timestamptz IS NULL OR c.created_at < $3) "
                "GROUP BY 1 ORDER BY tokens DESC, calls DESC LIMIT 10",
                uid,
                start,
                end,
            )
            result["models"] = [
                {
                    "model": row["model"] or "",
                    "calls": int(row["calls"] or 0),
                    "tokens": int(row["tokens"] or 0),
                }
                for row in model_rows
            ]

            usage_rows = await self.pool.fetch(
                "SELECT provider, coalesce(sum(requests),0) AS amount "
                "FROM usage_daily WHERE user_id = $1 "
                "AND provider IN ('pool_free', 'pool_paid') "
                "AND ($2::date IS NULL OR day >= $2) "
                "AND ($3::date IS NULL OR day <= $3) "
                "GROUP BY provider",
                uid,
                start.astimezone(MSK).date() if start else None,
                (end.astimezone(MSK) - timedelta(seconds=1)).date() if end else None,
            )
            for row in usage_rows:
                if row["provider"] == "pool_free":
                    result["free_tokens"] = int(row["amount"] or 0)
                elif row["provider"] == "pool_paid":
                    result["paid_tokens"] = int(row["amount"] or 0)

            series_from = datetime.combine(
                series_start, datetime.min.time(), MSK
            )
            series_to = datetime.combine(
                series_end + timedelta(days=1), datetime.min.time(), MSK
            )
            request_series = await self.pool.fetch(
                "SELECT (created_at AT TIME ZONE 'Europe/Moscow')::date AS day, "
                "count(*) AS requests FROM requests "
                "WHERE user_id = $1 AND is_request "
                "AND created_at >= $2 AND created_at < $3 "
                "GROUP BY 1",
                uid,
                series_from,
                series_to,
            )
            for row in request_series:
                key = row["day"].isoformat()
                if key in series_days:
                    series_days[key]["requests"] = int(row["requests"] or 0)

            call_series = await self.pool.fetch(
                "SELECT (created_at AT TIME ZONE 'Europe/Moscow')::date AS day, "
                "coalesce(sum(total_tokens),0) AS tokens FROM model_calls "
                "WHERE user_id = $1 "
                "AND created_at >= $2 AND created_at < $3 "
                "GROUP BY 1",
                uid,
                series_from,
                series_to,
            )
            for row in call_series:
                key = row["day"].isoformat()
                if key in series_days:
                    series_days[key]["tokens"] = int(row["tokens"] or 0)
        except Exception as e:
            logging.exception(f"user_stats failed: {e}")

        result["series"] = list(series_days.values())
        return result

    async def context_summary(self) -> dict:
        if not self.available:
            messages = sum(len(v) for v in self._contexts.values())
            chars = sum(_char_count(v) for v in self._contexts.values())
            return {
                "chats": len(self._contexts),
                "messages": messages,
                "chars": chars,
                "tokens_est": chars // 4,
            }
        try:
            row = await self.pool.fetchrow(
                "SELECT count(*) AS chats, coalesce(sum(message_count),0) AS messages, "
                "coalesce(sum(char_count),0) AS chars FROM contexts"
            )
            chars = int(row["chars"] or 0) if row else 0
            return {
                "chats": int(row["chats"] or 0) if row else 0,
                "messages": int(row["messages"] or 0) if row else 0,
                "chars": chars,
                "tokens_est": chars // 4,
            }
        except Exception as e:
            logging.warning(f"context_summary failed: {e}")
            return {"chats": 0, "messages": 0, "chars": 0, "tokens_est": 0}

    async def db_size(self) -> int:
        if not self.available:
            return 0
        try:
            return int(
                await self.pool.fetchval("SELECT pg_database_size(current_database())") or 0
            )
        except Exception as e:
            logging.warning(f"db_size failed: {e}")
            return 0

    async def tool_calls_for_requests(self, request_ids) -> list[dict]:
        """Вызовы инструментов для показанных запросов."""
        ids = [int(i) for i in request_ids if i is not None]
        if not ids:
            return []
        if not self.available:
            return [
                dict(t)
                for t in self._tools
                if t.get("request_id") in ids
            ]
        try:
            rows = await self.pool.fetch(
                "SELECT created_at, request_id, tool, provider, model, args_preview, status, "
                "latency_ms, error FROM tool_calls "
                "WHERE request_id = ANY($1::bigint[]) ORDER BY id",
                ids,
            )
            return [dict(r) for r in rows]
        except Exception as e:
            logging.warning(f"tool_calls_for_requests failed: {e}")
            return []

    async def count_tool_calls(self) -> int:
        try:
            if self.available:
                return int(
                    await self.pool.fetchval("SELECT count(*) FROM tool_calls") or 0
                )
            return len(self._tools)
        except Exception as e:
            logging.warning(f"count_tool_calls failed: {e}")
            return len(self._tools)

    async def list_tool_calls(
        self, limit: int = 8, offset: int = 0
    ) -> list[dict]:
        """Последние вызовы инструментов для отдельной вкладки админки."""
        try:
            if self.available:
                rows = await self.pool.fetch(
                    "SELECT created_at, user_id, chat_id, tool, provider, model, args_preview, "
                    "status, latency_ms, error FROM tool_calls "
                    "ORDER BY id DESC LIMIT $1 OFFSET $2",
                    max(1, int(limit)),
                    max(0, int(offset)),
                )
                return [dict(r) for r in rows]
            items = list(reversed(self._tools))
            return [dict(r) for r in items[max(0, offset): max(0, offset) + limit]]
        except Exception as e:
            logging.warning(f"list_tool_calls failed: {e}")
            return []

    async def list_requests(
        self,
        *,
        limit: int = 8,
        offset: int = 0,
        user_id: int | None = None,
        model: str | None = None,
        models: list[str] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> tuple[list[dict], int]:
        if not self.available:
            rows = [
                r
                for r in self._requests
                if r.get("is_request")
                and (user_id is None or r.get("user_id") == user_id)
                and (model is None or r.get("model") == model)
                and (not models or r.get("model") in models)
                and (start is None or (r.get("created_at") and r["created_at"] >= start))
                and (end is None or (r.get("created_at") and r["created_at"] < end))
            ]
            rows = sorted(rows, key=lambda x: x["id"], reverse=True)
            total = len(rows)
            page = rows[offset: offset + limit]
            for r in page:
                r["tokens"] = sum(
                    c.get("total_tokens", 0) for c in self._calls if c.get("request_id") == r["id"]
                )
            return page, total
        try:
            where = [
                "r.is_request",
                "($1::bigint IS NULL OR r.user_id = $1)",
                "($2::text IS NULL OR r.model = $2)",
                "($3::timestamptz IS NULL OR r.created_at >= $3)",
                "($4::timestamptz IS NULL OR r.created_at < $4)",
                "($5::text[] IS NULL OR r.model = ANY($5))",
            ]
            args = [user_id, model, start, end, models]
            where_sql = " AND ".join(where)
            total = await self.pool.fetchval(
                f"SELECT count(*) FROM requests r WHERE {where_sql}", *args
            )
            rows = await self.pool.fetch(
                f"SELECT r.*, coalesce(sum(c.total_tokens),0) AS tokens "
                f"FROM requests r LEFT JOIN model_calls c ON c.request_id = r.id "
                f"WHERE {where_sql} GROUP BY r.id ORDER BY r.id DESC "
                f"LIMIT $6 OFFSET $7",
                *args,
                int(limit),
                int(offset),
            )
            return [dict(r) for r in rows], int(total or 0)
        except Exception as e:
            logging.warning(f"list_requests failed: {e}")
            return [], 0

    async def export_requests(
        self,
        *,
        user_id: int | None = None,
        model: str | None = None,
        models: list[str] | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 20000,
    ) -> str:
        rows, _ = await self.list_requests(
            limit=min(limit, 50000),
            offset=0,
            user_id=user_id,
            model=model,
            models=models,
            start=start,
            end=end,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id",
                "created_at_msk",
                "user_id",
                "username",
                "chat_id",
                "chat_type",
                "kind",
                "is_request",
                "model",
                "status",
                "latency_ms",
                "tokens",
                "tools",
                "prompt_preview",
                "error",
            ]
        )
        for r in rows:
            created = r.get("created_at")
            if isinstance(created, datetime):
                created = created.astimezone(MSK).strftime("%d.%m.%Y %H:%M:%S")
            writer.writerow(
                [
                    r.get("id"),
                    created,
                    r.get("user_id"),
                    r.get("username"),
                    r.get("chat_id"),
                    r.get("chat_type"),
                    r.get("kind"),
                    "1" if r.get("is_request") else "0",
                    r.get("model"),
                    r.get("status"),
                    r.get("latency_ms"),
                    r.get("tokens") or 0,
                    r.get("tools"),
                    (r.get("prompt_preview") or "").replace("\n", " "),
                    (r.get("error") or "").replace("\n", " "),
                ]
            )
        return "\ufeff" + buf.getvalue()

    async def cleanup_logs(self, days: int) -> int:
        cutoff = _now() - timedelta(days=max(1, int(days)))
        if not self.available:
            before = len(self._requests)
            self._requests = [
                r for r in self._requests if r.get("created_at") and r["created_at"] >= cutoff
            ]
            self._calls = [
                c for c in self._calls if c.get("created_at") and c["created_at"] >= cutoff
            ]
            self._tools = [
                t for t in self._tools if t.get("created_at") and t["created_at"] >= cutoff
            ]
            return before - len(self._requests)
        try:
            rows = await self.pool.execute(
                "DELETE FROM requests WHERE created_at < $1", cutoff
            )
            await self.pool.execute("DELETE FROM model_calls WHERE created_at < $1", cutoff)
            await self.pool.execute("DELETE FROM tool_calls WHERE created_at < $1", cutoff)
            try:
                return int(str(rows).split()[-1])
            except Exception:
                return 0
        except Exception as e:
            logging.warning(f"cleanup_logs failed: {e}")
            return 0

    # ------------------------------------------------------------------
    # Синхронизация чатов приложения и сайта
    # ------------------------------------------------------------------

    def _next_sync_ts(self) -> datetime:
        """Монотонная метка для fallback-хранилища в памяти."""
        now = _now()
        if now <= self._sync_clock:
            now = self._sync_clock + timedelta(microseconds=1)
        self._sync_clock = now
        return now

    async def app_sync_push(
        self,
        user_id: int,
        conversations: list[dict],
        deleted: list[str] | None = None,
    ) -> None:
        """Сохраняет изменённые чаты и сообщения. Конфликты — по updated_at."""
        user_id = int(user_id)
        deleted_ids = [str(x)[:128] for x in (deleted or []) if str(x).strip()]
        for item in conversations or []:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id") or "").strip()[:128]
            if not cid:
                continue
            title = str(item.get("title") or "")[:300]
            model = str(item.get("model") or item.get("modelId") or "")[:120]
            pinned = bool(item.get("pinned"))
            is_deleted = bool(item.get("deleted"))
            created = _parse_dt(item.get("created") or item.get("createdAt")) or _now()
            updated = _parse_dt(item.get("updated") or item.get("updatedAt")) or created
            messages = item.get("messages")
            if not isinstance(messages, list):
                messages = []
            try:
                if self.available:
                    await self.pool.execute(
                        "INSERT INTO app_conversations "
                        "(user_id, id, title, model, pinned, deleted, created_at, updated_at, sync_ts) "
                        "VALUES ($1,$2,$3,$4,$5,$6,$7,$8, clock_timestamp()) "
                        "ON CONFLICT (user_id, id) DO UPDATE SET "
                        "title = CASE WHEN EXCLUDED.updated_at >= app_conversations.updated_at "
                        "THEN EXCLUDED.title ELSE app_conversations.title END, "
                        "model = CASE WHEN EXCLUDED.updated_at >= app_conversations.updated_at "
                        "THEN EXCLUDED.model ELSE app_conversations.model END, "
                        "pinned = CASE WHEN EXCLUDED.updated_at >= app_conversations.updated_at "
                        "THEN EXCLUDED.pinned ELSE app_conversations.pinned END, "
                        "deleted = app_conversations.deleted OR EXCLUDED.deleted, "
                        "created_at = LEAST(app_conversations.created_at, EXCLUDED.created_at), "
                        "updated_at = GREATEST(app_conversations.updated_at, EXCLUDED.updated_at), "
                        "sync_ts = clock_timestamp()",
                        user_id,
                        cid,
                        title,
                        model,
                        pinned,
                        is_deleted,
                        created,
                        updated,
                    )
                    msg_rows: list[tuple] = []
                    for msg in messages[:5000]:
                        if not isinstance(msg, dict):
                            continue
                        mid = str(msg.get("id") or "").strip()[:128]
                        if not mid:
                            continue
                        payload = _clean_message(msg)
                        msg_rows.append(
                            (
                                user_id,
                                cid,
                                mid,
                                str(payload.get("role") or ""),
                                json.dumps(payload, ensure_ascii=False),
                                _parse_dt(payload.get("created")) or _now(),
                            )
                        )
                    if msg_rows:
                        await self.pool.executemany(
                            "INSERT INTO app_messages "
                            "(user_id, conversation_id, id, role, payload, created_at, sync_ts) "
                            "VALUES ($1,$2,$3,$4,$5::jsonb,$6, clock_timestamp()) "
                            "ON CONFLICT (user_id, conversation_id, id) DO UPDATE SET "
                            "role = EXCLUDED.role, payload = EXCLUDED.payload, "
                            "deleted = FALSE, sync_ts = clock_timestamp()",
                            msg_rows,
                        )
                else:
                    key = (user_id, cid)
                    current = self._app_conversations.get(key)
                    ts = self._next_sync_ts()
                    if current is None:
                        current = {
                            "id": cid,
                            "title": title,
                            "model": model,
                            "pinned": pinned,
                            "deleted": is_deleted,
                            "created": created,
                            "updated": updated,
                            "sync_ts": ts,
                        }
                        self._app_conversations[key] = current
                    else:
                        if updated >= current["updated"]:
                            current["title"] = title
                            current["model"] = model
                            current["pinned"] = pinned
                        current["deleted"] = current["deleted"] or is_deleted
                        current["created"] = min(current["created"], created)
                        current["updated"] = max(current["updated"], updated)
                        current["sync_ts"] = ts
                    for msg in messages[:5000]:
                        if not isinstance(msg, dict):
                            continue
                        mid = str(msg.get("id") or "").strip()[:128]
                        if not mid:
                            continue
                        payload = _clean_message(msg)
                        self._app_messages[(user_id, cid, mid)] = {
                            "conversation_id": cid,
                            "id": mid,
                            "role": str(payload.get("role") or ""),
                            "payload": payload,
                            "sync_ts": self._next_sync_ts(),
                        }
            except Exception as e:
                logging.warning(f"app_sync_push failed: {e}")
                # Не глотаем ошибку: клиент должен получить 500 и повторить
                # отправку, иначе чат будет считаться сохранённым без сообщений.
                raise

        for cid in deleted_ids:
            try:
                if self.available:
                    await self.pool.execute(
                        "INSERT INTO app_conversations "
                        "(user_id, id, deleted, sync_ts) "
                        "VALUES ($1,$2,TRUE, clock_timestamp()) "
                        "ON CONFLICT (user_id, id) DO UPDATE SET "
                        "deleted = TRUE, sync_ts = clock_timestamp()",
                        user_id,
                        cid,
                    )
                else:
                    key = (user_id, cid)
                    now = self._next_sync_ts()
                    item = self._app_conversations.get(key)
                    if item is None:
                        self._app_conversations[key] = {
                            "id": cid,
                            "title": "",
                            "model": "",
                            "pinned": False,
                            "deleted": True,
                            "created": now,
                            "updated": now,
                            "sync_ts": now,
                        }
                    else:
                        item["deleted"] = True
                        item["sync_ts"] = now
            except Exception as e:
                logging.warning(f"app_sync_delete failed: {e}")

    async def app_sync_pull(
        self,
        user_id: int,
        since: datetime | None = None,
        *,
        conv_limit: int = 200,
        msg_limit: int = 2000,
    ) -> dict:
        """Отдаёт всё, что изменилось после since. Клиент сливает по id."""
        user_id = int(user_id)
        since_dt = since or datetime(1970, 1, 1, tzinfo=timezone.utc)
        try:
            if self.available:
                cursor = await self.pool.fetchval("SELECT clock_timestamp()")
                conv_rows = await self.pool.fetch(
                    "SELECT id, title, model, pinned, deleted, created_at, updated_at, sync_ts "
                    "FROM app_conversations "
                    "WHERE user_id = $1 AND sync_ts > $2 "
                    "ORDER BY sync_ts LIMIT $3",
                    user_id,
                    since_dt,
                    conv_limit + 1,
                )
                msg_rows = await self.pool.fetch(
                    "SELECT conversation_id, id, role, payload, deleted, sync_ts "
                    "FROM app_messages "
                    "WHERE user_id = $1 AND sync_ts > $2 "
                    "ORDER BY sync_ts LIMIT $3",
                    user_id,
                    since_dt,
                    msg_limit + 1,
                )
                has_more = len(conv_rows) > conv_limit or len(msg_rows) > msg_limit
                conv_rows = conv_rows[:conv_limit]
                msg_rows = msg_rows[:msg_limit]

                conv_map: dict[str, dict] = {}
                stamps: list[datetime] = []
                for row in conv_rows:
                    cid = str(row["id"])
                    conv_map[cid] = {
                        "id": cid,
                        "title": row["title"] or "",
                        "model": row["model"] or "",
                        "pinned": bool(row["pinned"]),
                        "deleted": bool(row["deleted"]),
                        "created": row["created_at"],
                        "updated": row["updated_at"],
                    }
                    stamps.append(row["sync_ts"])

                # Сообщение могло измениться без изменения шапки чата:
                # подтягиваем метаданные таких чатов, чтобы клиент знал, куда их класть.
                missing = {
                    str(r["conversation_id"])
                    for r in msg_rows
                    if str(r["conversation_id"]) not in conv_map
                }
                if missing:
                    extra = await self.pool.fetch(
                        "SELECT id, title, model, pinned, deleted, created_at, updated_at "
                        "FROM app_conversations "
                        "WHERE user_id = $1 AND id = ANY($2::text[])",
                        user_id,
                        list(missing),
                    )
                    for row in extra:
                        cid = str(row["id"])
                        conv_map[cid] = {
                            "id": cid,
                            "title": row["title"] or "",
                            "model": row["model"] or "",
                            "pinned": bool(row["pinned"]),
                            "deleted": bool(row["deleted"]),
                            "created": row["created_at"],
                            "updated": row["updated_at"],
                        }

                grouped: dict[str, list[dict]] = {}
                for row in msg_rows:
                    cid = str(row["conversation_id"])
                    item = conv_map.get(cid)
                    if item is None or item["deleted"] or row["deleted"]:
                        continue
                    payload = row["payload"]
                    if isinstance(payload, str):
                        try:
                            payload = json.loads(payload)
                        except Exception:
                            payload = {}
                    if isinstance(payload, dict):
                        grouped.setdefault(cid, []).append(payload)
                    stamps.append(row["sync_ts"])

                items = []
                for cid, item in conv_map.items():
                    items.append(
                        {
                            "id": cid,
                            "title": item["title"],
                            "model": item["model"],
                            "pinned": item["pinned"],
                            "deleted": item["deleted"],
                            "created": item["created"].isoformat(),
                            "updated": item["updated"].isoformat(),
                            "messages": grouped.get(cid, []),
                        }
                    )
                next_since = max(stamps) if stamps else cursor
                return {
                    "since": next_since.isoformat(),
                    "conversations": items,
                    "has_more": has_more,
                }

            # Fallback в память.
            convs = [
                item
                for (uid, _cid), item in self._app_conversations.items()
                if uid == user_id and item["sync_ts"] > since_dt
            ]
            convs.sort(key=lambda x: x["sync_ts"])
            has_more = len(convs) > conv_limit
            convs = convs[:conv_limit]
            conv_map = {item["id"]: item for item in convs}
            msgs = [
                item
                for (uid, _cid, _mid), item in self._app_messages.items()
                if uid == user_id and item["sync_ts"] > since_dt
            ]
            msgs.sort(key=lambda x: x["sync_ts"])
            has_more = has_more or len(msgs) > msg_limit
            msgs = msgs[:msg_limit]
            for item in msgs:
                cid = item["conversation_id"]
                if cid not in conv_map:
                    meta = self._app_conversations.get((user_id, cid))
                    if meta is not None:
                        conv_map[cid] = meta
            grouped: dict[str, list[dict]] = {}
            stamps = [item["sync_ts"] for item in convs]
            for item in msgs:
                cid = item["conversation_id"]
                meta = conv_map.get(cid)
                if meta is None or meta.get("deleted"):
                    continue
                grouped.setdefault(cid, []).append(item["payload"])
                stamps.append(item["sync_ts"])
            items = []
            for cid, item in conv_map.items():
                items.append(
                    {
                        "id": cid,
                        "title": item.get("title") or "",
                        "model": item.get("model") or "",
                        "pinned": bool(item.get("pinned")),
                        "deleted": bool(item.get("deleted")),
                        "created": item["created"].isoformat(),
                        "updated": item["updated"].isoformat(),
                        "messages": grouped.get(cid, []),
                    }
                )
            next_since = max(stamps) if stamps else self._next_sync_ts()
            return {
                "since": next_since.isoformat(),
                "conversations": items,
                "has_more": has_more,
            }
        except Exception as e:
            logging.warning(f"app_sync_pull failed: {e}")
            return {
                "since": (since or _now()).isoformat(),
                "conversations": [],
                "has_more": False,
            }

    async def save_attachment(
        self,
        user_id: int,
        att_id: str,
        data: bytes,
        mime: str = "image/jpeg",
    ) -> bool:
        try:
            if self.available:
                await self.pool.execute(
                    "INSERT INTO app_attachments (id, user_id, mime, size, data) "
                    "VALUES ($1,$2,$3,$4,$5) ON CONFLICT (id) DO NOTHING",
                    att_id,
                    int(user_id),
                    mime or "image/jpeg",
                    len(data),
                    data,
                )
            else:
                self._app_attachments[att_id] = {
                    "id": att_id,
                    "user_id": int(user_id),
                    "mime": mime or "image/jpeg",
                    "size": len(data),
                    "data": data,
                }
            return True
        except Exception as e:
            logging.warning(f"save_attachment failed: {e}")
            return False

    async def get_attachment(self, user_id: int, att_id: str) -> dict | None:
        try:
            if self.available:
                row = await self.pool.fetchrow(
                    "SELECT id, mime, data FROM app_attachments "
                    "WHERE id = $1 AND user_id = $2",
                    att_id,
                    int(user_id),
                )
                if row is None:
                    return None
                return {
                    "id": row["id"],
                    "mime": row["mime"] or "image/jpeg",
                    "data": bytes(row["data"]),
                }
            item = self._app_attachments.get(att_id)
            if item is None or int(item["user_id"]) != int(user_id):
                return None
            return item
        except Exception as e:
            logging.warning(f"get_attachment failed: {e}")
            return None


def _parse_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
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


def _clean_message(msg: dict) -> dict:
    """Ограничивает размеры полей и приводит имена к формату приложения."""
    clean: dict[str, Any] = {}
    for key, limit in (
        ("id", 128),
        ("role", 20),
        ("text", 200_000),
        ("reasoning", 100_000),
        ("charge", 120),
        ("vision", 50_000),
    ):
        if key in msg:
            clean[key] = str(msg.get(key) or "")[:limit]
    model_name = msg.get("model_name") or msg.get("modelName")
    if model_name:
        clean["model_name"] = str(model_name)[:120]
    created = msg.get("created") or msg.get("createdAt")
    if created:
        clean["created"] = str(created)[:40]
    for key in ("tokens", "prompt", "completion", "elapsed", "think"):
        if key in msg:
            try:
                clean[key] = int(msg.get(key) or 0)
            except (TypeError, ValueError):
                clean[key] = 0
    search = msg.get("search")
    if search is None:
        search = msg.get("searchCalls")
    if search is not None:
        try:
            clean["search"] = int(search or 0)
        except (TypeError, ValueError):
            clean["search"] = 0
    if "price" in msg:
        try:
            clean["price"] = float(msg.get("price") or 0)
        except (TypeError, ValueError):
            clean["price"] = 0.0
    for key in ("photo", "error", "done"):
        if key in msg:
            clean[key] = bool(msg.get(key))
    # Сами фото в сообщениях не дублируем: они лежат в app_attachments,
    # а в сообщении остаются только id вложений.
    ids = msg.get("image_ids")
    if ids is None:
        ids = msg.get("imageIds")
    if isinstance(ids, list):
        clean["image_ids"] = [str(x)[:128] for x in ids if str(x).strip()][:8]
    return clean


storage = Storage(os.environ.get("DATABASE_URL", ""))
