"""
Redis driver module.

This module provides a unified Redis client. In debug mode (DEBUG env var),
readonly is enforced and writes go to internal storage while reads still
check the real Redis server.

Visited URLs are stored as INDIVIDUAL STRING KEYS in the ``crawler_visited_urls:``
namespace (one key per URL), NOT as a single SET: the dedicated per-user Redis
account provisioned by docker/init_redis.sh (${USERNAME}_redis /
${SSH_PASSWORD}_redis, credentials composed by app_conf.read_app_credentials
(service="redis")) is ACL-restricted to the @string command category plus
exists / del / scan / ttl / expire, so the @set commands (SADD / SISMEMBER /
SCARD / SMEMBERS) are not available.

Usage:
    # Production (the dedicated per-user account, credentials from app.conf)
    from app_conf import read_app_credentials
    username, password = read_app_credentials(service="redis")
    redis_client = RedisDBClient(username=username, password=password)

    # Debug mode (readonly enforced)
    redis_client = RedisDBClient(readonly=True)

    # Or use environment variable DEBUG
    import os
    os.environ['DEBUG'] = 'true'  # Will automatically enable readonly mode
"""

import logging
from typing import Optional, Set

logger = logging.getLogger(__name__)
logger.propagate = False
logger.handlers.clear()
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('(%(funcName)s:%(lineno)d) %(message)s')
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)


class RedisDBClient:
    """
    Unified Redis client that always connects to a real Redis server.

    Visited URLs are stored as INDIVIDUAL STRING KEYS in the
    ``crawler_visited_urls:`` namespace (one key per URL, ``SET ... 1 NX``),
    NOT as a single SET: the dedicated per-user Redis account provisioned by
    docker/init_redis.sh (``${USERNAME}_redis`` / ``${SSH_PASSWORD}_redis``,
    credentials composed by app_conf.read_app_credentials(service="redis"))
    is ACL-restricted to the ``@string`` command category plus ``exists`` /
    ``del`` / ``scan`` / ``ttl`` / ``expire`` - so the ``@set`` commands
    (SADD / SISMEMBER / SCARD / SMEMBERS) are not available and the
    visited-URL set must be represented as per-URL string keys. Within the
    namespace a ``SET <key> 1 NX`` is atomic and yields the same new-vs-visited
    semantics the old SADD gave, ``EXISTS`` is the pure read (check_only), and
    ``SCAN crawler_visited_urls:*`` enumerates the URLs (count / members).

    In readonly mode, reads check Redis while writes go to internal storage
    so the server remains unchanged.

    Attributes:
        CRAWLER_VISITED_URLS: The key PREFIX of the visited-URL namespace. A
            visited URL ``u`` lives under the key ``f"{CRAWLER_VISITED_URLS}:{u}"``.
        KEY_SCAN_PATTERN: The glob used to enumerate the namespace.
        SEED_KEY: The ``__init__`` marker key seeded by docker/init_redis.sh
            (not a URL) - excluded from the count / member enumeration.

    Example:
        # Production (the dedicated per-user account)
        from app_conf import read_app_credentials
        username, password = read_app_credentials(service="redis")
        async with RedisDBClient(username=username, password=password) as client:
            await client.connect()
            result = await client.check_and_add("https://example.com")

        # Debug mode (readonly enforced)
        async with RedisDBClient(readonly=True) as client:
            await client.connect()
            result = await client.check_and_add("https://example.com")
    """

    # The visited-URL namespace PREFIX: a visited URL ``u`` is stored under the
    # string key ``f"{CRAWLER_VISITED_URLS}:{u}"`` (one key per URL). The
    # docker/init_redis.sh ACL grants the dedicated user access to exactly the
    # ``crawler_visited_urls:*`` pattern.
    CRAWLER_VISITED_URLS = "crawler_visited_urls"
    # The glob pattern of the whole namespace (used by SCAN for count / members).
    KEY_SCAN_PATTERN = CRAWLER_VISITED_URLS + ":*"
    # The ``__init__`` marker key seeded by docker/init_redis.sh (a seed, not a
    # visited URL) - excluded from the count / member enumeration.
    SEED_KEY = CRAWLER_VISITED_URLS + ":__init__"

    def _key(self, url: str) -> str:
        """The string key of a visited URL (``crawler_visited_urls:<url>``)."""
        return f"{self.CRAWLER_VISITED_URLS}:{url}"

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        username: Optional[str] = None,
        password: Optional[str] = None,
        readonly: bool = False
    ) -> None:
        """
        Initialize the Redis client.

        Args:
            host: Redis server hostname.
            port: Redis server port.
            db: Redis database number.
            username: Redis username (the dedicated per-user ACL account, e.g.
                the ${USERNAME}_redis provisioned by docker/init_redis.sh).
                None for the default (requirepass-only) user.
            password: Redis password (e.g. ${SSH_PASSWORD}_redis for the
                dedicated account). None for an unauthenticated server.
            readonly: If True, only checks URLs without writing to Redis.
                     If not specified, checks the DEBUG environment variable.
        """
        if not readonly:
            import os
            readonly = os.environ.get('DEBUG', '').lower() in ('true', '1', 'yes')

        self.readonly = readonly
        self._client = None
        self._host = host
        self._port = port
        self._db = db
        self._username = username
        self._password = password
        self._connected = False
        self._visited_urls: Set[str] | None = None

    @property
    def host(self) -> str:
        """Redis server hostname."""
        return self._host

    @host.setter
    def host(self, value: str) -> None:
        if self._client is not None:
            raise RuntimeError("Cannot change host while connected. Close connection first.")
        self._host = value

    @property
    def port(self) -> int:
        """Redis server port."""
        return self._port

    @port.setter
    def port(self, value: int) -> None:
        if self._client is not None:
            raise RuntimeError("Cannot change port while connected. Close connection first.")
        self._port = value

    @property
    def db(self) -> int:
        """Redis database number."""
        return self._db

    @db.setter
    def db(self, value: int) -> None:
        if self._client is not None:
            raise RuntimeError("Cannot change db while connected. Close connection first.")
        self._db = value

    async def connect(self) -> int:
        """
        Connect to the Redis server.

        Returns:
            0 on success, -1 on failure.
        """
        if self._connected:
            logger.error("Redis client is already opened!")
            return -1

        try:
            import redis.asyncio as redis
            self._client = await redis.Redis(host=self._host, port=self._port, db=self._db,
                                             username=self._username, password=self._password,
                                             decode_responses=True)
            await self._client.ping()
            self._connected = True
            self._visited_urls = set() if self.readonly else None
            visited_count = await self.get_visited_count()
            logger.info(f"Redis connected to {self._host}:{self._port}, {visited_count} visited URLs")
            return 0
        except Exception as e:
            logger.error(f"Failed to connect Redis, error: {e}")
            self._client = None
            return -1

    async def disconnect(self) -> None:
        """
        Gracefully disconnect and clean up all resources.

        This method closes the connection and clears internal state.
        """
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._connected = False
        self._visited_urls = set() if self.readonly else None
        logger.info("Redis connection closed.")

    async def restart(self) -> int:
        """
        Restart the Redis connection by disconnecting and reconnecting.

        Returns:
            0 on success, -1 on failure.
        """
        await self.disconnect()
        return await self.connect()

    async def close(self) -> None:
        """
        Close the Redis connection (alias for disconnect).
        """
        await self.disconnect()

    async def check_only(self, url: str) -> int:
        """
        Check if a URL has been visited WITHOUT adding it to the set.

        Pure read operation (a single ``EXISTS`` on the per-URL key). Use it
        to decide whether to omit a page. The visited set is only ever
        updated via check_and_add().

        Returns:
            1 if URL is already visited
            0 if URL is not visited yet
            -1 on error
        """
        if self._client is None:
            logger.error("Redis client is not yet opened!")
            return -1

        if self.readonly:
            if url in self._visited_urls:
                logger.debug(f"URL already visited (internal storage): {url}")
                return 1
        try:
            exists = await self._client.exists(self._key(url))
        except Exception as e:
            logger.error(f"Redis error: {e}")
            return -1
        if exists:
            logger.debug(f"URL already visited (Redis): {url}")
        return 1 if exists else 0

    async def check_and_add(self, url: str) -> int:
        """
        Check if a URL has been visited and add it if not already present.

        In production mode this uses the atomic ``SET <key> 1 NX`` command. In
        readonly mode it checks internal storage first, then Redis via
        ``EXISTS``, and buffers writes locally without touching the server.

        Returns:
            1 if URL is new and was added (or buffered if readonly)
            0 if URL already exists
            -1 on error
        """
        if self._client is None:
            logger.error("Redis client is not yet opened!")
            return -1

        if self.readonly:
            if url in self._visited_urls:
                logger.debug(f"URL already visited (internal storage): {url}")
                return 0
            exists = await self._client.exists(self._key(url))
            if exists:
                logger.debug(f"URL already visited (Redis): {url}")
                return 0
            self._visited_urls.add(url)
            logger.debug(f"Buffered URL in internal storage: {url}")
            return 1
        else:
            try:
                # Atomic "add if absent": SET ... NX returns True when the key
                # was created (a new URL) and None when it already existed.
                created = await self._client.set(self._key(url), "1", nx=True)
                return 1 if created else 0
            except Exception as e:
                logger.error(f"Redis error: {e}")
                return -1

    async def get_visited_count(self) -> int:
        """
        Get the total number of visited URLs.

        Enumerates the ``crawler_visited_urls:*`` namespace with SCAN and counts
        the per-URL keys (the ``__init__`` seed marker is not a URL, so it is
        excluded).

        Returns:
            Number of visited URLs in Redis, or -1 if not connected.
        """
        if self._client is None:
            logger.error("Redis client is not yet opened!")
            return -1
        count = 0
        try:
            async for key in self._client.scan_iter(match=self.KEY_SCAN_PATTERN, count=1000):
                if key != self.SEED_KEY:
                    count += 1
            return count
        except Exception as e:
            logger.error(f"Redis error: {e}")
            return -1

    async def get_visited_urls(self) -> Set[str]:
        """
        Get a copy of all visited URLs from Redis.

        Enumerates the ``crawler_visited_urls:*`` namespace with SCAN and strips
        the ``crawler_visited_urls:`` prefix of each per-URL key (the ``__init__``
        seed marker is not a URL, so it is excluded).

        Returns:
            Set of visited URLs.
        """
        if self._client is None:
            logger.error("Redis client is not yet opened!")
            return set()
        prefix = self.CRAWLER_VISITED_URLS + ":"
        urls: Set[str] = set()
        try:
            async for key in self._client.scan_iter(match=self.KEY_SCAN_PATTERN, count=1000):
                if key == self.SEED_KEY:
                    continue
                urls.add(key[len(prefix):])
            return urls
        except Exception as e:
            logger.error(f"Redis error: {e}")
            return set()

    async def __aenter__(self):
        """Enter async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async context manager, disconnecting Redis on completion."""
        await self.disconnect()
