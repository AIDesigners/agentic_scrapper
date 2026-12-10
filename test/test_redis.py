"""
Unit tests for the Redis client in read-only (debug) and production mode.

This module tests the RedisDBClient against a real (password-protected,
ACL-restricted) Redis server:
  * readonly/debug mode - reads check Redis while writes are buffered in
    internal storage (the server is never modified);
  * production mode - the visited URLs are stored as per-URL STRING keys in
    the crawler_visited_urls: namespace (atomic SET ... NX), checked with
    EXISTS and enumerated with SCAN (the dedicated per-user account is
    ACL-restricted to @string + exists/del/scan/ttl/expire - no @set commands).

The server / credentials mirror the compose stack: from inside the app
container the server lives on the "redis" service name (override with
REDIS_HOST, e.g. "localhost", when running the suite on the host machine),
and the client authenticates as the dedicated per-user Redis account
(${USERNAME}_redis / ${SSH_PASSWORD}_redis) composed by
app_conf.read_app_credentials(service="redis").

The tests run in an ISOLATED scratch DB (REDIS_DB, default 15) so they never
touch the production db=0 keyspace the crawler uses.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from redis_driver import RedisDBClient
from app_conf import read_app_credentials

# The compose-stack redis server: from inside the app container it lives on the
# "redis" service name (override with REDIS_HOST, e.g. "localhost", when running
# the suite on the host machine). The client authenticates as the dedicated
# per-user Redis account (${USERNAME}_redis / ${SSH_PASSWORD}_redis), composed
# from the per-user app.conf base pair by docker/init_redis.sh's provisioning
# scheme - the same per-service scheme as the RabbitMQ role users.
REDIS_HOST = os.environ.get("REDIS_HOST", "redis")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
# Isolated scratch DB for the tests: they never touch the production db=0
# keyspace (where the crawler's real visited-URL set lives), so a test run
# cannot wipe crawl state. Overridable via REDIS_DB.
REDIS_DB = int(os.environ.get("REDIS_DB", 15))
REDIS_TEST_USER, REDIS_TEST_PASS = read_app_credentials(service="redis")
# The crawler_visited_urls namespace of RedisDBClient (the keys the tests
# create and the cleanup helper purges).
REDIS_KEY_PREFIX = RedisDBClient.CRAWLER_VISITED_URLS
REDIS_SEED_KEY = f"{REDIS_KEY_PREFIX}:__init__"


def make_client(**kwargs) -> RedisDBClient:
    """A RedisDBClient bound to the compose-stack redis server and the dedicated
    per-user account (the kwargs override the defaults)."""
    kwargs.setdefault("host", REDIS_HOST)
    kwargs.setdefault("port", REDIS_PORT)
    kwargs.setdefault("db", REDIS_DB)
    kwargs.setdefault("username", REDIS_TEST_USER)
    kwargs.setdefault("password", REDIS_TEST_PASS)
    return RedisDBClient(**kwargs)


@pytest.mark.asyncio
async def _cleanup_redis_test_data():
    import redis.asyncio as redis
    c = await redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB,
                          username=REDIS_TEST_USER, password=REDIS_TEST_PASS,
                          decode_responses=True)
    # Targeted purge of the crawler_visited_urls namespace (NOT FLUSHDB - the
    # dedicated account has no FLUSHDB permission, and the __init__ seed marker
    # is left untouched).
    async for key in c.scan_iter(match=f"{REDIS_KEY_PREFIX}:*", count=1000):
        if key != REDIS_SEED_KEY:
            await c.delete(key)
    await c.aclose()


class TestRedisDBClientReadonly:
    """Test suite for RedisDBClient in read-only/debug mode."""

    @pytest.mark.asyncio
    async def test_connect_and_close(self):
        client = make_client(readonly=True)
        result = await client.connect()
        assert result == 0
        assert client._connected

        await client.close()
        assert not client._connected

    @pytest.mark.asyncio
    async def test_check_and_add_new_url(self):
        await _cleanup_redis_test_data()
        client = make_client(readonly=True)
        await client.connect()

        result = await client.check_and_add("https://example.com")
        assert result == 1, "Should return 1 for new URL (buffered)"

        result = await client.check_and_add("https://example.com")
        assert result == 0, "Should return 0 for existing URL"

        await client.close()

    @pytest.mark.asyncio
    async def test_check_does_not_add_url(self):
        await _cleanup_redis_test_data()
        client = make_client(readonly=True)
        await client.connect()

        result = await client.check_only("https://check_test.com")
        assert result == 0, "Should return 0 for unvisited URL"

        result = await client.check_and_add("https://check_test.com")
        assert result == 1

        result = await client.check_only("https://check_test.com")
        assert result == 1, "Should return 1 for buffered URL in readonly mode"

        assert len(client._visited_urls) == 1

        await _cleanup_redis_test_data()
        await client.close()

    @pytest.mark.asyncio
    async def test_multiple_urls(self):
        await _cleanup_redis_test_data()
        client = make_client(readonly=True)
        await client.connect()

        urls = [
            "https://example1.com",
            "https://example2.com",
            "https://example3.com",
        ]

        for url in urls:
            result = await client.check_and_add(url)
            assert result == 1, "Should buffer new URL"

        count = len(client._visited_urls)
        assert count == 3

        await client.close()

    @pytest.mark.asyncio
    async def test_context_manager(self):
        await _cleanup_redis_test_data()
        async with make_client(readonly=True) as client:
            await client.connect()
            assert client._connected
            result = await client.check_and_add("https://test.com")
            assert result == 1

        assert not client._connected

    @pytest.mark.asyncio
    async def test_get_host_and_port(self):
        client = RedisDBClient(host="testhost", port=6379, readonly=True)
        assert client.host == "testhost"
        assert client.port == 6379

    @pytest.mark.asyncio
    async def test_restart(self):
        client = make_client(readonly=True)
        result = await client.connect()
        assert result == 0
        assert client._connected

        result = await client.restart()
        assert result == 0
        assert client._connected

        await client.close()

    @pytest.mark.asyncio
    async def test_get_visited_urls(self):
        await _cleanup_redis_test_data()
        client = make_client(readonly=False)
        await client.connect()

        urls = ["https://a.com", "https://b.com"]
        for url in urls:
            await client.check_and_add(url)

        result = await client.get_visited_urls()
        assert "https://a.com" in result
        assert "https://b.com" in result

        await _cleanup_redis_test_data()
        await client.close()


class TestRedisDBClientProduction:
    """Test suite for RedisDBClient in production mode (atomic writes)."""

    @pytest.mark.asyncio
    async def test_check_and_add_writes_to_redis(self):
        """Verify that production mode uses the atomic SET <key> 1 NX."""
        await _cleanup_redis_test_data()
        client = make_client(readonly=False)
        await client.connect()

        test_url = "https://atomic_test_production.com"
        result = await client.check_and_add(test_url)
        assert result == 1

        result = await client.check_and_add(test_url)
        assert result == 0

        count = await client.get_visited_count()
        assert count == 1, "URL must be present in Redis"

        result = await client.get_visited_urls()
        assert test_url in result

        await _cleanup_redis_test_data()
        await client.close()

    @pytest.mark.asyncio
    async def test_check_is_read_only(self):
        """Verify that check_only() is a pure read and does not add the URL."""
        await _cleanup_redis_test_data()
        client = make_client(readonly=False)
        await client.connect()

        test_url = "https://check_no_write.com"
        result = await client.check_only(test_url)
        assert result == 0, "New URL must return 0"

        count = await client.get_visited_count()
        assert count == 0, "check_only() must not add the URL to Redis"

        result = await client.check_and_add(test_url)
        assert result == 1

        result = await client.check_only(test_url)
        assert result == 1, "Added URL must return 1"

        await _cleanup_redis_test_data()
        await client.close()

    @pytest.mark.asyncio
    async def test_readonly_does_not_write_to_redis(self):
        """Verify that readonly mode does NOT write to Redis."""
        await _cleanup_redis_test_data()
        client = make_client(readonly=True)
        await client.connect()

        test_url = "https://readonly_test_no_write.com"
        result = await client.check_and_add(test_url)
        assert result == 1

        # The per-URL key must NOT exist in Redis (readonly buffers writes).
        # SCARD is not available (the account is @string-only), so probe the
        # namespaced key with EXISTS instead.
        redis_exists = await client._client.exists(f"{RedisDBClient.CRAWLER_VISITED_URLS}:{test_url}")
        assert redis_exists == 0, "Redis must remain unchanged in readonly mode"

        assert test_url in client._visited_urls

        await client.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
