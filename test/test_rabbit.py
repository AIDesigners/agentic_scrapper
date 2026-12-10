"""
Unit tests for mock implementations of RabbitMQ client.

This module tests the mock RabbitMQClient implementation to ensure it correctly simulates
the behavior of the real client for debugging and unit testing purposes.
"""

import base64
import json
import os
import pytest
import re
import sys
import urllib.request

# Add the src directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rabbit_driver import RabbitMQClient, CRAWLER_JSON_QUEUE, SCRAPPER_JSON_QUEUE, MONITOR_JSON_QUEUE, RABBIT_ROLES
from redis_driver import RedisDBClient
from app_conf import read_app_credentials

# The broker topology of the compose stack: from inside the app container the
# broker lives on the "rabbitmq" service name (override with RABBITMQ_HOST,
# e.g. "localhost", when running the suite on the host machine).
RABBIT_HOST = os.environ.get("RABBITMQ_HOST", "rabbitmq")
# The readonly client tests authenticate as the dedicated "crawler" role
# user (composed from the per-user app.conf base pair by init_rabbitmq.sh's
# provisioning scheme): readonly mode never publishes for real (the writes
# are buffered), so no queue permission is exercised beyond the connection.
RABBIT_TEST_USER, RABBIT_TEST_PASS = read_app_credentials(service="crawler")


def readonly_client(**kwargs) -> RabbitMQClient:
    """A readonly RabbitMQClient bound to the compose-stack broker and the
    dedicated "crawler" role user (the kwargs override the defaults)."""
    kwargs.setdefault("host", RABBIT_HOST)
    kwargs.setdefault("username", RABBIT_TEST_USER)
    kwargs.setdefault("password", RABBIT_TEST_PASS)
    kwargs["readonly"] = True
    return RabbitMQClient(**kwargs)


class TestRabbitMQClientReadonly:
    """Test suite for RabbitMQClient in readonly/debug mode."""

    @pytest.mark.asyncio
    async def test_connect_and_close(self):
        client = readonly_client()
        result = await client.connect()
        assert result == 0
        assert client._connected

        await client.close()
        assert not client._connected

    @pytest.mark.asyncio
    async def test_publish_and_receive(self):
        client = readonly_client(publish_queue_name="test_queue")
        await client.connect()

        test_data = {"url": "https://example.com", "timestamp": "2024-01-01"}
        result = await client.publish_json(test_data)
        assert result == 1

        queue_size = await client.get_queue_size()
        assert queue_size == 1

        await client.close()

    @pytest.mark.asyncio
    async def test_receive_from_empty_queue(self):
        client = readonly_client(receive_queue_name="empty_queue")
        await client.connect()

        status, message = await client.receive_json()
        assert status == 0
        assert message is None

        await client.close()

    @pytest.mark.asyncio
    async def test_context_manager(self):
        async with readonly_client(publish_queue_name="ctx_queue") as client:
            await client.connect()
            assert client._connected
            result = await client.publish_json({"test": "data"})
            assert result == 1

        assert not client._connected

    @pytest.mark.asyncio
    async def test_double_connect_fails(self):
        client = readonly_client()
        await client.connect()
        result = await client.connect()
        assert result == -1
        await client.close()

    @pytest.mark.asyncio
    async def test_get_host_and_port(self):
        client = RabbitMQClient(host="testhost", port=1234, readonly=True)
        assert client.host == "testhost"
        assert client.port == 1234

    @pytest.mark.asyncio
    async def test_restart(self):
        client = readonly_client()
        result = await client.connect()
        assert result == 0
        assert client._connected

        result = await client.restart()
        assert result == 0
        assert client._connected

        await client.close()


class TestReadAppCredentials:
    """Unit tests for the global per-user credentials helper (app_conf):
    the base pair of ~/app.conf composed into the dedicated per-service
    accounts (no broker needed - a temp config file via the documented
    STEALTH_MCP_CONFIG_FILE override)."""

    @staticmethod
    def _write_conf(tmp_path, user="ayakovenko", pw="secret"):
        conf = tmp_path / "app.conf"
        conf.write_text(json.dumps({"env": {"USERNAME": user, "SSH_PASSWORD": pw}}), encoding="utf-8")
        return str(conf)

    def test_service_suffix(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STEALTH_MCP_CONFIG_FILE", self._write_conf(tmp_path))
        assert read_app_credentials(service="scrapper") == ("ayakovenko_scrapper", "secret_scrapper")

    def test_raw_base_pair(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STEALTH_MCP_CONFIG_FILE", self._write_conf(tmp_path))
        assert read_app_credentials() == ("ayakovenko", "secret")

    def test_fallback_defaults_missing_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("STEALTH_MCP_CONFIG_FILE", str(tmp_path / "absent.conf"))
        assert read_app_credentials(service="ragger", defaults=("ragger", "ragger")) == ("ragger", "ragger")

    def test_fallback_defaults_missing_env_keys(self, tmp_path, monkeypatch):
        conf = tmp_path / "app.conf"
        conf.write_text(json.dumps({"env": {}}), encoding="utf-8")
        monkeypatch.setenv("STEALTH_MCP_CONFIG_FILE", str(conf))
        assert read_app_credentials(defaults=("guest", "guest")) == ("guest", "guest")

    def test_fallback_defaults_invalid_json(self, tmp_path, monkeypatch):
        conf = tmp_path / "app.conf"
        conf.write_text("{ not json", encoding="utf-8")
        monkeypatch.setenv("STEALTH_MCP_CONFIG_FILE", str(conf))
        assert read_app_credentials(defaults=("x", "y")) == ("x", "y")


@pytest.mark.asyncio
async def test_debug_mode_switch():
    readonly_rabbit = RabbitMQClient(readonly=True)
    readonly_redis = RedisDBClient(readonly=True)

    assert hasattr(readonly_rabbit, 'connect')
    assert hasattr(readonly_rabbit, 'close')
    assert hasattr(readonly_rabbit, 'publish_json')
    assert hasattr(readonly_rabbit, 'receive_json')

    assert hasattr(readonly_redis, 'connect')
    assert hasattr(readonly_redis, 'close')
    assert hasattr(readonly_redis, 'check_and_add')


@pytest.mark.asyncio
async def test_llm_timeout_tuning():
    # The LLM liveness tuning of the agent is env-overridable at import
    # time with the documented defaults (2h read cap, 600s ping gate).
    # The values are evaluated in llm_config (the single shared LLM config
    # module) and re-imported by the agent on module execution, so BOTH
    # modules are reloaded to re-read the environment.
    import importlib
    scrapper_dir = os.path.join(os.path.dirname(__file__), '..', 'src', 'scrapper')
    if scrapper_dir not in sys.path:
        sys.path.insert(0, scrapper_dir)
    import llm_config
    import scrapper_agent
    os.environ["LLM_READ_TIMEOUT"] = "1234"
    os.environ["LLM_PING_TIMEOUT"] = "4321"
    try:
        importlib.reload(llm_config)
        importlib.reload(scrapper_agent)
        assert scrapper_agent.LLM_READ_TIMEOUT_S == 1234.0
        assert scrapper_agent.LLM_PING_TIMEOUT_S == 4321.0
    finally:
        del os.environ["LLM_READ_TIMEOUT"]
        del os.environ["LLM_PING_TIMEOUT"]
    importlib.reload(llm_config)
    importlib.reload(scrapper_agent)
    assert scrapper_agent.LLM_READ_TIMEOUT_S == 7200.0
    assert scrapper_agent.LLM_PING_TIMEOUT_S == 600.0


def test_broker_config_sanity():
    # Production broker topology and permissions via the management API:
    # read-only probes, no AMQP connection, no objects created.
    # Guards the ACCESS_REFUSED failure class: a user whose `write` regex
    # covers the queue name but not the exchange (`amq.default`) publishes
    # into a silent requeue loop instead of failing loudly.
    # The broker's init script (docker/init_rabbitmq.sh) provisions the
    # dedicated per-role users composed from the per-user app.conf base
    # pair - so the probes authenticate as the admin base user.
    base_user, base_pass = read_app_credentials()
    assert base_user and base_pass, \
        "the app.conf base pair is unavailable - the broker sanity check requires it"
    auth = {"Authorization": "Basic " + base64.b64encode(f"{base_user}:{base_pass}".encode()).decode()}

    def get(path):
        req = urllib.request.Request(f"http://{RABBIT_HOST}:15672/api" + path, headers=auth)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read())

    queues = {q["name"] for q in get("/queues/%2f")}
    assert {CRAWLER_JSON_QUEUE, SCRAPPER_JSON_QUEUE, MONITOR_JSON_QUEUE} <= queues

    perms = {p["user"]: p for p in get("/permissions/")}
    for role in RABBIT_ROLES:
        assert f"{base_user}_{role}" in perms, f"the {role} role user is not provisioned"
    assert re.search(perms[f"{base_user}_crawler"]["write"], "amq.default"), \
        "crawler must be able to publish (write the default exchange)"
    assert re.search(perms[f"{base_user}_crawler"]["write"], CRAWLER_JSON_QUEUE), \
        "crawler must be able to publish into crawler_json_queue"
    assert re.search(perms[f"{base_user}_scrapper"]["read"], CRAWLER_JSON_QUEUE), \
        "scrapper must be able to consume crawler_json_queue"
    assert re.search(perms[f"{base_user}_scrapper"]["write"], "amq.default"), \
        "scrapper must be able to publish (write the default exchange)"
    assert re.search(perms[f"{base_user}_ragger"]["read"], SCRAPPER_JSON_QUEUE), \
        "ragger must be able to consume scrapper_json_queue"
    assert re.search(perms[f"{base_user}_monitor"]["read"], MONITOR_JSON_QUEUE), \
        "monitor must be able to consume monitor_json_queue"
    assert re.search(perms[f"{base_user}_monitor"]["write"], "") \
        and not re.search(perms[f"{base_user}_monitor"]["write"], MONITOR_JSON_QUEUE), \
        "monitor must be a pure consumer (no write access to any queue)"


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])