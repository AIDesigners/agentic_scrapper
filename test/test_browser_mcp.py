"""
Tests for the stealth-browser MCP configuration and browser connectivity.

Covers three layers:
1. Browser existence - static checks that the browser executable and the
   Chrome engine it wraps are present and executable.
2. Config loading - read_server_config() / build_server_config():
   the per-user ~/app.conf JSON file (Dockerfile-generated), defaults
   fallback, partial / invalid files and file selection via
   STEALTH_MCP_CONFIG_FILE.
3. Browser connectivity - end-to-end: stdio MCP session -> spawn_browser
   (headed, on the container X display) -> navigate to a real page ->
   read back url/title -> close.

Layer 3 is skipped when the production container stack (browser + X
display) is not available, e.g. when running on a bare host.
"""

import json
import logging
import os
import shutil
import subprocess
import sys

import pytest

# Add the crawler directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'crawler'))

from web_tools import StealthMCPManager

DEFAULT_CONFIG_FILE = StealthMCPManager.DEFAULT_CONFIG_FILE
LOGGER = logging.getLogger("browser-mcp-test")


def _x_display_available(display: str) -> bool:
    """Probe an X display with xdpyinfo (no side effects)."""
    try:
        proc = subprocess.run(
            ["xdpyinfo"],
            env={**os.environ, "DISPLAY": display},
            capture_output=True,
            timeout=10,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


class TestBrowserExists:
    """Static existence checks for the container browser stack."""

    def test_browser_executable_exists(self):
        manager = StealthMCPManager(logger=LOGGER)
        server = manager._server_config["stealth-browser"]
        browser = server["env"]["STEALTH_BROWSER_EXECUTABLE"]
        assert os.path.isfile(browser), f"browser executable not found: {browser}"
        assert os.access(browser, os.X_OK), f"browser executable not executable: {browser}"

    def test_chrome_engine_on_path(self):
        # The /usr/local/bin/chromium wrapper execs the engine by bare name,
        # so it must resolve through PATH.
        engine = shutil.which("google-chrome")
        assert engine, "google-chrome engine not found on PATH (required by the chromium wrapper)"

    def test_command_from_config_is_executable(self):
        manager = StealthMCPManager(logger=LOGGER)
        command = manager._server_config["stealth-browser"]["command"]
        assert os.path.isfile(command), f"MCP server command not found: {command}"
        assert os.access(command, os.X_OK), f"MCP server command not executable: {command}"


class TestReadServerConfig:
    """read_server_config(): defaults, JSON merge, error handling."""

    @pytest.fixture
    def manager(self):
        return StealthMCPManager(logger=LOGGER)

    def test_shipped_config_file(self, manager):
        # The file for the current setup must exist and carry it.
        assert os.path.isfile(DEFAULT_CONFIG_FILE), f"config file not found: {DEFAULT_CONFIG_FILE}"
        config = manager.read_server_config(DEFAULT_CONFIG_FILE)
        assert config["transport"] == "stdio"
        assert os.path.isfile(config["command"]), f"command not found: {config['command']}"
        assert os.access(config["command"], os.X_OK)
        assert config["args"] == []
        assert config["env"]["DISPLAY"] == ":1"
        assert config["env"]["STEALTH_BROWSER_EXECUTABLE"] == StealthMCPManager.DEFAULT_BROWSER
        # The nodriver-based server ignores the legacy variables - they must
        # not leak into the server environment.
        for dead in ("CHROME_PATH", "BROWSER_EXECUTABLE_PATH", "PUPPETEER_EXECUTABLE_PATH"):
            assert dead not in config["env"], f"legacy variable {dead} must not be set"

    def test_missing_file_returns_defaults(self, manager, tmp_path):
        config = manager.read_server_config(str(tmp_path / "does-not-exist.json"))
        assert config["transport"] == StealthMCPManager.DEFAULT_TRANSPORT
        assert config["command"] == StealthMCPManager.DEFAULT_COMMAND
        assert config["args"] == list(StealthMCPManager.DEFAULT_ARGS)
        assert config["env"] == {
            "DISPLAY": StealthMCPManager.DEFAULT_DISPLAY,
            "STEALTH_BROWSER_EXECUTABLE": StealthMCPManager.DEFAULT_BROWSER,
        }

    def test_invalid_json_returns_defaults(self, manager, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        config = manager.read_server_config(str(bad))
        assert config["command"] == StealthMCPManager.DEFAULT_COMMAND
        assert config["env"]["DISPLAY"] == StealthMCPManager.DEFAULT_DISPLAY

    def test_partial_file_merges_over_defaults(self, manager, tmp_path):
        partial = tmp_path / "partial.json"
        partial.write_text(json.dumps({"env": {"DISPLAY": ":2"}}), encoding="utf-8")
        config = manager.read_server_config(str(partial))
        assert config["env"]["DISPLAY"] == ":2"
        # Untouched keys keep their defaults.
        assert config["env"]["STEALTH_BROWSER_EXECUTABLE"] == StealthMCPManager.DEFAULT_BROWSER
        assert config["transport"] == StealthMCPManager.DEFAULT_TRANSPORT
        assert config["command"] == StealthMCPManager.DEFAULT_COMMAND
        assert config["args"] == list(StealthMCPManager.DEFAULT_ARGS)

    def test_full_file_overrides_defaults(self, manager, tmp_path):
        full = tmp_path / "full.json"
        full.write_text(json.dumps({
            "transport": "http",
            "command": "/usr/bin/env stealth-browser-mcp",
            "args": ["--debug"],
            "env": {"DISPLAY": ":3", "STEALTH_BROWSER_EXECUTABLE": "/usr/bin/google-chrome"}
        }), encoding="utf-8")
        config = manager.read_server_config(str(full))
        assert config["transport"] == "http"
        assert config["command"] == "/usr/bin/env stealth-browser-mcp"
        assert config["args"] == ["--debug"]
        assert config["env"]["DISPLAY"] == ":3"
        assert config["env"]["STEALTH_BROWSER_EXECUTABLE"] == "/usr/bin/google-chrome"

    def test_wrong_typed_keys_fall_back_to_defaults(self, manager, tmp_path):
        weird = tmp_path / "weird.json"
        weird.write_text(json.dumps(
            {"transport": 42, "command": "  ", "args": "nope", "env": 7}), encoding="utf-8")
        config = manager.read_server_config(str(weird))
        assert config["transport"] == StealthMCPManager.DEFAULT_TRANSPORT
        assert config["command"] == StealthMCPManager.DEFAULT_COMMAND
        assert config["args"] == list(StealthMCPManager.DEFAULT_ARGS)
        assert config["env"]["DISPLAY"] == StealthMCPManager.DEFAULT_DISPLAY


class TestBuildServerConfig:
    """build_server_config(): file selection and wrapping."""

    def test_uses_default_file(self, monkeypatch):
        monkeypatch.delenv(StealthMCPManager.ENV_CONFIG_FILE, raising=False)
        manager = StealthMCPManager(logger=LOGGER)
        expected = manager.read_server_config(DEFAULT_CONFIG_FILE)
        assert manager._server_config == {"stealth-browser": expected}
        assert expected["env"]["STEALTH_BROWSER_EXECUTABLE"] == StealthMCPManager.DEFAULT_BROWSER

    def test_env_selects_alternate_file(self, monkeypatch, tmp_path):
        alt = tmp_path / "alt.json"
        alt.write_text(json.dumps({"env": {"DISPLAY": ":7"}}), encoding="utf-8")
        monkeypatch.setenv(StealthMCPManager.ENV_CONFIG_FILE, str(alt))
        manager = StealthMCPManager(logger=LOGGER)
        assert manager._server_config["stealth-browser"]["env"]["DISPLAY"] == ":7"

    def test_constructor_loads_config(self):
        manager = StealthMCPManager(logger=LOGGER)
        assert manager._server_config["stealth-browser"]["transport"] == "stdio"
        assert manager._mcp_session is None


@pytest.mark.asyncio
class TestBrowserMCPConnectivity:
    """End-to-end: stdio session -> spawn_browser -> navigate -> close."""

    async def test_spawn_navigate_and_close(self):
        manager = StealthMCPManager(logger=LOGGER)
        server = manager._server_config["stealth-browser"]
        browser = server["env"]["STEALTH_BROWSER_EXECUTABLE"]
        if not (os.path.isfile(browser) and os.access(browser, os.X_OK)):
            pytest.skip(f"browser executable not available: {browser}")
        if not _x_display_available(server["env"]["DISPLAY"]):
            pytest.skip(f"no X display on {server['env']['DISPLAY']} (run inside the app container)")

        async with manager:
            code = await manager.connect()
            assert code == manager.ERROR_MCP_CODES_NUMS["ERROR_MCP_OK"], f"connect failed: {code}"

            code = await manager.create_managed_browser(headless=False)
            assert code == manager.ERROR_MCP_CODES_NUMS["ERROR_MCP_OK"], f"spawn_browser failed: {code}"
            assert manager.managed_browser is not None

            # Real page round-trip: the navigate tool returns url/title/success.
            result = await manager.managed_browser.navigate("https://example.com")
            assert result is not None, "navigate to https://example.com returned no result"
            data = json.loads(result.content[0].text)
            assert data.get("success") is True, f"navigate failed: {data}"
            assert data.get("url", "").startswith("https://example.com"), f"unexpected url: {data}"
            assert data.get("title"), f"empty page title: {data}"

        # __aexit__ -> disconnect() must have torn everything down.
        assert manager._mcp_session is None
        assert manager.managed_browser is None
