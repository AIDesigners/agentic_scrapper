"""
Global per-user credentials resolution (~/app.conf).

The container Dockerfile writes the per-user base credentials pair
(USERNAME / SSH_PASSWORD) into the JSON config file ~/app.conf (the "env"
section, shared with the stealth-browser MCP server config), and the
docker-compose services are provisioned from the same two values - so that
file is the single source of truth for all service credentials and the
agents no longer hardcode them.

The pipeline gradually moves every service onto the dedicated per-service
account scheme: the service (agent) name is composed into the base pair as
a "_"-suffixed suffix -

    username = f"{USERNAME}_{service}"
    password = f"{SSH_PASSWORD}_{service}"

(e.g. the RabbitMQ broker's role users, provisioned by
docker/init_rabbitmq.sh); a service not migrated to the scheme yet keeps
the raw base pair (service=None).

File selection mirrors StealthMCPManager.build_server_config(): the
STEALTH_MCP_CONFIG_FILE environment variable takes precedence, ~/app.conf
is the fallback.

Usage:
    from app_conf import read_app_credentials

    # The dedicated per-service account (the pipeline agents)
    user, password = read_app_credentials(service="scrapper")

    # The raw base pair (a service not migrated to the scheme yet)
    user, password = read_app_credentials()
"""

import json
import logging
import os
from typing import Optional, Tuple

logger = logging.getLogger(__name__)
logger.propagate = False
logger.handlers.clear()
logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('(%(funcName)s:%(lineno)d) %(message)s')
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# The config-file location override (mirrors
# StealthMCPManager.build_server_config()).
ENV_CONFIG_FILE = "STEALTH_MCP_CONFIG_FILE"


def read_app_credentials(
    service: Optional[str] = None,
    defaults: Optional[Tuple[str, str]] = None
) -> Tuple[str, str]:
    """
    Read the service credentials from the per-user app.conf JSON config file.

    The container Dockerfile writes the base pair (USERNAME / SSH_PASSWORD)
    into ~/app.conf (the "env" section, alongside the stealth-browser MCP
    settings), and the docker-compose services are provisioned from the
    same values - so the file carries the exact base credentials. The
    returned pair depends on `service`:
      * service=<name> - the dedicated per-service account composed from
        the base pair and the service name:
        (f"{USERNAME}_{name}", f"{SSH_PASSWORD}_{name}");
      * service=None   - the raw base pair (USERNAME, SSH_PASSWORD) for a
        service not migrated to the per-service scheme yet.
    A missing / invalid file (or missing / empty USERNAME or SSH_PASSWORD
    keys) is not fatal: the `defaults` pair is returned instead (a warning
    is logged), so each caller keeps its own legacy fallback.

    Args:
        service (Optional[str]): The service (agent) name of the component
            the caller talks to - composed into the base pair as a
            "_"-suffixed suffix to get the dedicated account. None for the
            raw base pair.
        defaults (Optional[Tuple[str, str]]): The (username, password) pair
            returned when the file is unusable or lacks a credential key.
    Returns:
        Tuple[str, str]: The (username, password) credentials.
    """
    fname = os.getenv(ENV_CONFIG_FILE, "").strip() or os.path.expanduser("~/app.conf")
    try :
        with open(fname, "r", encoding="utf-8") as f:
            data = json.load(f)
        env = data.get("env") if isinstance(data, dict) else None
        if isinstance(env, dict) :
            user = str(env.get("USERNAME", "")).strip()
            pw = str(env.get("SSH_PASSWORD", "")).strip()
            if user and pw :
                if service :
                    return f"{user}_{service}", f"{pw}_{service}"
                return user, pw
        logger.warning(f"Credentials: {fname} lacks env.USERNAME / env.SSH_PASSWORD - falling back to the defaults")
    except (OSError, ValueError) as e :
        logger.warning(f"Credentials: {fname} not usable ({e}) - falling back to the defaults")
    if defaults is None :
        defaults = ("", "")
    return defaults
