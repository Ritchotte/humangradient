"""Every setting, read from the environment once. See .env.example."""

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

LOCAL_SECRET = "only for local use"


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    database_url: str = field(
        default_factory=lambda: env("DATABASE_URL", "postgresql://localhost/human_gradient")
    )
    mode: str = field(default_factory=lambda: env("MODE", "demo"))  # demo or public
    brain: str = field(default_factory=lambda: env("BRAIN", "fake"))  # fake or gemma
    admin_token: str = field(default_factory=lambda: env("ADMIN_TOKEN"))
    ip_secret: str = field(default_factory=lambda: env("IP_SECRET", LOCAL_SECRET))
    site_origin: str = field(default_factory=lambda: env("SITE_ORIGIN", "http://localhost:5173"))
    online: bool = field(default_factory=lambda: env("ONLINE") == "1")
    # Behind some hosts the visitor's address is only in a header. Anywhere else
    # people could fake that header, so it's off unless I turn it on.
    trust_proxy: bool = field(default_factory=lambda: env("TRUST_PROXY") == "1")
    turnstile_secret: str = field(default_factory=lambda: env("TURNSTILE_SECRET"))
    smtp_url: str = field(default_factory=lambda: env("SMTP_URL"))
    alert_email: str = field(default_factory=lambda: env("ALERT_EMAIL"))
    adapters: Path = field(default_factory=lambda: Path(env("ADAPTERS", "data/adapters")))
    gpu_price: float = field(default_factory=lambda: float(env("GPU_DOLLARS_PER_SECOND", "0")))
    rounds: int = 5
    # Called once a trained add-on is on disk, for hosts that need to be told.
    saved: Callable[[], object] = lambda: None
    pool_connections: int = field(default_factory=lambda: int(env("POOL_CONNECTIONS", "10")))
    answers_per_browser: int = 20
    # A classroom can share one address, so this is much higher.
    answers_per_address: int = field(default_factory=lambda: int(env("ANSWERS_PER_ADDRESS", "200")))

    def check(self) -> None:
        """Refuse to start online with settings that are only fine on a laptop."""
        if not self.online:
            return
        if min(len(self.admin_token), len(self.ip_secret)) < 20 or self.ip_secret == LOCAL_SECRET:
            raise RuntimeError("ADMIN_TOKEN and IP_SECRET need 20 characters or more online.")
        if self.mode == "public" and not self.turnstile_secret:
            raise RuntimeError("The public run needs the bot check. Set TURNSTILE_SECRET.")

    @property
    def places_per_network(self) -> int:
        """How many of a question's five places one network can take.

        Browser ids are free to make up, so in the public run "two people agree"
        has to mean two networks. In the demo, friends in one room can finish a
        round together, but can never take every place.
        """
        return 4 if self.mode == "demo" else 1

    @property
    def round_size(self) -> int:
        # Five friends answering five questions each can finish a demo round.
        return 5 if self.mode == "demo" else 10
