"""
tool_rot/config.py
Configuration dataclasses and TOML loading.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ServerConfig:
    """Config for a single upstream MCP server."""
    name: str
    command: Optional[str] = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: Optional[str] = None

    def is_remote(self) -> bool:
        return self.url is not None

    def resolved_env(self) -> dict[str, str]:
        """Merge OS env with config env, expanding ${VAR} references."""
        base = dict(os.environ)
        for k, v in self.env.items():
            if v.startswith("${") and v.endswith("}"):
                var_name = v[2:-1]
                base[k] = os.environ.get(var_name, "")
            else:
                base[k] = v
        return base


@dataclass
class ProxyConfig:
    transport: str = "stdio"
    port: int = 4747
    context_api_port: int = 4748
    context_api_token: Optional[str] = None
    k: int = 3
    max_k: int = 8
    auto_tune_k: bool = False
    always_inject: list[str] = field(default_factory=list)


@dataclass
class RoutingConfig:
    embedder: str = "all-MiniLM-L6-v2"
    index_type: str = "flat"
    ranking_mode: str = "hybrid"
    cache_dir: str = ".tool-rot"


@dataclass
class LoggingConfig:
    session_log: str = ".tool-rot/session.jsonl"
    verbose: bool = False
    log_query_preview: bool = False


@dataclass
class Config:
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    servers: list[ServerConfig] = field(default_factory=list)


def load_config(path: Path) -> Config:
    """Load config from tool-rot.toml. Returns defaults if file missing."""
    if not path.exists():
        return Config()

    with open(path, "rb") as f:
        data = tomllib.load(f)

    config = Config()

    if "proxy" in data:
        p = data["proxy"]
        config.proxy = ProxyConfig(
            transport=p.get("transport", "stdio"),
            port=p.get("port", 4747),
            context_api_port=p.get("context_api_port", 4748),
            context_api_token=_resolve_optional_env(
                p.get("context_api_token")
            )
            or os.environ.get("TOOL_ROT_CONTEXT_TOKEN"),
            k=p.get("k", 3),
            max_k=p.get("max_k", 8),
            auto_tune_k=p.get("auto_tune_k", False),
            always_inject=p.get("always_inject", []),
        )

    if "routing" in data:
        r = data["routing"]
        config.routing = RoutingConfig(
            embedder=r.get("embedder", "all-MiniLM-L6-v2"),
            index_type=r.get("index_type", "flat"),
            ranking_mode=r.get("ranking_mode", "hybrid"),
            cache_dir=r.get("cache_dir", ".tool-rot"),
        )

    if "logging" in data:
        lg = data["logging"]
        config.logging = LoggingConfig(
            session_log=lg.get("session_log", ".tool-rot/session.jsonl"),
            verbose=lg.get("verbose", False),
            log_query_preview=lg.get("log_query_preview", False),
        )

    for srv in data.get("server", []):
        config.servers.append(
            ServerConfig(
                name=srv["name"],
                command=srv.get("command"),
                args=srv.get("args", []),
                env=srv.get("env", {}),
                url=srv.get("url"),
            )
        )

    return config


def _resolve_optional_env(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    if value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1], "")
    return value
