"""Hôte + clients MCP (architecture du cours : Host, Client, Server ; Tools, Resources, Prompts).

Un `McpHost` ouvre une connexion client par serveur MCP déclaré dans configs/mcp_servers.json (stdio ou HTTP streamable) :
notre serveur de connaissances et des serveurs existants (arXiv, fetch...). Chaque appel d'outil traverse une chaîne
de middlewares (sécurité, contrôle des appels, monitoring), comme dans la matière « Agentic AI » :
allowlist d'outils -> validation du schéma -> garde d'URL anti-SSRF -> quota -> audit -> garde de sortie.
Le contenu renvoyé par un serveur externe est une DONNÉE non fiable : jamais une instruction.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import jsonschema
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

log = logging.getLogger("f1bis.mcp")
PASSTHROUGH = ("PATH", "HOME", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "UV_SYSTEM_CERTS",
               "UV_NATIVE_TLS", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy")
ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
from security_patterns import INJECTION_PATTERNS


def _leaf_errors(e: BaseException) -> str:
    """Aplati les ExceptionGroup (anyio) pour afficher la vraie cause."""
    if isinstance(e, BaseExceptionGroup):
        return "; ".join(_leaf_errors(x) for x in e.exceptions)
    return f"{type(e).__name__}: {e}"


class McpBlocked(Exception):
    """Appel refusé par un middleware (la raison est renvoyée à l'agent, pas levée jusqu'à l'utilisateur)."""


@dataclass
class CallContext:
    server: str
    tool: str
    args: dict
    cfg: dict
    schema: dict | None = None
    started: float = field(default_factory=time.perf_counter)


# ----------------------------------------------------------------------------- middlewares
class AllowlistMiddleware:
    """Sécurité : seuls les outils listés dans `allow_tools` du serveur peuvent être appelés."""
    def before(self, ctx: CallContext) -> None:
        allow = ctx.cfg.get("allow_tools")
        if allow is not None and ctx.tool not in allow:
            raise McpBlocked(f"outil non autorisé pour le serveur {ctx.server} : {ctx.tool}")


class SchemaMiddleware:
    """Validation des arguments contre l'inputSchema publié par le serveur."""
    def before(self, ctx: CallContext) -> None:
        if ctx.schema:
            try:
                jsonschema.validate(ctx.args, ctx.schema)
            except jsonschema.ValidationError as e:
                raise McpBlocked(f"arguments invalides pour {ctx.tool} : {e.message}")


class UrlGuardMiddleware:
    """Anti-SSRF : tout argument `url` doit être http(s), sur un domaine autorisé, et non privé/local."""
    def before(self, ctx: CallContext) -> None:
        url = ctx.args.get("url")
        if url is None:
            return
        u = urlparse(str(url))
        host = (u.hostname or "").lower()
        if u.scheme not in ("http", "https") or not host:
            raise McpBlocked("URL refusée : schéma non autorisé")
        if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
            raise McpBlocked("URL refusée : hôte local")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
            raise McpBlocked("URL refusée : adresse privée")
        domains = ctx.cfg.get("allowed_domains")
        if domains and not any(host == d or host.endswith("." + d) for d in domains):
            raise McpBlocked(f"URL refusée : domaine hors liste blanche ({host})")
        if ip is None and not domains:       # sans liste blanche, on vérifie la résolution DNS
            try:
                for info in socket.getaddrinfo(host, None):
                    a = ipaddress.ip_address(info[4][0])
                    if a.is_private or a.is_loopback or a.is_link_local:
                        raise McpBlocked("URL refusée : le nom résout vers une adresse privée")
            except socket.gaierror:
                raise McpBlocked("URL refusée : nom non résolu")


class QuotaMiddleware:
    """Contrôle des appels : plafond d'appels par serveur et au total (réinitialisable à chaque requête)."""
    def __init__(self, per_server: int = 5, total: int = 10):
        self.per_server, self.total = per_server, total
        self.reset()

    def reset(self) -> None:
        self.counts: dict[str, int] = {}

    def before(self, ctx: CallContext) -> None:
        if sum(self.counts.values()) >= self.total or self.counts.get(ctx.server, 0) >= ctx.cfg.get("max_calls", self.per_server):
            raise McpBlocked("quota d'appels d'outils dépassé")
        self.counts[ctx.server] = self.counts.get(ctx.server, 0) + 1


class AuditMiddleware:
    """Monitoring : journal des appels (serveur, outil, durée, issue), sans le contenu des réponses."""
    def __init__(self):
        self.records: list[dict] = []

    def after(self, ctx: CallContext, result: dict) -> None:
        rec = {"server": ctx.server, "tool": ctx.tool, "args_keys": sorted(ctx.args),
               "ms": round((time.perf_counter() - ctx.started) * 1000, 1), "ok": result.get("ok"),
               "blocked": result.get("blocked"), "suspicious": result.get("suspicious", False)}
        self.records.append(rec)
        log.info("mcp_call %s", rec)


class OutputGuardMiddleware:
    """Troncature, nettoyage des caractères de contrôle, détection d'injections, marquage non fiable."""
    def after(self, ctx: CallContext, result: dict) -> None:
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", result.get("text", ""))
        limit = ctx.cfg.get("max_output_chars", 4000)
        result["truncated"] = len(text) > limit
        result["text"] = text[:limit]
        result["suspicious"] = bool(INJECTION_PATTERNS.search(result["text"]))
        result["trust"] = ctx.cfg.get("trust", "untrusted")


# ----------------------------------------------------------------------------- hôte
class McpHost:
    def __init__(self, config: dict, middlewares: list | None = None, connect_timeout: float = 90.0):
        self.cfg = config.get("servers", {})
        self.capabilities = config.get("capabilities", {})
        self.quota = QuotaMiddleware(**config.get("quota", {}))
        self.audit = AuditMiddleware()
        self.middlewares = middlewares or [AllowlistMiddleware(), SchemaMiddleware(), UrlGuardMiddleware(),
                                           self.quota, self.audit, OutputGuardMiddleware()]
        self.connect_timeout = connect_timeout
        self.status: dict[str, dict] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, dict[str, dict]] = {}
        self._stops: dict[str, asyncio.Event] = {}
        self._tasks: list[asyncio.Task] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-host")
        self._thread.start()
        self.unavailable: dict[str, str] = {}
        self.resolved: dict[str, dict] = {}

    # ---- boucle asynchrone dans un thread dédié (le pipeline est synchrone)
    def _run(self, coro, timeout: float | None = None):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    @staticmethod
    def _stdio_env(cfg: dict) -> dict:
        """Environnement du sous-processus : variables réseau/certificats non secrètes transmises, plus `env` du serveur."""
        env = {k: os.environ[k] for k in PASSTHROUGH if k in os.environ}
        env.update(cfg.get("env") or {})
        return env

    @contextlib.asynccontextmanager
    async def _transport(self, cfg: dict):
        """Ouvre le transport du serveur : HTTP streamable (`url`) ou stdio (`command`)."""
        if cfg.get("url"):
            async with streamablehttp_client(cfg["url"], headers=cfg.get("headers") or None,
                                             timeout=cfg.get("timeout", 60)) as (r, w, _):
                yield r, w
        else:
            params = StdioServerParameters(command=cfg["command"], args=cfg.get("args", []), env=self._stdio_env(cfg))
            async with stdio_client(params) as (r, w):
                yield r, w

    async def _serve(self, name: str, cfg: dict, ready: asyncio.Future) -> None:
        stop = self._stops[name] = asyncio.Event()
        try:
            async with self._transport(cfg) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    tools = {t.name: {"description": t.description or "", "inputSchema": t.inputSchema}
                             for t in (await session.list_tools()).tools}
                    self._sessions[name], self._tools[name] = session, tools
                    self.status[name] = {"connected": True, "tools": sorted(tools),
                                         "transport": "http" if cfg.get("url") else "stdio"}
                    ready.set_result(True)
                    await stop.wait()
        except BaseException as e:                       # noqa: BLE001 - un serveur en panne ne doit pas tuer l'hôte
            self.status[name] = {"connected": False, "error": _leaf_errors(e)[:300]}
            if not ready.done():
                ready.set_result(False)
        finally:
            self._sessions.pop(name, None)

    async def _start(self) -> None:
        futures = []
        for name, cfg in self.cfg.items():
            if not cfg.get("enabled", True):
                self.status[name] = {"connected": False,
                                     "error": cfg.get("disabled_reason") or "désactivé dans la configuration"}
                continue
            fut = self._loop.create_future()
            self._tasks.append(asyncio.ensure_future(self._serve(name, cfg, fut)))
            futures.append((name, fut))
        for name, fut in futures:
            try:
                await asyncio.wait_for(fut, self.connect_timeout)
            except asyncio.TimeoutError:
                self.status[name] = {"connected": False, "error": f"délai de connexion dépassé ({self.connect_timeout}s)"}

    def start(self) -> "McpHost":
        self._run(self._start())
        self.verify_capabilities()
        return self

    def verify_capabilities(self) -> dict[str, str]:
        """Vérifie que chaque capacité logique pointe vers un outil réel dont les arguments existent."""
        self.unavailable, self.resolved = {}, {}
        for cap, entry in self.capabilities.items():
            reasons = []
            for spec in (entry if isinstance(entry, list) else [entry]):      # liste = solutions de repli, par priorité
                tools = self._tools.get(spec["server"])
                if tools is None:
                    reasons.append(f"serveur {spec['server']} non connecté")
                elif spec["tool"] not in tools:
                    reasons.append(f"outil {spec['tool']} absent (disponibles : {sorted(tools)})")
                else:
                    props = (tools[spec["tool"]]["inputSchema"] or {}).get("properties", {})
                    bad = [a for a in spec.get("args", {}) if props and a not in props]
                    if bad:
                        reasons.append(f"arguments inconnus du serveur : {bad}")
                    else:
                        self.resolved[cap] = spec
                        break
            if cap not in self.resolved:
                self.unavailable[cap] = " | ".join(reasons)
        return self.unavailable

    def spec(self, capability: str) -> dict:
        """Spécification résolue (premier serveur disponible) d'une capacité."""
        return self.resolved[capability]

    def has(self, capability: str) -> bool:
        return capability in self.resolved

    def tools(self) -> list[dict]:
        return [{"server": s, "name": n, **t} for s, ts in self._tools.items() for n, t in ts.items()]

    def new_request(self) -> None:
        self.quota.reset()

    # ---- appel d'outil à travers les middlewares
    def call(self, server: str, tool: str, args: dict | None = None) -> dict:
        args = args or {}
        cfg = self.cfg.get(server, {})
        ctx = CallContext(server, tool, args, cfg, (self._tools.get(server, {}).get(tool) or {}).get("inputSchema"))
        result: dict = {"server": server, "tool": tool, "ok": False, "text": ""}
        try:
            if server not in self._sessions:
                raise McpBlocked(f"serveur {server} non connecté")
            if tool not in self._tools[server]:
                raise McpBlocked(f"outil inconnu : {tool}")
            for m in self.middlewares:
                if hasattr(m, "before"):
                    m.before(ctx)
            raw = self._run(asyncio.wait_for(self._sessions[server].call_tool(tool, args), cfg.get("timeout", 60)),
                            cfg.get("timeout", 60) + 5)
            result.update(ok=not raw.isError, text="\n".join(c.text for c in raw.content if getattr(c, "text", None)),
                          structured=getattr(raw, "structuredContent", None))
            if tool == "get_file_contents":
                from github_payload import resources
                result["resources"] = resources(raw)
                result["raw_clipped"] = len(result["text"]) > 200000
            result["raw_text"] = result["text"][:200000]      # pour l'analyse structurée, avant troncature
        except McpBlocked as e:
            result["blocked"] = str(e)
        except Exception as e:                           # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {e}"[:300]
        for m in self.middlewares:
            if hasattr(m, "after"):
                m.after(ctx, result)
        return result

    def call_json(self, server: str, tool: str, args: dict | None = None):
        """Appel d'un de NOS outils : renvoie la structure JSON (ou lève RuntimeError)."""
        r = self.call(server, tool, args)
        if not r["ok"]:
            raise RuntimeError(r.get("blocked") or r.get("error") or r["text"] or "échec de l'outil MCP")
        s = r.get("structured")
        if s is not None:
            return s.get("result", s)
        return json.loads(r["text"])

    def close(self) -> None:
        async def _stop():
            for ev in self._stops.values():
                ev.set()
            await asyncio.gather(*self._tasks, return_exceptions=True)
        try:
            self._run(_stop(), 15)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)


def expand_env(value, missing: list[str]):
    """Remplace ${VAR} par la variable d'environnement ; les variables absentes sont listées dans `missing`.
    Les secrets ne sont jamais écrits dans les fichiers de configuration."""
    if isinstance(value, str):
        def sub(m):
            v = os.environ.get(m.group(1))
            if not v:
                missing.append(m.group(1))
                return ""
            return v
        return ENV_REF.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v, missing) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v, missing) for k, v in value.items()}
    return value


def load_config(path: str) -> dict:
    """Charge la configuration ; « python » devient l'interpréteur courant, les scripts .py relatifs sont résolus
    depuis la racine du projet, et ${VAR} est remplacé par l'environnement. Un serveur dont un secret manque est
    désactivé avec une raison explicite (il n'est jamais lancé avec une clé vide)."""
    import sys
    path = os.path.abspath(path)
    root = os.path.dirname(os.path.dirname(path))
    cfg = json.load(open(path, encoding="utf-8"))
    for name, s in cfg.get("servers", {}).items():
        if s.get("command") == "python":
            s["command"] = sys.executable
            s["args"] = [os.path.join(root, a) if a.endswith(".py") and not os.path.isabs(a) else a
                         for a in s.get("args", [])]
        missing: list[str] = []
        for key in ("args", "env", "url", "headers"):
            if key in s:
                s[key] = expand_env(s[key], missing)
        if missing:
            s["enabled"] = False
            s["disabled_reason"] = "variable(s) d'environnement manquante(s) : " + ", ".join(sorted(set(missing)))
    return cfg
