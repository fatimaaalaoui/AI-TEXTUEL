"""Lecture MCP bornée. Priorité aux README, puis exemples et documentation."""
import re
from urllib.parse import quote

from github_payload import file_text, payload
from ..models import RawDoc
from .base import Collector

CODE = (".py", ".js", ".ts", ".java", ".cpp", ".rs", ".r", ".go", ".jl")
DOC = (".md", ".rst", ".txt", ".mdx")


def candidates(listing, folder):
    if isinstance(listing, dict):
        listing = listing.get("entries", listing.get("items", []))
    if not isinstance(listing, list):
        return []
    paths = []
    for entry in listing:
        if not isinstance(entry, dict) or entry.get("type", "file") != "file":
            continue
        path = entry.get("path") or folder + str(entry.get("name", ""))
        if not isinstance(path, str) or not path.startswith(folder):
            continue
        if re.fullmatch(r"[\w-][\w .-]*", path[len(folder):]):
            paths.append(path)
    return sorted(paths, key=lambda p: (not p.lower().endswith(CODE), p.lower()))


class GithubCollector(Collector):
    name, needs = "github", ("github_search_repos", "github_get_file")

    def collect(self, query, notion):
        search = self.call("github_search_repos", query=query.text)
        if not self.usable(search):
            return []
        data = payload(search)
        repos = data.get("items") if isinstance(data, dict) else data
        if not isinstance(repos, list) or not repos:
            search.update(empty=True, empty_reason="GitHub : aucun dépôt")
            return []
        docs = []
        targets = []
        for repo in repos[:2]:
            full = repo.get("full_name") if isinstance(repo, dict) else None
            if not isinstance(full, str) or not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", full):
                continue
            targets.append(repo)
            self.read(repo, "README.md", docs)
        if not targets:
            return docs
        repo = targets[0]
        calls = len(targets) + 1
        found = set()
        folders = ["", "src/", "examples/", "docs/"]
        while folders:
            folder = folders.pop(0)
            if (folder == "examples/" and "code" in found) or (folder == "docs/" and "doc" in found):
                continue
            if calls >= 7 or found == {"code", "doc"}:
                break
            listing = self.fetch(repo, folder.rstrip("/"))
            calls += 1
            if not self.usable(listing):
                continue
            entries = payload(listing)
            if listing.get("resources"):
                entries = payload({"text": file_text(listing)})
            if folder == "src/":
                rows = entries.get("entries", entries.get("items")) if isinstance(entries, dict) else entries
                names = set()
                for row in rows if isinstance(rows, list) else []:
                    if not isinstance(row, dict) or row.get("type") not in ("dir", "directory"):
                        continue
                    name = row.get("name") or str(row.get("path", "")).removeprefix("src/")
                    if isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", name):
                        names.add(name)
                if names:
                    package = repo["full_name"].split("/")[1].lower().replace("-", "_")
                    preferred = min(names, key=lambda n: (n.lower() != package, n))
                    folders.insert(0, f"src/{preferred}/")
            paths = candidates(entries, folder)
            if folder == "":
                paths = [p for p in paths if p.lower() not in ("setup.py", "conftest.py")]
            if folder.startswith("src/"):
                paths.sort(key=lambda p: (p.endswith("/__init__.py"), not p.endswith("/api.py")))
            for path in paths:
                low = path.lower()
                if path == "README.md" or not low.endswith(CODE + DOC):
                    continue
                kind = "code" if low.endswith(CODE) else "doc"
                if kind in found or calls >= 8:
                    continue
                calls += 1
                if self.read(repo, path, docs):
                    found.add(kind)
        return docs

    def fetch(self, repo, path):
        owner, name = repo["full_name"].split("/")
        return self.call("github_get_file", owner=owner, repo=name, path=path)

    def read(self, repo, path, docs):
        result = self.fetch(repo, path)
        text = file_text(result) if self.usable(result) else ""
        if not text:
            return False
        full = repo["full_name"]
        ref = str(repo.get("default_branch") or "HEAD")
        url = f"https://github.com/{full}/blob/{quote(ref)}/{quote(path)}"
        lic = repo.get("license")
        license_id = lic.get("spdx_id") if isinstance(lic, dict) else lic
        sha = re.search(r"SHA:\s*([a-fA-F0-9]{40,64})\b", result.get("raw_text") or result.get("text") or "")
        obj = payload(result)
        meta = {"repository": repo.get("html_url") or f"https://github.com/{full}",
                "path": path, "ref": ref, "license": lic, "description": repo.get("description"),
                "stars": repo.get("stargazers_count"),
                "sha": sha.group(1) if sha else obj.get("sha") if isinstance(obj, dict) else None}
        kind = "code_repository" if path == "README.md" else (
            "source_code" if path.lower().endswith(CODE) else "documentation")
        docs.append(RawDoc("github", f"{full} / {path}", url, text, kind, license_id, meta))
        return True
