"""Faux serveur de recherche web (DuckDuckGo : search(query, max_results)). FAKE_EMPTY=1 : « No results »."""
import os
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake-ddg")


@mcp.tool()
def search(query: str, max_results: int = 10) -> str:
    if os.getenv("FAKE_EMPTY") == "1":
        return "No results were found for your search query."
    return "\n".join(f"{i}. Résultat sur {query} - https://example.org/{i}" for i in range(1, max_results + 1))


@mcp.tool()
def fetch_content(url: str) -> str:
    return "non autorisé"


if __name__ == "__main__":
    mcp.run()
