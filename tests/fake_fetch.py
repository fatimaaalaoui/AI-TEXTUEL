"""Faux serveur fetch (même interface que mcp-server-fetch : fetch(url, max_length...))."""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake-fetch")


@mcp.tool()
def fetch(url: str, max_length: int = 5000, start_index: int = 0, raw: bool = False) -> str:
    return f"PAGE {url} " + "xx " * 2000


if __name__ == "__main__":
    mcp.run()
