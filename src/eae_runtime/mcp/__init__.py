"""Optional stdio MCP server (`eae-mcp`) wrapping outputs in <untrusted_data>."""

from eae_runtime.mcp.server import EAEStdioMCPServer, main

__all__ = ["EAEStdioMCPServer", "main"]
