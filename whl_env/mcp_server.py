"""Model Context Protocol server exposing the three collection tools."""

from whl_env import agent_tools


def create_server():
    """Build the MCP server; MCP is an optional dependency."""
    try:
        from mcp.server.fastmcp import FastMCP  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise RuntimeError(
            "MCP support requires the optional dependency; install with "
            "`pip install 'whl-env[agent]'`.") from exc

    server = FastMCP("whl-env")
    server.tool()(agent_tools.collect_hardware_info)
    server.tool()(agent_tools.collect_software_info)
    server.tool()(agent_tools.collect_system_logs)
    return server


def main():
    """Run the MCP server over stdio for local agent integrations."""
    create_server().run(transport="stdio")
