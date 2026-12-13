"""Check imports and code structure in the battery package."""

import ast
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

from scripts.check_code_shapes import shape_violations

ALLOWED_LAYERS = {
    "domain": set(),
    "data": {"domain"},
    "science": {"domain"},
    "simulation": {"domain", "science"},
    "ml": {"domain", "science", "simulation"},
    "tools": {"domain", "data", "science", "simulation", "ml"},
    "workflows": {"domain", "tools"},
}
TOOL_CONTRACTS = {"capabilities", "registry", "schemas"}
TOOL_CONTRACT_LAYERS = {
    "schemas": {"domain", "science"},
    "capabilities": {"domain", "science"},
    "registry": {"domain"},
}
TOOL_CONTRACT_DEPENDENCIES = {
    "schemas": set(),
    "capabilities": {"schemas"},
    "registry": {"capabilities", "schemas"},
}
AGENT_PACKAGES = {
    "anthropic",
    "autogen",
    "crewai",
    "langchain",
    "langgraph",
    "openai",
    "pydantic_ai",
}
PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "battery"


def imports(tree: ast.AST, package: str) -> Iterator[tuple[int, str]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            yield from ((node.lineno, f"{module}.{alias.name}") for alias in node.names)


def violation(source: tuple[str, ...], target: str) -> str | None:
    root, *parts = target.split(".")
    layer = source[1] if len(source) > 1 else ""
    module = source[2] if len(source) > 2 else ""
    if root in AGENT_PACKAGES:
        return "keep agent SDKs outside the battery package"
    if (
        root == "fastmcp"
        or target == "mcp.server.fastmcp"
        or target.startswith("mcp.server.fastmcp.")
    ):
        return "use mcp.server.mcpserver.MCPServer instead of FastMCP"
    if root == "mcp" and source != ("battery", "tools", "mcp_server"):
        return "import MCP only in battery.tools.mcp_server"
    if root != "battery":
        if layer == "domain" and root not in sys.stdlib_module_names | {"pydantic"}:
            return "domain metadata uses the standard library and Pydantic"
        return None

    if not parts or parts[0] == "*":
        return "import a specific battery module"
    imported_layer = parts[0]
    if imported_layer != layer and imported_layer not in ALLOWED_LAYERS.get(layer, set()):
        return f"{imported_layer!r} is outside the allowed dependencies for {layer or 'battery'}"

    imported_module = parts[1] if len(parts) > 1 else ""
    if imported_layer == "tools" and layer == "workflows":
        if imported_module not in TOOL_CONTRACTS:
            return "use a tool contract instead of a concrete handler or transport"
    if layer == "tools":
        if not module:
            return "keep battery.tools package initialization independent of concrete modules"
        if module in TOOL_CONTRACTS:
            if imported_layer == "tools":
                if imported_module not in TOOL_CONTRACT_DEPENDENCIES[module]:
                    return "use a lower-level tool contract"
            elif imported_layer not in TOOL_CONTRACT_LAYERS[module]:
                return "keep tool contracts independent of storage and execution"
    if layer == "data" and module != "adapters" and imported_layer == "data":
        if imported_module == "adapters":
            return "keep repository interfaces and validation independent of storage adapters"
    return None


def check_module(path: Path, source_text: str) -> list[str]:
    parts = ("battery", *path.with_suffix("").parts)
    package = ".".join(parts[:-1])
    module = parts[:-1] if parts[-1] == "__init__" else parts
    tree = ast.parse(source_text, filename=str(path))
    diagnostics = []
    if len(module) > 1 and module[1] not in ALLOWED_LAYERS:
        diagnostics.append(f"battery/{path}:1: declare the layer in check_architecture.py")
    try:
        for line, target in imports(tree, package):
            if reason := violation(module, target):
                diagnostics.append(f"battery/{path}:{line}: {reason} ({target})")
    except ImportError as error:
        diagnostics.append(f"battery/{path}: {error}")
    diagnostics.extend(
        f"battery/{path}:{line}: {reason}" for line, reason in shape_violations(path, tree)
    )
    return diagnostics


def main() -> int:
    diagnostics = [
        diagnostic
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for diagnostic in check_module(
            path.relative_to(PACKAGE_ROOT), path.read_text(encoding="utf-8")
        )
    ]
    if diagnostics:
        print("\n".join(diagnostics), file=sys.stderr)
        return 1
    print("Battery architecture checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
