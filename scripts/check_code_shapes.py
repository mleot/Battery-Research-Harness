"""Structural rules for scientific APIs and Pydantic contracts."""

import ast
from collections.abc import Iterator
from pathlib import Path

DOMAIN_BASE = Path("domain/base.py")
HANDLERS = Path("tools/handlers.py")
MCP_SERVER = Path("tools/mcp_server.py")
SCHEMAS = Path("tools/schemas.py")
INPUT_CONTRACT_SUFFIXES = ("Request", "Selection", "Range")
UNTYPED_CONTRACTS = {
    "Any",
    "Dict",
    "List",
    "Mapping",
    "MutableMapping",
    "Set",
    "Tuple",
    "bool",
    "bytes",
    "dict",
    "float",
    "int",
    "list",
    "object",
    "set",
    "str",
    "tuple",
}
DOMAIN_CONFIG = {"extra": "forbid", "frozen": True, "allow_inf_nan": False}


def import_aliases(tree: ast.Module) -> dict[str, str]:
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for name in node.names:
                root = name.name.split(".")[0]
                aliases[name.asname or root] = name.name if name.asname else root
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            for name in node.names:
                aliases[name.asname or name.name] = f"{node.module}.{name.name}"
    return aliases


def qualified_name(expression: ast.expr, aliases: dict[str, str]) -> str:
    spelling = ast.unparse(expression)
    root, separator, attribute = spelling.partition(".")
    return aliases.get(root, root) + separator + attribute


def named_contract(annotation: ast.expr | None, aliases: dict[str, str]) -> bool:
    if annotation is None:
        return False
    if isinstance(annotation, ast.Constant):
        if not isinstance(annotation.value, str):
            return False
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return False
    # A parameterized model is valid. A parameterized mapping is still a mapping.
    reference = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return isinstance(reference, ast.Name | ast.Attribute) and (
        qualified_name(reference, aliases).rsplit(".", 1)[-1] not in UNTYPED_CONTRACTS
    )


def model_configs(node: ast.ClassDef) -> Iterator[ast.expr | None]:
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "model_config" for target in targets):
            yield statement.value


def pydantic_symbol(expression: ast.expr, name: str, aliases: dict[str, str]) -> bool:
    path = qualified_name(expression, aliases).split(".")
    return path[0] == "pydantic" and path[-1] == name


def valid_domain_config(configs: list[ast.expr | None], aliases: dict[str, str]) -> bool:
    if len(configs) != 1 or not isinstance(configs[0], ast.Call):
        return False
    config = configs[0]
    if (
        not pydantic_symbol(config.func, "ConfigDict", aliases)
        or config.args
        or any(keyword.arg is None for keyword in config.keywords)
    ):
        return False
    options = {
        keyword.arg: keyword.value.value
        for keyword in config.keywords
        if isinstance(keyword.value, ast.Constant)
    }
    return all(
        key in options and type(options[key]) is type(value) and options[key] == value
        for key, value in DOMAIN_CONFIG.items()
    )


def function_violations(
    path: Path, node: ast.FunctionDef | ast.AsyncFunctionDef, aliases: dict[str, str]
) -> Iterator[str]:
    if node.name.startswith("_"):
        return
    args = node.args
    if path.parts[0] == "science" and (args.vararg or args.kwarg):
        yield "BR101: public science functions must declare parameters without *args or **kwargs"
    if path == HANDLERS:
        positional = [*args.posonlyargs, *args.args]
        if (
            len(positional) != 1
            or args.defaults
            or not named_contract(positional[0].annotation, aliases)
            or args.vararg
            or args.kwarg
        ):
            yield "BR102: use one required named request type and keyword-only dependencies"
        if not named_contract(node.returns, aliases):
            yield "BR103: return a named result type from a public tool handler"
        if positional:
            request_name = positional[0].arg
            used_names = {
                child.id
                for child in ast.walk(node)
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
            }
            if request_name not in used_names:
                yield f"BR304: public tool handler '{node.name}' must use its '{request_name}' input"


def class_violations(
    path: Path,
    node: ast.ClassDef,
    aliases: dict[str, str],
    *,
    domain_subclasses: set[str] | None = None,
) -> Iterator[str]:
    raw_model = any(pydantic_symbol(base, "BaseModel", aliases) for base in node.bases)
    is_domain_base = path == DOMAIN_BASE and node.name == "DomainModel"
    configs = list(model_configs(node))
    if raw_model and not is_domain_base:
        yield "BR201: inherit from DomainModel instead of using Pydantic BaseModel directly"
    if is_domain_base and (not raw_model or not valid_domain_config(configs, aliases)):
        yield "BR202: DomainModel needs BaseModel and ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)"
    if configs and not is_domain_base:
        yield "BR203: define model_config centrally in DomainModel"
    if path == SCHEMAS and not node.name.startswith("_"):
        if domain_subclasses is not None and node.name not in domain_subclasses:
            yield (
                f"BR303: public schema class '{node.name}' must inherit from DomainModel "
                "(or a DomainModel subclass)"
            )
        if not ast.get_docstring(node):
            yield f"BR303: public schema class '{node.name}' must have a docstring for JSON schema"


def _is_input_contract_class(path: Path, name: str) -> bool:
    if name.startswith("_"):
        return False
    if path == SCHEMAS:
        return name.endswith(INPUT_CONTRACT_SUFFIXES)
    if path.parts[0] == "science":
        return name.endswith("Spec")
    return False


def _is_classvar_annotation(annotation: ast.expr, aliases: dict[str, str]) -> bool:
    target = annotation.value if isinstance(annotation, ast.Subscript) else annotation
    return qualified_name(target, aliases).rsplit(".", 1)[-1] == "ClassVar"


def _has_field_description(value: ast.expr | None, aliases: dict[str, str]) -> bool:
    if not isinstance(value, ast.Call) or not pydantic_symbol(value.func, "Field", aliases):
        return False
    for keyword in value.keywords:
        if keyword.arg == "description":
            return (
                isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
                and bool(keyword.value.value.strip())
            )
    return False


def _input_field_violations(
    path: Path, node: ast.ClassDef, aliases: dict[str, str]
) -> Iterator[tuple[int, str]]:
    if not _is_input_contract_class(path, node.name):
        return
    for statement in node.body:
        if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
            continue
        field_name = statement.target.id
        if (
            field_name.startswith("_")
            or field_name == "model_config"
            or _is_classvar_annotation(statement.annotation, aliases)
        ):
            continue
        if not _has_field_description(statement.value, aliases):
            yield (
                statement.lineno,
                f"BR301: input contract field '{node.name}.{field_name}' must declare a non-empty Field(description=...)",
            )


def _domain_model_subclasses(tree: ast.Module, aliases: dict[str, str]) -> set[str]:
    known = {"DomainModel"}
    changed = True
    while changed:
        changed = False
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name in known:
                continue
            base_names = {qualified_name(base, aliases).rsplit(".", 1)[-1] for base in node.bases}
            if base_names & known:
                known.add(node.name)
                changed = True
    return known


def _mcp_server_violations(path: Path, tree: ast.Module) -> Iterator[tuple[int, str]]:
    if path != MCP_SERVER:
        return
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"add_tool", "tool", "from_function"}
        ):
            yield (
                node.lineno,
                f"BR302: register strict Tool objects via MCPServer(..., tools=...) instead of {node.func.attr}()",
            )


def shape_violations(path: Path, tree: ast.Module) -> Iterator[tuple[int, str]]:
    aliases = import_aliases(tree)
    domain_subclasses = _domain_model_subclasses(tree, aliases) if path == SCHEMAS else set()
    yield from _mcp_server_violations(path, tree)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield from (
                (node.lineno, reason) for reason in function_violations(path, node, aliases)
            )
        elif isinstance(node, ast.ClassDef):
            yield from (
                (node.lineno, reason)
                for reason in class_violations(
                    path, node, aliases, domain_subclasses=domain_subclasses
                )
            )
            yield from _input_field_violations(path, node, aliases)
