"""Workflow DAG specification, static binding resolution, and schema compilation."""

import heapq
import re
from collections import defaultdict
from datetime import datetime
from enum import Enum
from types import UnionType
from typing import Annotated, Literal, Self, Union, get_args, get_origin

from pydantic import AwareDatetime, Field, JsonValue, TypeAdapter, ValidationError, model_validator

from battery.domain.base import DomainModel, NonBlankText
from battery.domain.diagnostics import AnalysisWarning
from battery.tools.capabilities import ToolCapability
from battery.tools.registry import RegisteredTool, ToolRegistry

_FIELD_SEGMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INDEX_SEGMENT_RE = re.compile(r"^(0|[1-9][0-9]*)$")
_NONE_TYPE = type(None)


def _split_dotted_path(path: str, *, allow_indices: bool, label: str) -> tuple[str, ...]:
    if path != path.strip():
        raise ValueError(f"{label} must not have leading or trailing whitespace: {path!r}")
    segments = path.split(".")
    for segment in segments:
        if not segment:
            raise ValueError(f"{label} contains an empty segment: {path!r}")
        if _FIELD_SEGMENT_RE.match(segment):
            continue
        if allow_indices and _INDEX_SEGMENT_RE.match(segment):
            continue
        raise ValueError(f"{label} contains malformed segment {segment!r}: {path!r}")
    return tuple(segments)


class OutputRef(DomainModel):
    """Dotted path reference to a field or sequence element in an upstream tool result."""

    node_id: NonBlankText
    field_path: NonBlankText

    @model_validator(mode="after")
    def _validate_field_path(self) -> Self:
        _split_dotted_path(self.field_path, allow_indices=True, label="field_path")
        return self


class ArgumentBinding(DomainModel):
    """Binding from an upstream OutputRef to a downstream ToolRequest field path."""

    target_field: NonBlankText
    source: OutputRef

    @model_validator(mode="after")
    def _validate_target_field(self) -> Self:
        _split_dotted_path(self.target_field, allow_indices=False, label="target_field")
        return self


class WorkflowNode(DomainModel):
    """One tool invocation step with literal arguments, bindings, and explicit dependencies."""

    node_id: NonBlankText
    tool_name: NonBlankText
    tool_version: NonBlankText
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    bindings: tuple[ArgumentBinding, ...] = ()
    depends_on: tuple[NonBlankText, ...] = ()

    @model_validator(mode="after")
    def _validate_node(self) -> Self:
        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"node {self.node_id!r} has duplicate depends_on entries")
        if self.node_id in self.depends_on:
            raise ValueError(f"node {self.node_id!r} cannot depend on itself")

        targets = [binding.target_field for binding in self.bindings]
        if len(set(targets)) != len(targets):
            raise ValueError(f"node {self.node_id!r} has duplicate target_field bindings")
        sorted_targets = sorted(targets)
        for index in range(len(sorted_targets) - 1):
            earlier = sorted_targets[index]
            later = sorted_targets[index + 1]
            if later.startswith(f"{earlier}."):
                raise ValueError(
                    f"node {self.node_id!r} has overlapping target_field bindings: "
                    f"{earlier!r} and {later!r}"
                )

        dependency_set = set(self.depends_on)
        for binding in self.bindings:
            if binding.source.node_id not in dependency_set:
                raise ValueError(
                    f"node {self.node_id!r} binding for {binding.target_field!r} references "
                    f"{binding.source.node_id!r}, which is not listed in depends_on"
                )
        return self


def _topological_order(nodes: tuple[WorkflowNode, ...]) -> tuple[str, ...]:
    index_by_id: dict[str, int] = {}
    for index, node in enumerate(nodes):
        if node.node_id in index_by_id:
            raise ValueError(f"duplicate node_id in workflow: {node.node_id!r}")
        index_by_id[node.node_id] = index

    in_degree: dict[str, int] = {}
    dependents: dict[str, list[int]] = defaultdict(list)
    for index, node in enumerate(nodes):
        for dep_id in node.depends_on:
            if dep_id not in index_by_id:
                raise ValueError(f"node {node.node_id!r} depends on unknown node {dep_id!r}")
            dependents[dep_id].append(index)
        in_degree[node.node_id] = len(node.depends_on)

    # Min-heap keyed by declaration index yields deterministic topological order.
    ready: list[int] = [index for index, node in enumerate(nodes) if in_degree[node.node_id] == 0]
    heapq.heapify(ready)

    order: list[str] = []
    while ready:
        current_index = heapq.heappop(ready)
        current_id = nodes[current_index].node_id
        order.append(current_id)
        for dependent_index in dependents[current_id]:
            dependent_id = nodes[dependent_index].node_id
            in_degree[dependent_id] -= 1
            if in_degree[dependent_id] == 0:
                heapq.heappush(ready, dependent_index)

    if len(order) != len(nodes):
        raise ValueError("workflow contains a dependency cycle")
    return tuple(order)


class WorkflowSpec(DomainModel):
    """Declarative DAG specification of tool calls and typed dataflow bindings."""

    workflow_id: NonBlankText
    objective: NonBlankText
    nodes: tuple[WorkflowNode, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_dag(self) -> Self:
        _topological_order(self.nodes)
        return self


class WorkflowCompilationError(ValueError):
    """Raised when static workflow compilation produces one or more error diagnostics."""

    def __init__(self, diagnostics: tuple[AnalysisWarning, ...]) -> None:
        self.diagnostics = diagnostics
        summary = "; ".join(f"{diag.code}: {diag.message}" for diag in diagnostics)
        super().__init__(summary or "workflow compilation failed")


class CompiledBinding(DomainModel):
    """Type-checked binding resolved against upstream result and downstream request schemas."""

    target_field: NonBlankText
    source: OutputRef
    source_type: NonBlankText
    target_type: NonBlankText


class CompiledNode(DomainModel):
    """One validated workflow node carrying its resolved tool identity and bindings."""

    node_id: NonBlankText
    tool_name: NonBlankText
    tool_version: NonBlankText
    capability: ToolCapability
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    bindings: tuple[CompiledBinding, ...] = ()
    depends_on: tuple[NonBlankText, ...] = ()


class ValidatedWorkflow(DomainModel):
    """Compiled workflow ready for deterministic execution."""

    spec: WorkflowSpec
    execution_order: tuple[NonBlankText, ...]
    nodes: tuple[CompiledNode, ...]


def _unwrap_annotated(annotation: object) -> object:
    current = annotation
    while get_origin(current) is Annotated:
        args = get_args(current)
        if not args:
            break
        current = args[0]
    return current


def _is_union_type(annotation: object) -> bool:
    origin = get_origin(annotation)
    return origin is Union or origin is UnionType


def _split_union(annotation: object) -> tuple[tuple[object, ...], bool]:
    unwrapped = _unwrap_annotated(annotation)
    if not _is_union_type(unwrapped):
        return ((unwrapped,), False)
    members: list[object] = []
    has_none = False
    for arg in get_args(unwrapped):
        sub_members, sub_none = _split_union(arg)
        has_none = has_none or sub_none
        for member in sub_members:
            if member is _NONE_TYPE:
                has_none = True
            elif member not in members:
                members.append(member)
    return (tuple(members), has_none)


def _format_type(annotation: object) -> str:
    unwrapped = _unwrap_annotated(annotation)
    if unwrapped is _NONE_TYPE:
        return "None"
    if unwrapped is JsonValue:
        return "JsonValue"
    if _is_union_type(unwrapped):
        members, has_none = _split_union(unwrapped)
        parts = [_format_type(member) for member in members]
        if has_none:
            parts.append("None")
        return " | ".join(parts)
    origin = get_origin(unwrapped)
    args = get_args(unwrapped)
    if origin is Literal:
        return f"Literal[{', '.join(repr(arg) for arg in args)}]"
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return f"tuple[{_format_type(args[0])}, ...]"
        if args == ((),):
            return "tuple[()]"
        if args:
            return f"tuple[{', '.join(_format_type(arg) for arg in args)}]"
        return "tuple"
    if origin is list:
        if args:
            return f"list[{_format_type(args[0])}]"
        return "list"
    if origin is dict:
        if len(args) == 2:
            return f"dict[{_format_type(args[0])}, {_format_type(args[1])}]"
        return "dict"
    if isinstance(unwrapped, type):
        return unwrapped.__name__
    return str(unwrapped)


def _make_union(members: list[object]) -> object:
    unique: list[object] = []
    for member in members:
        if member not in unique:
            unique.append(member)
    if len(unique) == 1:
        return unique[0]
    result = unique[0]
    for member in unique[1:]:
        result = result | member  # type: ignore[operator]
    return result


def _field_annotation(model_cls: type[DomainModel], field_name: str) -> object | None:
    field_info = model_cls.model_fields.get(field_name)
    if field_info is None:
        return None
    if field_info.metadata:
        return Annotated[(field_info.annotation, *field_info.metadata)]
    return field_info.annotation


def _resolve_step(
    current: object, segment: str, *, allow_indices: bool
) -> tuple[object | None, str | None]:
    unwrapped = _unwrap_annotated(current)
    members, has_none = _split_union(unwrapped)
    if len(members) > 1 or has_none:
        if not members:
            return None, f"cannot traverse {segment!r} on NoneType"
        resolved_branches: list[object] = []
        for member in members:
            sub_type, err = _resolve_step(member, segment, allow_indices=allow_indices)
            if err is not None or sub_type is None:
                return None, err
            resolved_branches.append(sub_type)
        return _make_union(resolved_branches), None

    single = members[0] if members else unwrapped
    if _INDEX_SEGMENT_RE.match(segment):
        if not allow_indices:
            return None, f"numeric index segment {segment!r} is not allowed in target_field"
        index = int(segment)
        origin = get_origin(single)
        args = get_args(single)
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return args[0], None
            if args == ((),) or not args:
                return None, f"index {index} out of range for {_format_type(single)}"
            if index >= len(args):
                return None, f"index {index} out of range for {_format_type(single)}"
            return args[index], None
        if origin is list:
            if args:
                return args[0], None
            return None, "cannot index untyped list"
        return None, f"cannot index non-sequence type {_format_type(single)} with {segment!r}"

    if isinstance(single, type) and issubclass(single, DomainModel):
        field_ann = _field_annotation(single, segment)
        if field_ann is None:
            return None, f"unknown field {segment!r} on {single.__name__}"
        return field_ann, None

    return None, f"cannot access field {segment!r} on {_format_type(single)}"


def _walk_type_path(
    root_model: type[DomainModel],
    path: str,
    *,
    allow_indices: bool,
    propagate_optional: bool,
) -> tuple[object | None, str | None]:
    segments = _split_dotted_path(path, allow_indices=allow_indices, label="path")
    current: object = root_model
    optional_reached = False
    for segment in segments:
        _, has_none = _split_union(current)
        if propagate_optional and has_none:
            optional_reached = True
        next_type, error = _resolve_step(current, segment, allow_indices=allow_indices)
        if error is not None or next_type is None:
            return None, error
        current = next_type
    if optional_reached:
        members, _ = _split_union(current)
        return _make_union([*members, _NONE_TYPE]), None
    return current, None


def _parse_sequence(annotation: object) -> tuple[str, tuple[object, ...]] | None:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is tuple:
        if not args:
            return ("untyped_seq", ())
        if args == ((),):
            return ("fixed_tuple", ())
        if len(args) == 2 and args[1] is Ellipsis:
            return ("seq", (args[0],))
        return ("fixed_tuple", args)
    if origin is list:
        if not args:
            return ("untyped_seq", ())
        return ("seq", (args[0],))
    if annotation in (tuple, list):
        return ("untyped_seq", ())
    return None


def _is_json_serializable_type(annotation: object) -> bool:
    unwrapped = _unwrap_annotated(annotation)
    if unwrapped is JsonValue or unwrapped is _NONE_TYPE:
        return True
    if _is_union_type(unwrapped):
        members, _ = _split_union(unwrapped)
        return all(_is_json_serializable_type(member) for member in members)
    origin = get_origin(unwrapped)
    args = get_args(unwrapped)
    if origin is Literal:
        return True
    if origin in (tuple, list):
        if args == ((),):
            return True
        if len(args) == 2 and args[1] is Ellipsis:
            return _is_json_serializable_type(args[0])
        return all(_is_json_serializable_type(arg) for arg in args)
    if origin is dict:
        return (
            len(args) == 2
            and _unwrap_annotated(args[0]) is str
            and _is_json_serializable_type(args[1])
        )
    if unwrapped in (str, int, float, bool, datetime, AwareDatetime):
        return True
    return isinstance(unwrapped, type) and (
        issubclass(unwrapped, DomainModel) or issubclass(unwrapped, Enum)
    )


def _literal_value_compatible(value: object, target: object) -> bool:
    target_unwrapped = _unwrap_annotated(target)
    if target_unwrapped is JsonValue:
        return True
    if _is_union_type(target_unwrapped):
        members, has_none = _split_union(target_unwrapped)
        if value is None:
            return has_none
        return any(_literal_value_compatible(value, member) for member in members)
    if get_origin(target_unwrapped) is Literal:
        return any(
            type(value) is type(candidate) and value == candidate
            for candidate in get_args(target_unwrapped)
        )
    if value is None:
        return target_unwrapped is _NONE_TYPE
    if isinstance(value, bool):
        return target_unwrapped is bool
    if isinstance(value, int):
        return target_unwrapped in (int, float)
    if isinstance(value, float):
        return target_unwrapped is float
    if isinstance(value, str):
        return target_unwrapped is str
    return isinstance(target_unwrapped, type) and isinstance(value, target_unwrapped)


def _is_type_compatible(source: object, target: object) -> bool:
    src = _unwrap_annotated(source)
    dst = _unwrap_annotated(target)
    if src == dst:
        return True

    if _is_union_type(src):
        src_members, src_none = _split_union(src)
        if src_none and not _is_type_compatible(_NONE_TYPE, dst):
            return False
        return all(_is_type_compatible(member, dst) for member in src_members)

    if _is_union_type(dst):
        dst_members, dst_none = _split_union(dst)
        if src is _NONE_TYPE:
            return dst_none
        return any(_is_type_compatible(src, member) for member in dst_members)

    if dst is JsonValue:
        return _is_json_serializable_type(src)
    if src is JsonValue:
        return dst is JsonValue

    if src is _NONE_TYPE or dst is _NONE_TYPE:
        return src is dst

    if get_origin(src) is Literal:
        return all(_literal_value_compatible(value, dst) for value in get_args(src))
    if get_origin(dst) is Literal:
        return False

    # Check bool explicitly before int because bool subclasses int in Python.
    if src is bool or dst is bool:
        return src is bool and dst is bool

    if src is int:
        return dst in (int, float)
    if src is float:
        return dst is float

    if src is AwareDatetime:
        return dst in (AwareDatetime, datetime)

    if isinstance(src, type) and issubclass(src, Enum):
        if dst is src:
            return True
        if issubclass(src, str) and dst is str:
            return True
        return False

    src_seq = _parse_sequence(src)
    dst_seq = _parse_sequence(dst)
    if src_seq is not None and dst_seq is not None:
        src_kind, src_elems = src_seq
        dst_kind, dst_elems = dst_seq
        if src_kind == "untyped_seq" or dst_kind == "untyped_seq":
            return src_kind == "untyped_seq" and dst_kind == "untyped_seq"
        if dst_kind == "fixed_tuple":
            if src_kind != "fixed_tuple" or len(src_elems) != len(dst_elems):
                return False
            return all(_is_type_compatible(s, d) for s, d in zip(src_elems, dst_elems, strict=True))
        # dst_kind == "seq"
        dst_elem = dst_elems[0]
        if src_kind == "fixed_tuple":
            return all(_is_type_compatible(s, dst_elem) for s in src_elems)
        return _is_type_compatible(src_elems[0], dst_elem)

    if isinstance(src, type) and issubclass(src, DomainModel):
        if isinstance(dst, type) and issubclass(dst, DomainModel):
            return issubclass(src, dst)
        if get_origin(dst) is dict:
            dst_args = get_args(dst)
            return (
                len(dst_args) == 2
                and _unwrap_annotated(dst_args[0]) is str
                and _unwrap_annotated(dst_args[1]) is JsonValue
            )
        return False

    if get_origin(src) is dict and get_origin(dst) is dict:
        src_args = get_args(src)
        dst_args = get_args(dst)
        if len(src_args) == 2 and len(dst_args) == 2:
            return _is_type_compatible(src_args[0], dst_args[0]) and _is_type_compatible(
                src_args[1], dst_args[1]
            )
        return len(src_args) == 0 and len(dst_args) == 0

    if isinstance(src, type) and isinstance(dst, type):
        return issubclass(src, dst)

    return False


def _has_argument_collision(arguments: dict[str, JsonValue], target_field: str) -> bool:
    segments = target_field.split(".")
    current: object = arguments
    for segment in segments[:-1]:
        if not isinstance(current, dict):
            return True
        if segment not in current:
            return False
        current = current[segment]
    if not isinstance(current, dict):
        return True
    return segments[-1] in current


def _build_bound_tree(bindings: tuple[ArgumentBinding, ...]) -> dict[str, object]:
    tree: dict[str, object] = {}
    for binding in bindings:
        segments = binding.target_field.split(".")
        cursor: dict[str, object] = tree
        for segment in segments[:-1]:
            existing = cursor.get(segment)
            if isinstance(existing, dict):
                cursor = existing
            else:
                nested: dict[str, object] = {}
                cursor[segment] = nested
                cursor = nested
        cursor[segments[-1]] = True
    return tree


def _single_domain_model(annotation: object) -> type[DomainModel] | None:
    members, _ = _split_union(annotation)
    if len(members) == 1 and isinstance(members[0], type) and issubclass(members[0], DomainModel):
        return members[0]
    return None


def _check_arguments_with_bindings(
    model_cls: type[DomainModel],
    static_args: object,
    bound_tree: dict[str, object],
    *,
    prefix: str,
    node_id: str,
    diagnostics: list[AnalysisWarning],
) -> None:
    if not isinstance(static_args, dict):
        diagnostics.append(
            AnalysisWarning(
                code="invalid_arguments",
                severity="error",
                message=(
                    f"Node {node_id!r} static argument at {prefix or '<root>'!r} "
                    f"must be a mapping for {model_cls.__name__}."
                ),
                affected_ids=(node_id,),
            )
        )
        return

    for key in static_args:
        if key not in model_cls.model_fields:
            field_path = f"{prefix}.{key}" if prefix else key
            diagnostics.append(
                AnalysisWarning(
                    code="unknown_argument",
                    severity="error",
                    message=(
                        f"Node {node_id!r} specifies unknown argument {field_path!r} "
                        f"for {model_cls.__name__}."
                    ),
                    affected_ids=(node_id,),
                )
            )

    for field_name, field_info in model_cls.model_fields.items():
        field_path = f"{prefix}.{field_name}" if prefix else field_name
        in_static = field_name in static_args
        bound_sub = bound_tree.get(field_name)

        if bound_sub is True:
            continue

        if isinstance(bound_sub, dict):
            sub_model = _single_domain_model(
                Annotated[(field_info.annotation, *field_info.metadata)]
                if field_info.metadata
                else field_info.annotation
            )
            if sub_model is None:
                continue
            sub_static = static_args.get(field_name, {}) if in_static else {}
            _check_arguments_with_bindings(
                sub_model,
                sub_static,
                bound_sub,
                prefix=field_path,
                node_id=node_id,
                diagnostics=diagnostics,
            )
            continue

        if not in_static:
            if field_info.is_required():
                diagnostics.append(
                    AnalysisWarning(
                        code="missing_required_argument",
                        severity="error",
                        message=(
                            f"Node {node_id!r} is missing required argument {field_path!r} "
                            f"for {model_cls.__name__}."
                        ),
                        affected_ids=(node_id,),
                    )
                )
            continue

        field_ann = (
            Annotated[(field_info.annotation, *field_info.metadata)]
            if field_info.metadata
            else field_info.annotation
        )
        try:
            TypeAdapter(field_ann).validate_python(static_args[field_name])
        except ValidationError as error:
            diagnostics.append(
                AnalysisWarning(
                    code="invalid_arguments",
                    severity="error",
                    message=f"Node {node_id!r} invalid static argument {field_path!r}: {error}",
                    affected_ids=(node_id,),
                )
            )


def compile_workflow(spec: WorkflowSpec, registry: ToolRegistry) -> ValidatedWorkflow:
    """Resolve tools, check arguments and binding type compatibility, and build a ValidatedWorkflow."""
    execution_order = _topological_order(spec.nodes)
    node_by_id = {node.node_id: node for node in spec.nodes}

    diagnostics: list[AnalysisWarning] = []
    resolved_tools: dict[str, RegisteredTool] = {}

    for node_id in execution_order:
        node = node_by_id[node_id]
        try:
            resolved_tools[node_id] = registry.get(node.tool_name, node.tool_version)
        except KeyError:
            diagnostics.append(
                AnalysisWarning(
                    code="unknown_tool",
                    severity="error",
                    message=(
                        f"Node {node_id!r} references unregistered tool "
                        f"{node.tool_name}@{node.tool_version}."
                    ),
                    affected_ids=(node_id,),
                )
            )

    compiled_nodes: list[CompiledNode] = []
    for node_id in execution_order:
        node = node_by_id[node_id]
        tool = resolved_tools.get(node_id)
        if tool is None:
            continue

        has_collision = False
        for binding in node.bindings:
            if _has_argument_collision(node.arguments, binding.target_field):
                has_collision = True
                diagnostics.append(
                    AnalysisWarning(
                        code="argument_binding_collision",
                        severity="error",
                        message=(
                            f"Node {node_id!r} static arguments collide with binding target "
                            f"{binding.target_field!r}."
                        ),
                        affected_ids=(node_id,),
                    )
                )

        if not node.bindings:
            try:
                tool.request_type.model_validate(node.arguments)
            except ValidationError as error:
                diagnostics.append(
                    AnalysisWarning(
                        code="invalid_arguments",
                        severity="error",
                        message=f"Node {node_id!r} arguments failed validation: {error}",
                        affected_ids=(node_id,),
                    )
                )
        elif not has_collision:
            bound_tree = _build_bound_tree(node.bindings)
            _check_arguments_with_bindings(
                tool.request_type,
                node.arguments,
                bound_tree,
                prefix="",
                node_id=node_id,
                diagnostics=diagnostics,
            )
        else:
            # Still report any unknown top-level keys alongside collisions.
            for key in node.arguments:
                if key not in tool.request_type.model_fields:
                    diagnostics.append(
                        AnalysisWarning(
                            code="unknown_argument",
                            severity="error",
                            message=(
                                f"Node {node_id!r} specifies unknown argument {key!r} "
                                f"for {tool.request_type.__name__}."
                            ),
                            affected_ids=(node_id,),
                        )
                    )

        compiled_bindings: list[CompiledBinding] = []
        for binding in node.bindings:
            target_type, target_err = _walk_type_path(
                tool.request_type,
                binding.target_field,
                allow_indices=False,
                propagate_optional=False,
            )
            if target_err is not None or target_type is None:
                diagnostics.append(
                    AnalysisWarning(
                        code="invalid_target_field",
                        severity="error",
                        message=(
                            f"Node {node_id!r} binding target {binding.target_field!r} is invalid "
                            f"for {tool.request_type.__name__}: {target_err}."
                        ),
                        affected_ids=(node_id,),
                    )
                )

            upstream_tool = resolved_tools.get(binding.source.node_id)
            if upstream_tool is None:
                continue

            source_type, source_err = _walk_type_path(
                upstream_tool.result_type,
                binding.source.field_path,
                allow_indices=True,
                propagate_optional=True,
            )
            if source_err is not None or source_type is None:
                diagnostics.append(
                    AnalysisWarning(
                        code="invalid_source_field",
                        severity="error",
                        message=(
                            f"Node {node_id!r} binding source "
                            f"{binding.source.node_id}.{binding.source.field_path} is invalid for "
                            f"{upstream_tool.result_type.__name__}: {source_err}."
                        ),
                        affected_ids=(node_id, binding.source.node_id),
                    )
                )

            if target_type is not None and source_type is not None:
                if not _is_type_compatible(source_type, target_type):
                    diagnostics.append(
                        AnalysisWarning(
                            code="incompatible_binding_type",
                            severity="error",
                            message=(
                                f"Node {node_id!r} binding {binding.target_field!r} expects "
                                f"{_format_type(target_type)}, but "
                                f"{binding.source.node_id}.{binding.source.field_path} produces "
                                f"{_format_type(source_type)}."
                            ),
                            affected_ids=(node_id, binding.source.node_id),
                        )
                    )
                else:
                    compiled_bindings.append(
                        CompiledBinding(
                            target_field=binding.target_field,
                            source=binding.source,
                            source_type=_format_type(source_type),
                            target_type=_format_type(target_type),
                        )
                    )

        compiled_nodes.append(
            CompiledNode(
                node_id=node.node_id,
                tool_name=node.tool_name,
                tool_version=node.tool_version,
                capability=tool.capability,
                arguments=node.arguments,
                bindings=tuple(compiled_bindings),
                depends_on=node.depends_on,
            )
        )

    if any(diag.severity == "error" for diag in diagnostics):
        raise WorkflowCompilationError(tuple(diagnostics))

    return ValidatedWorkflow(
        spec=spec,
        execution_order=execution_order,
        nodes=tuple(compiled_nodes),
    )
