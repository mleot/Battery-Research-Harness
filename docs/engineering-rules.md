# Engineering rules

These rules govern implementation and review for the repository's scientific and application layers.

See the [pull request review framework](review-framework.md) for recording intent, evidence, and decisions.

## Dependencies

The AST check enforces the import directions below. Code may import within its own layer, subject to the narrower tool and adapter boundaries.

| Package | May import from |
| --- | --- |
| `battery.domain` | Its own modules, the Python standard library, and Pydantic |
| `battery.data` | Domain. Storage adapters may use repository and validation code. |
| `battery.science` | Domain |
| `battery.simulation` | Domain and science |
| `battery.ml` | Domain, science, and simulation |
| `battery.tools` | Domain, data, science, simulation, and ML through handlers and entry points |
| `battery.workflows` | Domain and tool contracts |

- Keep repository interfaces and validation independent of concrete adapters. Pass measured data to scientific functions and resolve datasets before calling them.
- Tool schemas and capability declarations may depend on domain and scientific types. The registry may depend on domain types and tool contracts. Workflows use contracts to invoke registered operations.
- Import the MCP SDK in `battery.tools.mcp_server`. Keep agent SDKs in the client application. Keep package initializers lightweight and import from the module that owns the symbol.
- A new top-level layer under `battery/` needs an explicit dependency rule. Add a module to its existing scientific or application layer when that layer already owns the responsibility.

The checker covers static imports, including aliases, relative imports, and imports inside functions or typing guards. Keep dynamic imports and plugin loading at explicit integration boundaries and review their dependencies there.

## Scientific code and contracts

Review these rules when a change introduces the corresponding behavior. Add focused regression cases with each scientific method and adapter.

| Area | Rule |
| --- | --- |
| Domain records | Use frozen Pydantic models for metadata and configuration. Forbid unexpected fields and non-finite metadata values. Validate bounds and relationships at construction, including segment bounds and ordered ranges. |
| Measurements | Keep observations in arrays or tables appropriate to their modality. A dataset reference identifies the immutable revision and content hash. A segment references that revision and its half-open row interval. |
| Units and signs | Put units in field and column names. Stored cycling current is charging-positive. Convert the sign at the PyBaMM boundary and test charge, discharge, and rest. Reject unsupported units or conventions through schema and adapter checks. |
| Numerical methods | Use small functions that accept explicit measurements and a versioned method configuration. Keep repository access, artifact writes, plots, and client responses in their own callers. Reuse segmentation across methods. |
| Scientific applicability | Document the assumptions for each method. Return structured diagnostics for missing inputs or inapplicable settings. For DCR cover at least a known synthetic result, insufficient sampling, a truncated pulse, and sign handling. |
| Results and provenance | Return typed results. Include dataset revisions, method settings, code revision, and diagnostics in execution provenance. Use artifact references for large outputs. |

For DCR, changing the measurement time is a change to the method specification. It should be visible in the result and test fixture. Changing a repository backend should require no change to the DCR calculation.

## Function and class shapes

The same Python AST check that guards imports enforces these declaration patterns. Ruff covers ordinary argument and return annotations.

| Rule | Pattern |
| --- | --- |
| `BR101` | Public module-level scientific functions declare their inputs explicitly. Use named parameters or a typed specification instead of `*args` or `**kwargs`. |
| `BR102` | A public function in `battery/tools/handlers.py` takes one required, typed request argument. Declare injected dependencies as keyword-only parameters. |
| `BR103` | A public tool handler returns a named result type. Use a named type alias for a union of results. |
| `BR201` | A class in `battery/` that needs a Pydantic object model inherits through the shared `DomainModel` base. Direct imports of `BaseModel` as a base class are reserved for `battery/domain/base.py`. |
| `BR202` | When introduced, `DomainModel` must set `extra="forbid"`, `frozen=True`, and `allow_inf_nan=False` in `ConfigDict`. |
| `BR203` | Declare class-level `model_config` on the shared base so individual contracts use the same policy. |
| `BR301` | Every field on an agent-facing input contract (`*Request`, `*Selection`, `*Range` in `battery/tools/schemas.py` and `*Spec` in `battery/science/`) must declare a non-empty `Field(description=...)`. |
| `BR302` | Register MCP tools via strict `Tool` objects passed to `MCPServer(..., tools=...)` rather than `server.add_tool(...)`, so unknown top-level arguments are never silently dropped. |
| `BR303` | Public classes in `battery/tools/schemas.py` must inherit from `DomainModel` (or a subclass) and include a docstring for JSON schema descriptions. |
| `BR304` | Public tool handlers in `battery/tools/handlers.py` must use their typed `request` parameter. |

A DCR handler can accept `request: DCRRequest` with a keyword-only `repo: BatteryRepository` and return `DCRResult`. Inside the handler, resolve the data and call a scientific function with the selected measurements and method specification.

The checker inspects module-level declarations and recognizes common import aliases. It checks the written signature and class configuration. Type compatibility and result behavior still need type checking and tests as the implementation grows.

## Python style

- Ruff owns formatting and import order. Use annotations for function parameters and public return values. Give boundary inputs and outputs specific types.
- Use descriptive names for quantities and conditions. Prefer a straight-line calculation with early validation and extract a helper when it names a reusable scientific operation.
- Keep explanations of why a calculation is valid close to the relevant code. Record numerical assumptions, interpolation limits, units, and sign conventions where they affect results.
- Keep Ruff suppressions local and rule-specific. Explain why the code needs the exception. The AST boundary check has no inline suppressions.

## Local checks and CI

Run from the repository root.

```sh
python -m pip install -e ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m scripts.check_architecture
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs these checks on pull requests and pushes to `main`, using the minimum supported Python version. It also checks that the installed package imports. To require these checks before merging, configure the `main` ruleset to require pull requests and the `Repository quality` status check after the first successful Actions run.
