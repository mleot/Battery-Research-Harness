# Battery Research class shapes

Draft for design review, based on the original architecture golden. **Existing** rows describe the checkout. **Golden** rows draft classes explicitly named in the proposal. **Extension** rows connect roles or modules that the proposal sketched. The fields below describe candidate contracts. Method-specific behavior and artifact formats can be decided as each method is implemented.

## How the objects connect

```mermaid
flowchart LR
    Design[CellDesign] --> Cell[Cell]
    Cell --> Test[TestRun]
    Protocol[Protocol revision] --> Test
    Test --> Dataset[DatasetRef]
    Dataset --> Segment[DataSegment]
    Segment --> Science[Scientific method]
    Science --> Outcome[Typed measurement or diagnostic]
    Outcome --> Result[Tool result and provenance]
    Result --> Graph[WorkflowRun]
    Outcome --> Fit[ParameterEstimate]
    Fit --> ParamSet[ParameterSet]
    Model[ModelSpec and ModelOptions] --> Sim[SimulationSpec]
    ParamSet --> Sim
    Protocol --> Sim
    Sim --> SimRun[SimulationRun and field artifacts]
    SimRun --> ML[MLDatasetManifest]
    Dataset --> ML
    ML --> Train[TrainingRun and ModelArtifact]
```

The arrows show data relationships. The [engineering rules](engineering-rules.md) govern imports. Use frozen `DomainModel` records for serializable metadata and configuration, `Protocol` interfaces for interchangeable services, and ordinary functions for numerical methods. Keep sample rows in Polars or Arrow, curves and images in arrays, simulation fields in xarray, and training batches in tensors. Persist large outputs as artifacts with a schema and content digest.

## Physical experiments and storage

Fields ending in `?` are optional. IDs and versions are strings unless a numeric `revision` is specified. A tuple denotes an ordered collection. Exact revisions belong in resolved inputs and provenance.

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `domain.base.DomainModel` · Existing | Shared Pydantic base with `frozen=True`, `extra="forbid"`, `allow_inf_nan=False`. | Put cross-field validation on the record that owns the relationship. |
| `domain.cell.ElectrodeDesign` · Existing | `material_id`, `thickness_um?`, `loading_mg_cm2?`, `porosity?`, `active_mass_fraction?`, `active_area_cm2?`. | Fractions are in `[0, 1]`; physical dimensions are positive when supplied. |
| `domain.cell.CellDesign` · Existing | `design_id`, `revision: int`, `form_factor`, `negative_electrode`, `positive_electrode`, `electrolyte_id?`, `nominal_capacity_ah`, `voltage_limits_v: tuple[float, float]`. | Nominal design revision shared by many specimens. Voltage bounds are ordered. |
| `domain.cell.Cell` · Existing | `cell_id`, `design_id`, `design_revision: int`, `batch_id`, `manufacturing_date?`, `measured_capacity_ah?`. | One specimen, linked to its exact design revision. |
| `domain.protocol.Protocol` · Existing | `protocol_id`, `revision: int`, `name`, `family: ProtocolFamily`, `target_temperature_c?`, `procedure_ref`, `recipe_summary?`. | Intended recipe. Historical recipes can point to external procedure documents. |
| `domain.protocol.TestRun` · Existing | `run_id`, `protocol_id`, `protocol_revision: int`, `cell_id?`, `instrument_id?`, `channel_id?`, `started_at?`, `ended_at?`, `status`, `deviations: tuple[str, ...]`. | Actual physical execution. Timing is consistent when available (`AwareDatetime`). |
| `domain.protocol.ProtocolProgram` · Extension | `protocol_id`, `revision: int`, `steps: tuple[ProtocolStep, ...]`. `ProtocolStep` is `CurrentStep \| VoltageStep \| RestStep`; each has a `step_id` and typed termination conditions. `CurrentStep` adds `current_a`; `VoltageStep` adds `voltage_v`. | Optional structured form for a recipe an adapter can translate into cycler or simulator instructions. Define duration, voltage and current cutoff variants when a recipe needs them. |
| `domain.dataset.DatasetSource` · Existing | `cell_id?`, `test_run_id?`, `protocol_id?`, `protocol_revision?`. | Domain provenance links connecting a dataset to its specimen, test run, and protocol. Protocol ID and revision travel together. |
| `domain.dataset.DatasetStorage` · Existing | `uri`, `content_sha256`, `schema_version`, `row_count: int`. | Storage location, content digest, schema version, and tabular row count. Can later become a union with array/field storage without changing `DatasetRef` or `DatasetSource`. |
| `domain.dataset.DatasetRef` · Existing | `dataset_id`, `revision: int`, `modality`, `origin`, `source: DatasetSource`, `storage: DatasetStorage`. | Identifies an immutable dataset artifact, separating identity from domain relationships (`source`) and storage layout (`storage`). |
| `domain.segment.DataSegment` · Existing | `segment_id`, `dataset: DatasetRef`, `kind`, `start_row: int`, `stop_row_exclusive: int`, `cycle_index?`, `step_index?`. | Nonempty half-open interval in the artifact's original row order. |
| `data.repository.BatteryRepository` · Existing interface | `get_cell`, `list_cells`, `get_design`, `get_protocol`, `get_test_run`, `get_dataset`, `list_protocols`, `list_test_runs`, `list_datasets`, `scan`, `scan_segment`. Scans return `pl.LazyFrame`. | The repository checks identity, filters by `cell_id`, `design_id`, `protocol_family`, `test_run_id`, and `origin`, and gives callers access to rows. |
| `data.repository.ArtifactStore` · Existing interface | `write_bytes(artifact_id, media_type, data, schema_version?) -> ArtifactRef`. | Persists serialized result tables or manifests with SHA-256 digests. |
| `data.adapters.parquet.LocalParquetRepository` · Existing | Construct with catalog directory; resolve entities from `ParquetCatalog`, scan Parquet, and verify checksum and row count. | A concrete repository alongside `LocalArtifactStore`. The golden's `InMemoryRepository` and `EnterpriseDatabaseRepository` would implement the same interface. |

### Samples vs. segments

The golden uses *Dataset* as the concept and `DatasetRef` as its metadata contract. Keep **bookmarks** (metadata) separate from **samples** (measured numbers):

- `DatasetRef`, `DataSegment`, and `PulseSegments` are **lightweight bookmarks** — they identify an immutable dataset revision and half-open row intervals, and contain no measurement arrays.
- `samples` are the **actual measured rows** (`pl.DataFrame`) loaded by a caller (an MCP handler, workflow, or notebook) and passed explicitly into pure numerical functions.
- Pure numerical kernels operate on `samples` alone (no `DatasetRef` or `DataSegment` required for synthetic tests). The handler or batch layer scans each `DatasetRef` once, slices pulse and trailing baseline windows, calls the kernel, and attaches `PulseSegments` provenance to the resulting `DCRMeasurement` / `DCRUnavailable` records.

## Scientific method, measurements, and diagnostics

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `science.resistance.DCRSpec` · Existing | `method_version`, `measurement_times_s: tuple[float, ...]`, `baseline_window_s`, `minimum_current_change_a`, `interpolation`, `maximum_interpolation_gap_s`, `normalize_by_area`. | Times are positive seconds after onset and retain their requested order. Requires full `baseline_window_s` coverage; baseline stability checks are tracked separately in the [DCR pilot](review-framework.md#decision-example--incomplete-pre-pulse-baseline). |
| `science.segmentation.PulseSegments` · Existing | `baseline: DataSegment?`, `pulse: DataSegment`, `relaxation: DataSegment?`. | Segments share a dataset revision, are ordered, and do not overlap. Produced by `detect_pulses` (alongside `SegmentationSpec`, `detect_steps`, and `detect_cycles`) so DCR can record exact source rows and diagnose a missing baseline or gap. |
| `science.resistance.DCREstimate` · Existing | `measurement_time_s`, `delta_voltage_v`, `delta_current_a`, `resistance_ohm`, `area_specific_resistance_ohm_cm2?`, `temperature_c?`, `quality: valid \| suspect`, `diagnostics: tuple[AnalysisWarning, ...]`. | Pure numerical outcome per requested time from `calculate_dcr`, independent of storage bookmarks. |
| `science.resistance.DCRMeasurement` · Existing | `segments: PulseSegments`, `estimate: DCREstimate`, `soc?`. | One provenance-linked estimate per pulse and requested time. Cell, cycle, and exact dataset revision come from `segments`. |
| `science.resistance.DCRUnavailable` · Existing | `segments: PulseSegments?`, `measurement_time_s`, `diagnostics: tuple[AnalysisWarning, ...]`. | One inapplicable attempt. Diagnostics explain cases such as truncated pulse, insufficient baseline coverage, excessive interpolation gap, or missing area. |
| `domain.diagnostics.AnalysisWarning` · Existing | `code`, `severity: info \| warning \| error`, `message`, `affected_ids: tuple[str, ...]`. | Stable codes support tests and machine decisions. Messages explain the observation. Owned by domain so science and tools can use the same type. |

Proposed pure numerical kernel shape:

```python
calculate_dcr(
    pulse_samples: pl.DataFrame,
    *,
    baseline_samples: pl.DataFrame | None = None,
    spec: DCRSpec,
    active_area_cm2: float | None = None,
) -> tuple[DCRAttempt, ...]
```

where `DCRAttempt` is `DCREstimate | DCRUnavailable`. Pulse onset `t_0` is the first timestamp of `pulse_samples`, and the baseline window is `[t_0 - spec.baseline_window_s, t_0)`, requiring full coverage of `baseline_window_s`. Resistance uses the configured method and the canonical charging-positive stored current. Area-specific resistance requires explicit `active_area_cm2` (the handler supplies it explicitly or follows the documented `positive_electrode.active_area_cm2` convention). The handler scans each dataset once, slices the required windows, calls `calculate_dcr`, and wraps each outcome with `PulseSegments` provenance into `DCRMeasurement` / `DCRUnavailable` records or typed batch rows.

### Adjacent scientific methods

These extensions sketch the inputs and results for the other scientific modules in the golden. Each method owns its versioned specification, applicability checks, and output schema.

| Module | Specification → result |
| --- | --- |
| `science.segmentation` | `SegmentationSpec(method_version, current_threshold_a, minimum_duration_s)` → `DataSegment` or `PulseSegments` collections linked to source rows. |
| `science.capacity` | `CapacitySpec` and `calculate_cycle_capacity` produce charge and discharge Ah, mean discharge current, optional C-rate, and diagnostics. `analyze_cycle_capacity` attaches source segments and applies the aging or rate-capability lens. See [cycle capacity](cycle-capacity.md). |
| `science.thermodynamics` | `OCPSpec(method_version, electrode, temperature_c?)` → `OCPCurveResult(stoichiometry, potential_v, conditions, diagnostics)`. Balancing or hysteresis methods would have their own specs and curve results. |
| `science.transport` | `GITTSpec(method_version, pulse_window_s, relaxation_window_s)` → `TransportEstimate(segments, diffusivity_m2_per_s?, fit_quality?, diagnostics)`. Geometry and any needed thermodynamic inputs are supplied explicitly. ICI would have a separate spec. |
| `science.impedance` | `ImpedanceFitSpec(method_version, circuit, frequency_range_hz, weighting)` → `ImpedanceFitResult(parameter_estimates, residuals, fit_quality, diagnostics)`. Specify the impedance sign convention in the input schema. DRT would have its own output dimensions and settings. |
| Degradation and statistics | `DegradationSpec` or `GroupComparisonSpec`, including method version, feature or metric, and selection or fit window → versioned features or effect estimates with units, uncertainty, and source references. Decide module ownership when implementing the first method. |

## Execution and provenance

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `domain.provenance.ArtifactRef` · Existing | `artifact_id`, `media_type`, `uri`, `content_sha256`, `schema_version?`. | Identifies persisted bytes or a manifest for a multi-file output. A result can carry this reference directly. Workflows that validate artifact edges require `schema_version`. |
| `domain.provenance.AnalysisProvenance` · Existing | `analysis_id`, `tool_name?`, `tool_version?`, `method_name`, `method_version`, `code_revision`, `input_datasets: tuple[DatasetRef, ...]`, `input_artifacts: tuple[ArtifactRef, ...]`, `resolved_config: Mapping[str, JsonValue]`, `resolved_config_sha256`, `resolved_config_artifact: ArtifactRef?`, `environment_sha256`, `executed_at: AwareDatetime`, `random_seed?`. | Records *what ran*: inputs, inline resolved settings + canonical SHA-256 digest (with optional `ArtifactRef` for large configs so trivial or `not_applicable` calls do not require disk writes), code revision, and environment. Tool fields apply when execution went through a tool. |
| `AnalysisSpec` · Golden concept | Concrete method type such as `DCRSpec`, `CapacitySpec`, or `ImpedanceFitSpec`. | Method owners define their own validated settings. Shared provenance identifies the method and stores its resolved settings and digest. |
| `domain.provenance.AnalysisRun` · Existing | `analysis_id`, `started_at: AwareDatetime`, `finished_at: AwareDatetime?`, `status: running \| completed \| failed`, `provenance?`, `result_artifacts: tuple[ArtifactRef, ...]`, `diagnostics: tuple[AnalysisWarning, ...]`. | Execution lifecycle for long-running or multi-artifact jobs (simulations, fits, training). A completed run can legitimately return a scientific result with status `not_applicable`. The run and its final provenance share the same analysis ID. |
| `AnalysisResult` · Golden concept | Concrete result such as `DCRMeasurement`, `DCRResult`, `ImpedanceFitResult`, or `SimulationRun` outputs, with a named union at a boundary that supports multiple outcomes. | Each consumer gets the concrete type for its stage. Synchronous tool results carry `AnalysisProvenance` and own their top-level diagnostics; lifecycle runs carry `AnalysisRun`. |

## Tool contracts and orchestration

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `tools.schemas.NumericRange` · Existing | `minimum: float`, `maximum: float`. | Finite ordered bounds. The containing field sets units and admissible range. |
| `tools.schemas.CycleRange` · Existing | `minimum: int`, `maximum: int`. | Strict non-negative ordered integer bounds for cycle selection, keeping JSON/MCP schemas integral. |
| `tools.schemas.DatasetSelection` · Existing | `cell_ids?`, `design_ids?`, `test_run_ids?`, `protocol_family: ProtocolFamily?`, `cycle_range: CycleRange?`, `temperature_range_c: NumericRange?`, `origin: (experimental \| simulated)?`. | Catalog IDs and origin select candidate datasets; cycle and temperature filter within them. `soc_range` is deferred until SOC is a schema column or produced by an explicit upstream method. The handler records resolved revisions and reports when a filter cannot be evaluated. |
| `tools.schemas.DatasetCatalogRequest` / `DatasetCatalogResult` · Existing | `selection: DatasetSelection` → `datasets: tuple[DatasetCatalogEntry, ...]`, `total_count: int`. | Read-only catalog discovery contract exposed alongside analysis tools via `list_datasets`. |
| `tools.schemas.DCRRequest` · Existing | `selection: DatasetSelection`, `method: DCRSpec`, `segmentation: SegmentationSpec`, `group_by: tuple[DCRGroupKey, ...]`, `include_diagnostics: bool`. | In v1, `DCRGroupKey` is restricted to discrete keys (`cell`, `design`, `batch`, `cycle`). Continuous grouping (`soc`, `temperature`) is deferred until explicit `BinSpec` settings are added. Essential applicability diagnostics stay visible. |
| `tools.schemas.DCRSummary` · Existing | `measurement_time_s`, `group_values: tuple[DCRGroupValue, ...]`, `cells_analyzed: int`, `pulses_analyzed: int`, `pulses_excluded: int`, `median_resistance_ohm?`. `DCRGroupValue` pairs a `DCRGroupKey` with a string ID or strict integer cycle index. | One row per group and time. A pulse truncated at 8 s counts in `pulses_analyzed` for 1 s and `pulses_excluded` for 10 s. Validate the value type against its key. |
| `tools.schemas.DCRResult` · Existing | `status: success \| partial \| not_applicable`, `summaries: tuple[DCRSummary, ...]`, `diagnostics: tuple[AnalysisWarning, ...]`, `artifacts: tuple[ArtifactRef, ...]`, `provenance: AnalysisProvenance`. | The handler turns scientific outcomes into summaries, owns run-level diagnostics, and persists detailed tables when appropriate. |
| `tools.capabilities.ScientificRequirement` · Existing | `check_id`, `description`, `severity: required \| recommended`. | Stable ID links a requirement to a deterministic check. |
| `tools.capabilities.RequirementOutcome` · Existing | `check_id`, `status: passed \| failed \| unknown`, `diagnostics: tuple[AnalysisWarning, ...]`. | Records what a check found for the requested method and data. The method defines how a required unknown affects applicability. |
| `tools.capabilities.ToolCapability` · Existing | `name`, `version`, `description`, `accepted_modalities`, `required_columns`, `scientific_requirements: tuple[ScientificRequirement, ...]`, `produces: tuple[str, ...]`. | Machine-readable discovery metadata. Handler or scientific kernel performs the checks. |
| `tools.registry.ToolRegistry` · Existing | `register(tool)`, `get(name, version) -> RegisteredTool`, `list_capabilities()`. A runtime `RegisteredTool` provides capability, request and result types, and a typed invocation callable. | Concrete handlers are wired in `tools.runtime.build_default_registry`. `tools.mcp_server.create_mcp_server` exposes every registered tool with flat input/output schemas derived from its Pydantic contracts. |
| `workflows.graph.WorkflowNode` · Golden | `node_id`, `tool_name`, `tool_version`, `arguments: Mapping[str, JsonValue]`, `bindings: tuple[ArgumentBinding, ...]`, `depends_on: tuple[str, ...]`. An `ArgumentBinding` pairs an input field with an `OutputRef(node_id, field_path)`. | Separate explicit bindings from literal JSON. Validate fully resolved inputs against the registered tool schema. |
| `workflows.graph.WorkflowSpec` · Golden | `workflow_id`, `objective`, `nodes: tuple[WorkflowNode, ...]`. | Construction validates structural invariants: unique node IDs, valid edge targets, and acyclicity. A separate `compile_workflow(spec, registry) -> ValidatedWorkflow` validates tool existence and `OutputRef` type/artifact-schema compatibility. |
| `workflows.provenance.WorkflowRun` · Extension | `workflow_run_id`, `spec: ArtifactRef`, `node_runs: tuple[WorkflowNodeRun, ...]`, `status`, `started_at: AwareDatetime`, `finished_at: AwareDatetime?`. `WorkflowNodeRun` holds `node_id`, `status`, `analysis_id?`, `result_artifact: ArtifactRef?`, `outputs: tuple[ArtifactRef, ...]`, `diagnostics`. | Graph execution keeps per-node lineage, stores the serialized node result for uniform `OutputRef` resolution, and distinguishes a failed invocation from a completed method that found its data inapplicable. The executor depends on tool contracts. |

The concrete handler entry point is `analyze_dcr(request: DCRRequest, *, repo: BatteryRepository, artifact_store: ArtifactStore | None = None) -> DCRResult`. `ArtifactStore` is a proposed data-boundary interface that writes a manifest or table and returns an `ArtifactRef` (optional when no large output table is persisted). MCP registers the same handler used in direct Python calls. A workflow invokes the handler through its registered contract.

## Parameter, model, and PyBaMM model-options ontology

The [implemented subset](modeling.md) includes typed scalar particle properties, a
Chen2020 overlay, dynamic inspection, three lithium-ion models, local inverse fitting,
a trajectory manifest and a DeepONet comparison. The following tables retain the wider
design proposals, including additional options, named expressions and field storage.

Electrochemical simulation models are not flat labels: a PyBaMM model is a **base formulation** (`SPM`, `SPMe`, `DFN`, `MPM`, …) composed with **physics submodel options** (thermal, SEI, lithium plating, particle mechanics, geometry, and electrical submodels—many of which accept per-electrode 2-tuples `(negative, positive)`). Active option combinations determine which parameters are required, which options are compatible, and which spatial/temporal fields can be exported.

To make models, options, and parameters **searchable without hand-maintaining a drifting shadow catalog**, a thin PyBaMM introspection adapter (`inspect_pybamm_model`) instantiates symbolic models (no solve) for the pinned `backend_version` to validate combinations and generate a searchable `ModelOptionCatalog` manifest.

```mermaid
flowchart LR
    subgraph Generated["Generated Searchable Catalog (from PyBaMM Introspection)"]
        Adapter["PyBaMM Introspection Adapter (pinned backend_version)"]
        Catalog["ModelOptionCatalog (models, options, compatibility, required params, fields)"]
        ParamDef["ParameterDefinition (canonical ID, scope, unit, value_kind)"]
        Adapter -- "generates" --> Catalog
        Catalog -- "links to" --> ParamDef
    end

    subgraph Instances["Versioned Run Contracts"]
        ParamVal["ParameterValue (Scalar | TabulatedCurve | NamedExpression)"]
        ParamSet["ParameterSet (pinned values keyed by parameter_id)"]
        ModelSpec["ModelSpec (LithiumIonModelSpec | ECMModelSpec)"]
        SimSpec["SimulationSpec (ModelSpec, ParameterSet, ProtocolProgram, Mesh, Solver)"]
    end

    ParamDef -. "defines" .-> ParamVal
    ParamVal --> ParamSet
    Catalog -. "validates" .-> ModelSpec
    ModelSpec --> SimSpec
    ParamSet --> SimSpec
```

### Parameter and simulation contracts

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `domain.parameter.ParameterDefinition` · Extension | `parameter_id`, `display_name`, `scope: ParameterScope`, `quantity`, `unit`, `value_kind: scalar \| tabulated_curve \| named_expression`, `valid_range: tuple[float, float]?`. `ParameterScope` covers `negative_electrode`, `positive_electrode`, `separator`, `electrolyte`, `cell`, `thermal`, `sei`, `lithium_plating`, `mechanics`. | Backend-independent canonical dictionary entry for one physical parameter. Backend-specific key mappings (such as PyBaMM parameter strings and unit conversions) live at the simulation adapter boundary, not in `battery.domain`. |
| `domain.parameter.ParameterValue` · Extension | Union of `ScalarParameter(parameter_id, value, unit, source?)`, `TabulatedCurveParameter(parameter_id, curve_artifact: ArtifactRef, unit, source?)`, and `NamedExpressionParameter(parameter_id, expression_id, coefficients: tuple[ScalarParameter, ...], unit, source?)`. | Supports scalar constants, measured 1D/2D lookup curves (e.g. OCP), and multi-argument analytic expressions (e.g. Arrhenius diffusivity or $D_e(c_e, T)$) so `ParameterFitSpec` can fit sub-parameters like $E_a$ or $D_{s,\text{ref}}$. |
| `domain.parameter.ParameterEstimate` · Extension | `parameter: ParameterValue`, `uncertainty: ParameterUncertainty?`, `analysis_id`, `fit_quality?`. `ParameterUncertainty` carries `lower`, `upper`, `confidence_level`, `method`. | Keeps a point estimate, its uncertainty, and the source fit identifiable. Joint covariance can be stored as an artifact. |
| `simulation.parameters.ParameterSet` · Extension | `parameter_set_id`, `revision: int`, `base_reference?`, `scopes: tuple[ParameterScope, ...]`, `values: tuple[ParameterValue, ...]`, `source_analysis_ids: tuple[str, ...]`. | Complete, pinned parameter revision (for example, `Chen2020` or a fitted cell design set). Uniqueness is keyed unambiguously on `parameter_id` (temperature or SOC dependence lives inside `NamedExpressionParameter` or `TabulatedCurveParameter`). Validated against a `ModelSpec`'s required parameters before solve. |
| `simulation.models.ModelSpec` · Extension | Discriminated union of `LithiumIonModelSpec(family: SPM \| SPMe \| DFN \| MPM, options: LithiumIonModelOptions, backend, backend_version)` and `ECMModelSpec(family: Thevenin, rc_elements: int, thermal, backend, backend_version)`. | Separates lithium-ion PDE formulations from equivalent-circuit models so each carries only valid physics options. |
| `simulation.models.LithiumIonModelOptions` · Extension | Grouped physics submodel choices (`thermal`, `degradation`, `particle`, `geometry_electrical` sub-records; see taxonomy below). Per-electrode options accept `str \| tuple[str, str]` for `(negative, positive)` asymmetric configurations. | Typed, frozen representation of PyBaMM lithium-ion `options`. Defaults correspond to isothermal, single-particle-size, no-degradation baseline physics. |
| `simulation.models.ModelInspection` / `ModelOptionCatalog` · Extension | `inspect_pybamm_model(spec: ModelSpec) -> ModelInspection` (exact required parameter IDs, compatibility diagnostics, exposed xarray fields) and generated `ModelOptionCatalog` manifest for offline/agent search (`list_options`, `matching_parameter_sets`). | Uses PyBaMM's own symbolic model graph as the source of truth for the pinned `backend_version`, preventing manual catalog drift while keeping options searchable for tools and agents. |
| `simulation.models.SimulationSpec` · Extension | `model: ModelSpec`, `parameters: ParameterSet`, `experiment: ProtocolProgram`, `initial_soc`, `mesh: MeshSpec`, `solver: SolverSpec`, `requested_fields: tuple[str, ...]`. `SolverSpec` includes solver ID, version, and tolerances. `MeshSpec` has named domain and particle discretizations. | The backend receives explicit model, parameter, protocol, mesh, and solver inputs. Convert stored current convention and map canonical parameter IDs to PyBaMM keys at the PyBaMM adapter boundary. |
| `simulation.solver.SimulationRun` · Extension | `run: AnalysisRun`, `observables: DatasetRef?`, `fields: tuple[SimulationFieldRef, ...]`. `SimulationFieldRef` carries `quantity`, `unit`, `dimensions: tuple[str, ...]`, `artifact: ArtifactRef`. | Tabular traces can use `DatasetRef`. Fields use named axes such as `time`, `x`, and `r`. The array artifact carries coordinates, values, and units. |
| `simulation.sensitivities.SensitivitySpec` / `SensitivityResult` · Extension | `simulation: SimulationSpec`, parameter IDs, perturbations or differentiation settings, and output names → `run: AnalysisRun`, sensitivity artifact with parameter and output axes, and diagnostics. | Both ends identify the exact simulated quantities and parameter revision. Sensitivity values retain derivative units. |
| Parameter inference · Extension | `ParameterFitSpec(method_version, model, fitted_parameter_ids, initial_values, bounds, objective, optimizer_settings)` → `ParameterFitResult(run, estimates: tuple[ParameterEstimate, ...], residuals: ArtifactRef?, covariance: ArtifactRef?, diagnostics)`. | The fitting function receives the observations explicitly. A fitted estimate can seed a `ParameterSet` after compatibility checks. A simulation-backed fitter belongs in `simulation`; a direct fit to measurements belongs with its scientific method. |

### Searchable PyBaMM lithium-ion model-options taxonomy

`LithiumIonModelOptions` groups PyBaMM's lithium-ion submodel options into four physical categories (fields marked *per-electrode* accept either a single string or a `(negative, positive)` 2-tuple). The generated `ModelOptionCatalog` indexes these against the pinned PyBaMM version:

| Category | Option key | Candidate values | Notes |
| --- | --- | --- | --- |
| **Thermal** | `thermal` | `isothermal`, `lumped`, `x-lumped`, `x-full` | Non-isothermal values require `thermal` scope parameters and expose temperature fields (`cell_temperature_k`, `x_temperature_k`). |
| **Degradation & side reactions** | `sei` *(per-electrode)* | `none`, `constant`, `reaction limited`, `ec reaction limited`, `interstitial-diffusion limited`, `solvent-diffusion limited`, `electron-migration limited` | Non-`none` values require `sei` scope parameters (conditioned on `working_electrode`) and expose `sei_thickness_m` and capacity-loss observables. |
| **Degradation & side reactions** | `sei_porosity_change` | `false`, `true` | Requires `sei != "none"`; couples SEI growth to electrode porosity. |
| **Degradation & side reactions** | `lithium_plating` | `none`, `irreversible`, `reversible`, `partially reversible` | Non-`none` values require `lithium_plating` scope parameters and expose plated lithium fields. |
| **Degradation & side reactions** | `loss_of_active_material` *(per-electrode)* | `none`, `stress-driven`, `reaction-driven`, `current-driven`, `stress and reaction-driven` | `stress-driven` requires `particle_mechanics != "none"`; exposes active volume fraction fields. |
| **Particle & electrode** | `particle` *(per-electrode)* | `Fickian diffusion`, `uniform profile`, `quadratic profile`, `quartic profile`, `MSMR` | Controls solid-phase transport equations (`MSMR` is a particle/OCP physics option rather than a separate model family). |
| **Particle & electrode** | `particle_phases` *(per-electrode)* | `"1"`, `"2"` | Enables composite/multi-phase electrodes (e.g. graphite/silicon negative electrode `("2", "1")`). |
| **Particle & electrode** | `particle_size` | `single`, `distribution` | `distribution` requires particle-size distribution parameters (typically paired with `MPM` or supported `DFN` configurations). |
| **Particle & electrode** | `particle_mechanics` *(per-electrode)* | `none`, `swelling only`, `swelling and cracking` | Non-`none` values require `mechanics` scope parameters and expose stress/crack fields. |
| **Particle & electrode** | `open_circuit_potential` *(per-electrode)* | `single`, `current sigmoid`, `Wycisk`, `MSMR` | Non-`single` values require hysteresis/MSMR parameters on the electrode OCP definitions. |
| **Particle & electrode** | `working_electrode` | `both`, `positive` | `positive` selects half-cell mode (counter-electrode lithium metal). |
| **Geometry & electrical** | `dimensionality` | `0`, `1`, `2` | Controls current-collector spatial dimensions (`1` and `2` require current-collector geometry and conductivity parameters). |
| **Geometry & electrical** | `cell_geometry` | `arbitrary`, `pouch` | `pouch` is required for 1D/2D pouch current-collector thermal/electrical models. |
| **Geometry & electrical** | `contact_resistance` | `false`, `true` | `true` requires `cell.contact_resistance_ohm`. |
| **Geometry & electrical** | `current_collector` | `uniform`, `potential pair`, `potential pair quite conductive` | `potential pair*` requires `dimensionality` in `{1, 2}` and exposes tab/collector potential fields. |

## Machine learning contracts

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `ml.datasets.MLDatasetManifest` · Extension | `dataset_id`, `revision: int`, `source_datasets: tuple[DatasetRef, ...]`, `source_fields: tuple[ArtifactRef, ...]`, `feature_schema`, `target_schema`, `split: SplitSpec`, `preprocessing: ArtifactRef`, `samples: ArtifactRef`. `SplitSpec` holds grouping policy, seed, and realized group assignments. | Split membership is reproducible and avoids splitting one group across partitions. Experimental groups can be cells or batches; simulated groups can be runs or parameter families. Fit preprocessing on the training partition. |
| `ml.neural_operators.NeuralOperatorSpec` · Extension | `architecture`, `architecture_version`, `input_axes: tuple[str, ...]`, `output_axes: tuple[str, ...]`, `input_channels`, `output_channels`, typed architecture settings. | Runtime model accepts tensors in the declared axis order. Typical field batches have axes `batch, time, x, r, channels`. |
| `ml.training.TrainingSpec` / `TrainingRun` · Extension | `dataset: MLDatasetManifest`, `model: NeuralOperatorSpec`, objective, optimizer settings, seed, training budget → `run: AnalysisRun`, `model_artifact: ModelArtifact?`, `metrics: ArtifactRef?`. | Training is reproducible against a pinned manifest, split, configuration, and environment. |
| `ml.training.ModelArtifact` / `PredictionResult` · Extension | Model artifact contains weights ref, architecture, preprocessing ref, and training analysis ID. Prediction result carries model ref, evaluation input refs, prediction artifact, and optional metrics. | Evaluation pins a trained model and input revision. Predictions retain shape and unit metadata. |

## Walk through one research question

1. A `WorkflowSpec` compares rate capability for two design revisions. Selection resolves their cells, protocol revisions, test runs, and dataset revisions.
2. Capacity analysis produces per-cycle performance. DCR and transport analyses reuse the same segmentation vocabulary. Each result identifies its method, source rows, assumptions, and diagnostics. A flagged transport estimate remains visible alongside valid DCR measurements.
3. A fit uses the valid evidence to produce `ParameterEstimate` records. A `ParameterSet` pins the values used by a `SimulationSpec` whose `LithiumIonModelSpec` selects `DFN` plus `LithiumIonModelOptions(thermal="lumped", sei="ec reaction limited")` under a versioned `ProtocolProgram`. Before solving, `inspect_pybamm_model` verifies option compatibility and confirms every required parameter is present. A sensitivity run records how the chosen outputs respond to changes in those parameters.
4. Later, a training manifest references measured traces and simulated fields, records its split, and feeds the neural operator. Training and evaluation leave versioned artifacts that can be compared with the original observations.

## Decisions to settle as the classes become code

| Decision | Starting proposal and evidence to gather |
| --- | --- |
| Result and failure shape | Use a named `DCREstimate \| DCRUnavailable` union for `calculate_dcr` attempts and attach `PulseSegments` provenance at the handler/batch boundary. Verify it handles truncated, sparsely sampled, and incomplete-baseline pulses and serializes into the planned batch schema. |
| Versioned input identity | Keep existing `DatasetRef` and `DataSegment` semantics. For future array slicing, define an axis-based reference when an actual consumer needs it. |
| Reproducible method outputs | Store inline `resolved_config` JSON + `resolved_config_sha256` on `AnalysisProvenance` (with optional `resolved_config_artifact` for large configs). Demonstrate that two settings applied to the same dataset are distinguished in both results and provenance without forcing disk writes on empty calls. |
| Tool and workflow typing | Keep `WorkflowSpec` structural validation on construction and add `compile_workflow(spec, registry)` for tool-schema and `OutputRef` validation. Demonstrate a two-node graph, including rejection of a type mismatch and a cycle. Note that simulation/ML tool schemas will later require expanding `TOOL_CONTRACT_LAYERS["schemas"]` in `scripts/check_architecture.py`. |
| PyBaMM option catalog generation | Build `inspect_pybamm_model` against one pinned PyBaMM version and reference `ParameterSet` (`Chen2020`) to generate the searchable `ModelOptionCatalog` manifest for `SPM`, `SPMe`, and `DFN` plus `thermal`, `sei`, and `lithium_plating` options. |
| Protocol execution across devices | Draft the same short current/rest recipe for one cycler and one simulator. Verify step boundaries, cutoff semantics, and charge/discharge sign conversion before expanding the step vocabulary. |

Start implementation by exercising one typed path from `DataSegment` and `DCRSpec` through `calculate_dcr` (`DCREstimate | DCRUnavailable`) to `DCRMeasurement`, `DCRResult`, and `AnalysisProvenance`. Use the resulting contracts to test which shapes transfer to capacity, simulation, and ML.
