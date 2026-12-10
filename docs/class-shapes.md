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
| `domain.dataset.DatasetRef` · Existing | `dataset_id`, `revision: int`, `modality`, `origin`, `cell_id?`, `test_run_id?`, `protocol_id?`, `protocol_revision?`, `storage_uri`, `content_sha256`, `schema_version`, `row_count: int`. | Identifies an immutable dataset artifact. Protocol ID and revision travel together. The current row-based model supports tabular data. |
| `domain.segment.DataSegment` · Existing | `segment_id`, `dataset: DatasetRef`, `kind`, `start_row: int`, `stop_row_exclusive: int`, `cycle_index?`, `step_index?`. | Nonempty half-open interval in the artifact's original row order. |
| `data.repository.BatteryRepository` · Existing interface | `get_cell`, `get_design`, `get_protocol`, `get_test_run`, `get_dataset`, `list_protocols`, `list_test_runs`, `list_datasets`, `scan`, `scan_segment`. Scans return `pl.LazyFrame`. | The repository checks identity and gives callers access to rows. Extend with `list_cells` and `design_id` / `origin` filters to support `DatasetSelection`. |
| `data.adapters.parquet.LocalParquetRepository` · Existing | Construct with catalog directory; resolve entities from `ParquetCatalog`, scan Parquet, and verify checksum and row count. | A concrete repository. The golden's `InMemoryRepository` and `EnterpriseDatabaseRepository` would implement the same interface. |

### Samples vs. segments

The golden uses *Dataset* as the concept and `DatasetRef` as its metadata contract. Keep **bookmarks** (metadata) separate from **samples** (measured numbers):

- `DatasetRef`, `DataSegment`, and `PulseSegments` are **lightweight bookmarks** — they identify an immutable dataset revision and half-open row intervals, and contain no measurement arrays. Results store these bookmarks for provenance.
- `samples` are the **actual measured rows** (`pl.DataFrame`) loaded by a caller (an MCP handler, workflow, or notebook) via `BatteryRepository.scan_segment(...)` and passed explicitly into pure scientific functions.

## Scientific method, measurements, and diagnostics

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `science.resistance.DCRSpec` · Existing | `method_version`, `measurement_times_s: tuple[float, ...]`, `baseline_window_s`, `minimum_current_change_a`, `interpolation`, `maximum_interpolation_gap_s`, `normalize_by_area`. | Times are positive seconds after onset and retain their requested order. Baseline stability policy is open in the [DCR pilot](review-framework.md#decision-example--incomplete-pre-pulse-baseline). |
| `science.segmentation.PulseSegments` · Extension | `baseline: DataSegment?`, `pulse: DataSegment`, `relaxation: DataSegment?`. | Segments share a dataset revision, are ordered, and do not overlap. DCR can diagnose a missing baseline or a gap between baseline and pulse. Transport methods can require relaxation as well. |
| `science.resistance.DCRMeasurement` · Golden | `segments: PulseSegments`, `measurement_time_s`, `delta_voltage_v`, `delta_current_a`, `resistance_ohm`, `area_specific_resistance_ohm_cm2?`, `soc?`, `temperature_c?`, `quality: valid \| suspect`, `diagnostics: tuple[AnalysisWarning, ...]`. | One computed estimate per pulse and requested time. Cell and cycle context come from the segment. Carry the exact dataset revision through the reference. |
| `science.resistance.DCRUnavailable` · Extension | `segments: PulseSegments`, `measurement_time_s`, `diagnostics: tuple[AnalysisWarning, ...]`. | One inapplicable attempt. Diagnostics explain cases such as truncated pulse, insufficient sampling, or missing area. |
| `domain.diagnostics.AnalysisWarning` · Golden | `code`, `severity: info \| warning \| error`, `message`, `affected_ids: tuple[str, ...]`. | Stable codes support tests and machine decisions. Messages explain the observation. Owned by domain so science and tools can use the same type. |

Proposed kernel shape:

```python
calculate_dcr(
    pulse_samples: pl.DataFrame,
    *,
    baseline_samples: pl.DataFrame | None = None,
    segments: PulseSegments,
    spec: DCRSpec,
    active_area_cm2: float | None = None,
) -> tuple[DCRAttempt, ...]
```

where `DCRAttempt` is `DCRMeasurement | DCRUnavailable`. Because Polars `DataFrame`s do not carry an implicit row index, the caller slices `pulse_samples` and `baseline_samples` via `repo.scan_segment(...)` and passes `segments` as the provenance contract (the kernel verifies row counts match the segment bounds). Pulse onset `t_0` is the first timestamp of `pulse_samples`, and the baseline window is `[t_0 - spec.baseline_window_s, t_0)`. Resistance uses the configured method and the canonical charging-positive stored current. Area-specific resistance requires explicit area. The proposed union gives every requested time an outcome while separating absent estimates from measured values. At batch scale, these outcomes become typed table rows with status and diagnostics.

### Adjacent scientific methods

These extensions sketch the inputs and results for the other scientific modules in the golden. Each method owns its versioned specification, applicability checks, and output schema.

| Module | Specification → result |
| --- | --- |
| `science.segmentation` | `SegmentationSpec(method_version, current_threshold_a, minimum_duration_s)` → `DataSegment` or `PulseSegments` collections linked to source rows. |
| `science.capacity` | `CapacitySpec(method_version, integration_rule, maximum_gap_s)` → `CycleMetrics(cycle_index, charge_capacity_ah?, discharge_capacity_ah?, charge_energy_wh?, discharge_energy_wh?, coulombic_efficiency?, diagnostics)` with source cycle segments. |
| `science.thermodynamics` | `OCPSpec(method_version, electrode, temperature_c?)` → `OCPCurveResult(stoichiometry, potential_v, conditions, diagnostics)`. Balancing or hysteresis methods would have their own specs and curve results. |
| `science.transport` | `GITTSpec(method_version, pulse_window_s, relaxation_window_s)` → `TransportEstimate(segments, diffusivity_m2_per_s?, fit_quality?, diagnostics)`. Geometry and any needed thermodynamic inputs are supplied explicitly. ICI would have a separate spec. |
| `science.impedance` | `ImpedanceFitSpec(method_version, circuit, frequency_range_hz, weighting)` → `ImpedanceFitResult(parameter_estimates, residuals, fit_quality, diagnostics)`. Specify the impedance sign convention in the input schema. DRT would have its own output dimensions and settings. |
| Degradation and statistics | `DegradationSpec` or `GroupComparisonSpec`, including method version, feature or metric, and selection or fit window → versioned features or effect estimates with units, uncertainty, and source references. Decide module ownership when implementing the first method. |

## Execution and provenance

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `domain.provenance.ArtifactRef` · Golden | `artifact_id`, `media_type`, `uri`, `content_sha256`, `schema_version?`. | Identifies persisted bytes or a manifest for a multi-file output. A result can carry this reference directly. Workflows that validate artifact edges require `schema_version`. |
| `domain.provenance.AnalysisProvenance` · Golden | `analysis_id`, `tool_name?`, `tool_version?`, `method_name`, `method_version`, `code_revision`, `input_datasets: tuple[DatasetRef, ...]`, `input_artifacts: tuple[ArtifactRef, ...]`, `resolved_config: ArtifactRef`, `environment_sha256`, `executed_at: AwareDatetime`, `random_seed?`. | Records *what ran*: inputs, resolved settings artifact and digest, code revision, and environment. Tool fields apply when execution went through a tool. |
| `AnalysisSpec` · Golden concept | Concrete method type such as `DCRSpec`, `CapacitySpec`, or `ImpedanceFitSpec`. | Method owners define their own validated settings. Shared provenance identifies the method and stores its resolved settings. |
| `domain.provenance.AnalysisRun` · Golden concept | `analysis_id`, `started_at: AwareDatetime`, `finished_at: AwareDatetime?`, `status: running \| completed \| failed`, `provenance?`, `result_artifacts: tuple[ArtifactRef, ...]`, `diagnostics: tuple[AnalysisWarning, ...]`. | Execution lifecycle for long-running or multi-artifact jobs (simulations, fits, training). A completed run can legitimately return a scientific result with status `not_applicable`. The run and its final provenance share the same analysis ID. |
| `AnalysisResult` · Golden concept | Concrete result such as `DCRMeasurement`, `DCRResult`, `ImpedanceFitResult`, or `SimulationRun` outputs, with a named union at a boundary that supports multiple outcomes. | Each consumer gets the concrete type for its stage. Synchronous tool results carry `AnalysisProvenance` and own their top-level diagnostics; lifecycle runs carry `AnalysisRun`. |

## Tool contracts and orchestration

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `tools.schemas.NumericRange` · Golden | `minimum: float`, `maximum: float`. | Finite ordered bounds. The containing field sets units and admissible range (for example, SOC bounds in `[0, 1]`). |
| `tools.schemas.CycleRange` · Extension | `minimum: int`, `maximum: int`. | Strict non-negative ordered integer bounds for cycle selection, keeping JSON/MCP schemas integral. |
| `tools.schemas.DatasetSelection` · Golden | `cell_ids?`, `design_ids?`, `test_run_ids?`, `protocol_family: ProtocolFamily?`, `cycle_range: CycleRange?`, `soc_range: NumericRange?`, `temperature_range_c: NumericRange?`, `origin: (experimental \| simulated)?`. | IDs and origin select candidate datasets. Cycle, SOC, and temperature filter within them. The handler records the resolved revisions and reports when a filter cannot be evaluated. |
| `tools.schemas.DCRRequest` · Golden | `selection: DatasetSelection`, `method: DCRSpec`, `group_by: tuple[DCRGroupKey, ...]`, `include_diagnostics: bool`. | Group keys are selected from cell, design, batch, cycle, SOC, and temperature. Essential applicability diagnostics stay visible. |
| `tools.schemas.DCRSummary` · Golden | `measurement_time_s`, `group_values: tuple[DCRGroupValue, ...]`, `cells_analyzed: int`, `pulses_analyzed: int`, `pulses_excluded: int`, `median_resistance_ohm?`. `DCRGroupValue` pairs a `DCRGroupKey` with a string ID, integer cycle index, or finite numeric condition. | One row per group and time. A pulse truncated at 8 s counts in `pulses_analyzed` for 1 s and `pulses_excluded` for 10 s. Validate the value type against its key. Any binning of continuous conditions belongs in explicit settings. |
| `tools.schemas.DCRResult` · Golden | `status: success \| partial \| not_applicable`, `summaries: tuple[DCRSummary, ...]`, `diagnostics: tuple[AnalysisWarning, ...]`, `artifacts: tuple[ArtifactRef, ...]`, `provenance: AnalysisProvenance`. | The handler turns scientific outcomes into summaries, owns run-level diagnostics, and persists detailed tables when appropriate. |
| `tools.capabilities.ScientificRequirement` · Golden | `check_id`, `description`, `severity: required \| recommended`. | Stable ID links a requirement to a deterministic check. |
| `tools.capabilities.RequirementOutcome` · Extension | `check_id`, `status: passed \| failed \| unknown`, `diagnostics: tuple[AnalysisWarning, ...]`. | Records what a check found for the requested method and data. The method defines how a required unknown affects applicability. |
| `tools.capabilities.ToolCapability` · Golden | `name`, `version`, `description`, `accepted_modalities`, `required_columns`, `scientific_requirements: tuple[ScientificRequirement, ...]`, `produces: tuple[str, ...]`. | Machine-readable discovery metadata. Handler or scientific kernel performs the checks. |
| `tools.registry.ToolRegistry` · Extension interface | `get(name, version) -> RegisteredTool`; a runtime `RegisteredTool` provides capability, request and result types, and a typed invocation callable. | Register concrete handlers at the entry point. Use concrete named request and response types from the registry to generate MCP schemas. |
| `workflows.graph.WorkflowNode` · Golden | `node_id`, `tool_name`, `tool_version`, `arguments: Mapping[str, JsonValue]`, `bindings: tuple[ArgumentBinding, ...]`, `depends_on: tuple[str, ...]`. An `ArgumentBinding` pairs an input field with an `OutputRef(node_id, field_path)`. | Separate explicit bindings from literal JSON. Validate fully resolved inputs against the registered tool schema. |
| `workflows.graph.WorkflowSpec` · Golden | `workflow_id`, `objective`, `nodes: tuple[WorkflowNode, ...]`. | Node IDs are unique. Dependencies and output references identify valid nodes. The graph is acyclic and referenced output types (including artifact schemas) must fit destination inputs. |
| `workflows.provenance.WorkflowRun` · Extension | `workflow_run_id`, `spec: ArtifactRef`, `node_runs: tuple[WorkflowNodeRun, ...]`, `status`, `started_at: AwareDatetime`, `finished_at: AwareDatetime?`. `WorkflowNodeRun` holds `node_id`, `status`, `analysis_id?`, `outputs: tuple[ArtifactRef, ...]`, `diagnostics`. | Graph execution keeps per-node lineage and distinguishes a failed invocation from a completed method that found its data inapplicable. The executor depends on tool contracts. |

The concrete handler entry point is `analyze_dcr(request: DCRRequest, *, repo: BatteryRepository, artifact_store: ArtifactStore) -> DCRResult`. `ArtifactStore` is a proposed data-boundary interface that writes a manifest or table and returns an `ArtifactRef`. MCP registers the same handler used in direct Python calls. A workflow invokes the handler through its registered contract.

## Parameter, model, and PyBaMM model-options ontology

Electrochemical simulation models are not flat labels: a PyBaMM model is a **base model family** (`SPM`, `SPMe`, `DFN`, …) composed with **physics submodel options** (thermal, SEI, lithium plating, particle mechanics, geometry, and electrical submodels). Turning on an option changes which parameters are required, which other options are compatible, and which spatial/temporal fields can be exported.

Separating **Ontology (searchable catalog definitions)** from **Instances (pinned run contracts)** makes models, options, and parameters searchable and statically validatable before invoking a solver.

```mermaid
flowchart LR
    subgraph Ontology["Searchable Catalog and Ontology"]
        ParamDef["ParameterDefinition (canonical ID, scope, unit, backend_key)"]
        Family["ModelFamily (SPM, SPMe, DFN, MPM, MSMR)"]
        OptDef["ModelOptionDefinition (category, key, values, compatibility)"]
        Family --- OptDef
        OptDef -- "requires" --> ParamDef
    end

    subgraph Instances["Versioned Run Contracts"]
        ParamVal["ParameterValue and ParameterEstimate"]
        ParamSet["ParameterSet (pinned values and curve artifacts)"]
        ModelSpec["ModelSpec (family, ModelOptions, backend_version)"]
        SimSpec["SimulationSpec (ModelSpec, ParameterSet, ProtocolProgram, Mesh, Solver)"]
    end

    ParamDef -. "defines" .-> ParamVal
    ParamVal --> ParamSet
    Family -. "selected by" .-> ModelSpec
    OptDef -. "selected by" .-> ModelSpec
    ModelSpec --> SimSpec
    ParamSet --> SimSpec
```

### Parameter and simulation contracts

| Class and ownership | Shape | Contract |
| --- | --- | --- |
| `domain.parameter.ParameterDefinition` · Extension | `parameter_id`, `display_name`, `scope: ParameterScope`, `quantity`, `unit`, `value_kind: scalar \| function`, `valid_range: tuple[float, float]?`, `backend_keys: tuple[BackendKeyMapping, ...]`. `ParameterScope` covers `negative_electrode`, `positive_electrode`, `separator`, `electrolyte`, `cell`, `thermal`, `sei`, `lithium_plating`, `mechanics`. | Canonical dictionary entry for one physical parameter. `BackendKeyMapping(backend, key, unit_scale)` maps canonical IDs to backend-specific names (such as PyBaMM parameter strings) at the adapter boundary. |
| `domain.parameter.ParameterValue` · Extension | `parameter_id`, `value: float?`, `function_artifact: ArtifactRef?`, `unit`, `conditions: ParameterConditions?`, `source: ArtifactRef?`. `ParameterConditions` carries `temperature_c?`, `soc?`, and `scope?`. | Exactly one of `value` (for scalar parameters) or `function_artifact` (for curves such as OCP or diffusivity) is set. Adapters validate unit and kind against `ParameterDefinition`. |
| `domain.parameter.ParameterEstimate` · Extension | `parameter: ParameterValue`, `uncertainty: ParameterUncertainty?`, `analysis_id`, `fit_quality?`. `ParameterUncertainty` carries `lower`, `upper`, `confidence_level`, `method`. | Keeps a point estimate, its uncertainty, and the source fit identifiable. Joint covariance can be stored as an artifact. |
| `simulation.parameters.ParameterSet` · Extension | `parameter_set_id`, `revision: int`, `base_reference?`, `scopes: tuple[ParameterScope, ...]`, `values: tuple[ParameterValue, ...]`, `source_analysis_ids: tuple[str, ...]`. | Complete, pinned parameter revision (for example, a literature reference like `Chen2020` or a fitted cell design set). Uniqueness is keyed on `(parameter_id, conditions)`. Validated against a `ModelSpec`'s required parameters before solve. |
| `simulation.models.ModelFamily` · Extension | `Literal["SPM", "SPMe", "DFN", "MPM", "MSMR", "ECM"]`. | Core electrochemical formulation. |
| `simulation.models.ModelOptions` · Extension | Grouped physics submodel choices (`thermal`, `degradation`, `particle`, `geometry_electrical` sub-records; see taxonomy below). | Typed, frozen representation of PyBaMM `options`. Defaults correspond to isothermal, single-particle-size, no-degradation baseline physics. Cross-field validators reject known invalid combinations. |
| `simulation.models.ModelOptionDefinition` · Extension | `option_key`, `category: thermal \| degradation \| particle \| geometry_electrical`, `value`, `description`, `supported_families: tuple[ModelFamily, ...]`, `requires_options: tuple[OptionConstraint, ...]`, `incompatible_with: tuple[OptionConstraint, ...]`, `required_parameters: tuple[str, ...]`, `exposed_fields: tuple[str, ...]`. | Searchable ontology entry for one option/value pair. Declares which `ParameterDefinition` IDs become mandatory and which xarray output fields become available when selected. |
| `simulation.models.ModelOptionCatalog` · Extension | Registry of `ParameterDefinition` and `ModelOptionDefinition` records with query methods: `list_options(category?, family?)`, `required_parameters(model: ModelSpec)`, `validate_compatibility(model: ModelSpec, parameters: ParameterSet)`, `matching_parameter_sets(model: ModelSpec, candidates)`. | Powers both pre-solve validation and agent/tool discovery (for example, finding which degradation options work with `SPMe` or which parameters a `ParameterSet` is missing for `DFN + lumped thermal`). |
| `simulation.models.ModelSpec` · Extension | `family: ModelFamily`, `options: ModelOptions`, `backend: Literal["pybamm"]`, `backend_version`. | Identifies the exact electrochemical model and submodel physics configuration. |
| `simulation.models.SimulationSpec` · Extension | `model: ModelSpec`, `parameters: ParameterSet`, `experiment: ProtocolProgram`, `initial_soc`, `mesh: MeshSpec`, `solver: SolverSpec`, `requested_fields: tuple[str, ...]`. `SolverSpec` includes solver ID, version, and tolerances. `MeshSpec` has named domain and particle discretizations. | The backend receives explicit model, parameter, protocol, mesh, and solver inputs. Convert stored current convention at the PyBaMM adapter boundary. |
| `simulation.solver.SimulationRun` · Extension | `run: AnalysisRun`, `observables: DatasetRef?`, `fields: tuple[SimulationFieldRef, ...]`. `SimulationFieldRef` carries `quantity`, `unit`, `dimensions: tuple[str, ...]`, `artifact: ArtifactRef`. | Tabular traces can use `DatasetRef`. Fields use named axes such as `time`, `x`, and `r`. The array artifact carries coordinates, values, and units. |
| `simulation.sensitivities.SensitivitySpec` / `SensitivityResult` · Extension | `simulation: SimulationSpec`, parameter IDs, perturbations or differentiation settings, and output names → `run: AnalysisRun`, sensitivity artifact with parameter and output axes, and diagnostics. | Both ends identify the exact simulated quantities and parameter revision. Sensitivity values retain derivative units. |
| Parameter inference · Extension | `ParameterFitSpec(method_version, model, fitted_parameter_ids, initial_values, bounds, objective, optimizer_settings)` → `ParameterFitResult(run, estimates: tuple[ParameterEstimate, ...], residuals: ArtifactRef?, covariance: ArtifactRef?, diagnostics)`. | The fitting function receives the observations explicitly. A fitted estimate can seed a `ParameterSet` after compatibility checks. A simulation-backed fitter belongs in `simulation`; a direct fit to measurements belongs with its scientific method. |

### Searchable PyBaMM model-options taxonomy

The `ModelOptions` record groups PyBaMM's submodel options into four physical categories. The catalog starts with the curated subset below and expands as new submodels are tested:

| Category | Option key | Candidate values | Links in ontology |
| --- | --- | --- | --- |
| **Thermal** | `thermal` | `isothermal`, `lumped`, `x-lumped`, `x-full` | Non-isothermal values require `thermal` scope parameters (heat capacity, cooling coefficient, reversible heat) and expose temperature fields (`cell_temperature_k`, `x_temperature_k`). |
| **Degradation & side reactions** | `sei` | `none`, `constant`, `reaction limited`, `ec reaction limited`, `interstitial-diffusion limited`, `solvent-diffusion limited`, `electron-migration limited` | Non-`none` values require `sei` scope parameters and expose `sei_thickness_m` and capacity-loss observables. |
| **Degradation & side reactions** | `sei_porosity_change` | `false`, `true` | Requires `sei != "none"`; couples SEI growth to electrode porosity. |
| **Degradation & side reactions** | `lithium_plating` | `none`, `irreversible`, `reversible`, `partially reversible` | Non-`none` values require `lithium_plating` scope parameters and expose plated lithium concentration/capacity fields. |
| **Degradation & side reactions** | `loss_of_active_material` | `none`, `stress-driven`, `reaction-driven`, `current-driven`, `stress and reaction-driven` | `stress-driven` requires `particle_mechanics != "none"`; exposes active volume fraction fields. |
| **Particle & electrode** | `particle` | `Fickian diffusion`, `uniform profile`, `quadratic profile`, `quartic profile`, `MSMR` | Controls solid-phase transport equations and particle radial discretization requirements. |
| **Particle & electrode** | `particle_size` | `single`, `distribution` | `distribution` requires particle-size distribution parameters (typically paired with `MPM` or supported `DFN` configurations). |
| **Particle & electrode** | `particle_mechanics` | `none`, `swelling only`, `swelling and cracking` | Non-`none` values require `mechanics` scope parameters (Young's modulus, partial molar volume) and expose stress/crack fields. |
| **Particle & electrode** | `open_circuit_potential` | `single`, `current sigmoid`, `Wycisk` | Non-`single` values require hysteresis parameters on the electrode OCP definitions. |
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
3. A fit uses the valid evidence to produce `ParameterEstimate` records. A `ParameterSet` pins the values used by a `SimulationSpec` whose `ModelSpec` selects `DFN` plus `ModelOptions(thermal="lumped", sei="ec reaction limited")` under a versioned `ProtocolProgram`. Before solving, `ModelOptionCatalog` verifies option compatibility and confirms every required parameter is present. A sensitivity run records how the chosen outputs respond to changes in those parameters.
4. Later, a training manifest references measured traces and simulated fields, records its split, and feeds the neural operator. Training and evaluation leave versioned artifacts that can be compared with the original observations.

## Decisions to settle as the classes become code

| Decision | Starting proposal and evidence to gather |
| --- | --- |
| Result and failure shape | Use a named measurement/unavailable union for DCR attempts. Verify it handles truncated and sparsely sampled pulses and serializes into the planned batch schema. |
| Samples vs. segment slicing | Pass pre-sliced `pulse_samples` and `baseline_samples` alongside `PulseSegments` provenance so `calculate_dcr` works cleanly with `BatteryRepository.scan_segment`. Confirm whether batch callers also need an explicit `row_index` column. |
| Active area and SOC conventions | Decide which electrode's `active_area_cm2` (`positive_electrode` vs. explicit cell-level area) `analyze_dcr` supplies for ASR, and whether `soc` is an optional cycling column or derived by a method. |
| Versioned input identity | Keep existing `DatasetRef` and `DataSegment` semantics. For future array slicing, define an axis-based reference when an actual consumer needs it. |
| Reproducible method outputs | Persist a readable resolved settings artifact with its digest. Demonstrate that two settings applied to the same dataset can be distinguished in both results and provenance. |
| Tool and workflow typing | Start with tool-schema validation and explicit output references. Demonstrate a two-node graph, including rejection of a type mismatch and a cycle, before introducing more graph types. Note that simulation/ML tool schemas will later require expanding `TOOL_CONTRACT_LAYERS["schemas"]` in `scripts/check_architecture.py`. |
| PyBaMM option catalog curation | Start with `SPM`, `SPMe`, and `DFN` plus `thermal`, `sei`, and `lithium_plating` options validated against one pinned PyBaMM version and reference `ParameterSet` (`Chen2020`) before expanding the full taxonomy. |
| Protocol execution across devices | Draft the same short current/rest recipe for one cycler and one simulator. Verify step boundaries, cutoff semantics, and charge/discharge sign conversion before expanding the step vocabulary. |

Start implementation by exercising one typed path from `DataSegment` and `DCRSpec` through a measurement or diagnostic to a result and provenance. Use the resulting contracts to test which shapes transfer to capacity, simulation, and ML.
