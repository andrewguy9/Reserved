# Open vocabulary experiment

Implemented on `codex/open-device-vocabulary` in
`/private/tmp/reserved-open-vocabulary`, originally based on `7f8148f`.
The PR targets `main`, reconciled with `2b953fe`; see the integration section
below. The original checkout and its uncommitted changes are preserved.

## Result

The flat config is retained. Only a unique non-empty string `name` is required.
Every other key is optional, including `type`: strings are metadata and
non-negative integers are resources.
The daemon can account for `concurrency`, `tokens`, or any other resource
without adding fields to the implementation. Metadata such as `model` is now
preserved and matched by clients.
Each device allocation needs at least one positive resource claim. The config
can contain devices with no counters, but those entries have no capacity to
reserve. Query wildcards claim full configured counters and resolve in clients. The config
generator and current examples use `ram` in MiB; older configs can keep their
existing resource names when callers use the same names.
The generator uses `threads` for logical CPU hardware threads and `sms` for
NVIDIA streaming multiprocessors. Manually configured Apple GPUs use `cores`.
These describe capacity within a device, with no performance normalization.

```json
{"devices":[{"name":"api","type":"service","model":"example","concurrency":2}]}
```

```python
with Reservation("call", DeviceConstraint(type="service", model="example", concurrency=1)) as lease:
    assert lease.devices[0].resources == {"concurrency": 1}
```

Run [the service-counter example](examples/README.md#open-vocabulary-experiment)
without a GPU. It exercises accounting only; it does not contact a service.

## Does the code get cleaner?

Grant, release, protocol serialization, eligibility matching, and presentation
now iterate over resource keys. Grant and release each have one accounting
loop, replacing separate RAM and compute branches. `DeviceAvailability` can be
shared directly in status because its maps are immutable, eliminating the
separate `DeviceStatus` model and field-by-field projection. Constraints and
allocations expose maps instead of one Python attribute per resource.

Against `main` at `2b953fe`, `grant()` goes from 76 to 67 lines, `release()` from
36 to 35, and `status()` from 23 to 12. The core is 313 lines versus 336.
Generic validation adds code, while CUDA address parsing has moved
to the SDK's hardware helpers. The experiment makes
accounting less repetitive and extension cheaper; it does not demonstrate a
smaller overall implementation. The CLI also grows because it now parses and
validates arbitrary attributes rather than silently ignoring them.

Resource-name conventions now live in the config generator's hardware
detection. Neither the CLI parser nor the solvers name a resource. Consolidate
minimizes devices across existing and incoming reservations; Spread keeps
incoming reservation footprints small, then minimizes pairs sharing devices
across the machine snapshot. Both consider complete feasible
assignments with deterministic declaration-order ties. The experimental
ranking-resource constructor argument is removed. CUDA identity and torch
lookup still use their existing name/UUID adapter.

The solvers now use backtracking with branch-and-bound and memoized states.
This adds search machinery while removing the counter-specific heuristic and
false failures from irrevocable greedy choices. Large ambiguous requests can
still require exponential work. No constraint-variable language is added.

## Public behavior changes

- Config stays flat; unknown attributes are preserved rather than discarded.
  Duplicate identities, empty keys, negative counters, booleans, fractional
  values, null, and nested values are rejected. `name` is the only required
  attribute; `type` has no special value rules.
- `DeviceConstraint(*, name=None, **attributes)` matches string
  metadata and claims integer resources. Constraints are immutable and expose
  `.metadata` and `.resources` maps, replacing individual resource attributes.
  The positional type shorthand is removed: use `DeviceConstraint(type="cuda", ram=8192)`.
  The query value `"*"` is reserved for a full configured resource claim.
- `DeviceAllocation(name, **resources)` keeps keyword counter construction and
  exposes `.resources`. Fixed positional resource arguments and `.ram_mb` /
  `.compute_units` field access are removed in this experimental branch.
- Requests and grants stay flat: `name` plus explicit claims. Omitted claims
  are zero, without synthesized zero-valued keys in grants. Explicit zero
  claims still require a resource declared by the device. No numeric coercion
  is performed on the wire; metadata cannot be claimed as capacity. Every
  allocation needs a positive claim; empty and all-zero allocations reject the
  entire request without leases. Marker reservations have no allocations.
- Status devices are `{name, metadata, capacity, available}`. Separate maps
  avoid collisions with attributes called `available`, `capacity`, or
  `metadata`. Human and HTTP status use declared keys instead of fixed units.
- The CLI preserves all attribute keys verbatim, with uniform value validation.
  Values parse as JSON scalars when possible and otherwise strings.
  Use the exact keys from config: `ram=8192` for the generated config;
  `ram_mb=8192` means a separate resource named `ram_mb`, if configured.
  Numeric-looking metadata needs
  JSON quotes preserved through the shell, for example `revision='"123"'`.
  Duplicate fields and invalid counter values are usage errors.

These are experimental SDK and status API changes. Install the matching daemon,
launcher, and worker versions together. The broader nested-config and richer
solver proposal in [DATA_CATEGORIES_PROPOSAL.md](DATA_CATEGORIES_PROPOSAL.md)
remains separate.

## Tradeoffs and limits

Type inference cannot distinguish an integer fact from consumable capacity.
Represent numeric metadata as strings, with equality matching; numeric
comparisons over metadata and fractional resources would need another design.
`name` remains reserved identity and `type` remains a metadata convention.

A transport probe on this macOS host exposed an existing ancillary truncation
limitation, outside the data-model change: sending eight lease copies into a
one-descriptor `recvmsg` buffer allocated eight descriptors, but Python exposed
only one in the truncated ancillary data. Closing the exposed descriptor and
transport did not close the hidden copies in the probe process. The existing
SCM_RIGHTS receive helper remains unchanged; this experiment does not claim to
fix or verify cleanup of truncated ancillary transfers. The probe ran in a
disposable process, so its descriptors were closed at process exit. New tests
do verify closing all exposed descriptors when a complete grant is malformed,
including a response split across stream reads.

Real-card CUDA UUID resolution is unverified. Tests exercise real launcher and
SDK process handoff with fake torch UUIDs under reordered and single-card views.
Linux service-manager behavior is unverified on this macOS host. The unchanged
root `reserved.example.json` still contains legacy `cuda:0` names. It now loads
as generic ledger data, but CUDA launch/torch helpers require UUID addresses.
All five JSON configs under `examples/` load.

## Working checklist and verification

- [x] Read the implementation, relevant tests, README, architecture, and design;
  inspect the working tree and preserve existing user changes.
- [x] Bound the experiment to config normalization, generic accounting,
  protocol conversion, SDK/CLI matching, and status presentation. No queue,
  enforcement, persistence, multi-machine coordination, or richer solver DSL.
- [x] Check atomic failure, accounting, independent release, explicit zero vs.
  missing claims, unknown keys, malformed values, and caller-input preservation
  in `tests/test_open_vocabulary.py` and the migrated existing tests.
- [x] Check the stale-snapshot race, custom resource exhaustion, independent
  leases, inherited worker adoption, last-copy lifetime after parent release,
  crash recovery, and restart invalidation with real daemon subprocesses in
  `tests/test_inherited_lease.py`.
- [x] Check received-descriptor ownership on malformed complete grants with
  real socketpairs and SCM_RIGHTS in `tests/test_sdk_client.py`. Ownership
  remains in `_send_reserve()` until it returns; parse failures close its
  exposed received descriptors. Unchanged daemon socketpair ownership and
  handoff mechanics are exercised by the existing process suite.
- [x] Check generic HTML cells and escaping of metadata and resource keys in
  `tests/test_http_status.py`; human status is checked by CLI and custom-key tests.
- [x] Focused pure tests passed, followed by the full suite: 261 passed before
  adding the restart and custom HTML assertions.
- [x] Final `make check` in `.venv` after the CLI alias removal: **267 passed in
  31.62s**. Log: `/private/tmp/reserved-open-vocabulary-cli-check.log`.
- [x] Smoke-tested the installed `reserve` and `reserve-status` commands
  against the service example on a temporary socket. The child adopted
  `{concurrency: 1}` and status returned to `concurrency=2/2` after release.
- [x] Final diff and whitespace review, including the new untracked files.
  Validated 15 JSON documents in markdown, 10 config examples (including all
  five JSON files in `examples/`), and the new relative links.

Development environment: Python 3.14, installed with
`.venv/bin/python -m pip install -e '.[dev]'`. Final suite command:
`source .venv/bin/activate && make check` (temporary local sockets require
execution outside the filesystem sandbox). No type-checker or linter was run.

## CLI alias removal review

The review stages below record the conventions at the time. The final `ram`
generator convention is documented in the follow-up section at the end.

- [x] Removed resource-name translation and key-specific numeric validation
  from `reserved/bin/reserve.py`. Parsing uses one generic attribute loop.
- [x] Regression tests failed before the change for alias collisions and
  conventional resource names used as string metadata; they now pass.
  `ram`, `ram_mb`, `compute`, and `compute_units` can coexist as distinct keys.
- [x] Updated CLI help, examples, installation and getting-started guides,
  current design docs, and the proposed CLI rules to use exact config keys.
  Generator conventions remain `ram_mb` and `compute_units`.
- [x] Focused CLI and open-vocabulary tests: 63 passed. Final `make check`:
  267 passed. Audited CLI string constants for resource names, loaded all five
  example configs, and checked the diff and whitespace. The original checkout's
  user changes remain intact.

This follow-up changes parsing and the documented command spelling. Allocation
policy and lease mechanics remain covered by the full suite; no OS mechanics
were changed by removing aliases. The previously recorded verification gaps
still apply.

## Device-count solver cleanup (initial scope)

This records the first request-only implementation. The machine-wide correction
below supersedes that scope; its verification results remain historical.

Requested behavior: resource quantities determine fit; placement preference is
about devices and reservation boundaries. The user confirmed that separation
is a preference and that sharing or splitting remains allowed when necessary.

- `ConsolidateSolver()` minimizes the union of devices across the request.
- `SpreadSolver()` first minimizes total per-reservation device footprints,
  then the number of reservation pairs sharing each device, summed over devices.
  Multiple allocations on one device count once per reservation. Keeping a
  reservation whole takes priority over avoiding a shared device.
- Only reservations in this request are compared; the existing solver input
  contains device availability, not other clients' reservation footprints.
- Ties follow constraint and config order. Empty marker reservations do not
  count as device users. Duplicate reservation labels do not merge identities.
- Shared search copies resource counters, checks metadata and pins, backtracks,
  prunes with objective lower bounds, and memoizes equivalent remaining states.
  Past reservation identities are irrelevant once their device counts and
  resource claims have been accounted for. No variable language is added.
- Search can take exponential time and uses Python recursion, so large requests
  can also encounter the interpreter's recursion limit. There is no search
  cutoff reported as an infeasible request. This is intended for small
  single-machine placement requests, not a general scheduling service.

Working checklist:

- [x] Inspect the current solver and tests, preserve the experiment worktree,
  and state policy before editing. No daemon or lease ownership changes.
- [x] Replace counter-ranking expectations with device-count and reservation
  expectations. Twelve cases failed against the previous solver.
- [x] Verify optimality and declaration-order ties against independent exhaustive
  enumeration over 30 small cases. Verify generic resource names, unit scaling,
  all-counter feasibility, backtracking past a greedy failure, pins, marker
  reservations, sharing/splitting, and input preservation.
- [x] Focused solver, vocabulary, and CLI checks: 130 passed.
- [x] Real daemon and inherited-lease suite: 24 passed. New tests compare
  Consolidate/Spread reservation placement, independent release, and UUID
  mapping in an unmasked parent and a launcher-masked worker, using fake torch
  properties with real sockets and subprocesses. Real-card CUDA remains a gap.
- [x] Update README, architecture, design, and the proposed solver evolution.
  A single-reservation CLI call now keeps its allocations compact under either
  policy; distinct device requirements still need explicit name pins.
- [x] Audit solver string constants: no conventional resource names or ranking
  resource constructor argument. A disposable 20-reservation/three-device probe
  produced Consolidate counts 10/10/0 and Spread counts 7/7/6; this is a small
  smoke check, not a general performance guarantee.
- [x] Final `make check`: **319 passed in 33.73s**, after the final
  implementation change. Log:
  `/private/tmp/reserved-open-vocabulary-solvers-check.log`.
- [x] Reviewed the final diff and whitespace, including untracked files;
  validated 15 Markdown JSON documents, all five example configs, and the
  report links. The original checkout's user changes remain intact.

Review of repeated naming assumptions is recorded in [LEARNINGS.md](LEARNINGS.md)
and the implementation checklist is refined in [AGENTS.md](AGENTS.md).
The earlier CLI-only verification result remains historical; the final solver
suite result belongs to this follow-up.

## Machine-wide reservation context correction

The initial device-count implementation used only the reservations in one
incoming request. That did not meet the user's intended policy across separate
jobs. A probe before the correction placed a new 20-slot job on an idle device
under Consolidate and on an occupied device under Spread, depending on config
order. The intended behavior for A holding 10 of 100 slots is the reverse:
Consolidate packs B with A if it fits; Spread prefers an idle eligible device.

The SDK's `Reservation` and `Request` paths and the CLI now pass the full
status object to `solve(specs, snapshot)`. Both `devices` and `reservations`
arrays are required; a device-only snapshot no longer silently means an idle
machine. Custom solvers receive this full object too. Per-device counts start
from distinct device names in each active reservation. Repeated allocations
count once, equal labels do not merge reservations, and empty markers touch no
devices. Zero-resource device leases still count as users. Existing assignments
stay fixed, and available counters already exclude their claims.

Consolidate minimizes occupied devices after adding the incoming request.
Spread keeps incoming reservations compact, then minimizes sharing with active
and incoming reservations. Resource names and amounts affect feasibility only.
Ties among idle devices use config order. A fresh snapshot after release drops
the old device users; no solver occupancy state persists between calls.
Preferences remain best effort if leases change between status and grant.

Working checklist:

- [x] Read the relevant solver, SDK, CLI, tests, and policy documentation;
  preserve the original checkout and experiment worktree changes.
- [x] Reproduce the discarded-context problem and add sequential 10/100 then
  20/100 ledger cases, occupied-device preference, active footprint deduplication,
  malformed context rejection, and proof that existing claims are not subtracted
  twice. Seven selected new cases failed against the previous interface.
- [x] Pass full status through all three public acquisition entrypoints and
  update direct solver fixtures and the custom solver delegation contract.
- [x] Compare both policies against independent exhaustive enumeration over
  **90 small cases**, including active reservation device sets.
- [x] Test separate live acquisitions using `Reservation`, `Request`, and the
  real CLI under both policies (six combinations). Verify the first lease
  remains healthy, the new device choice matches policy, CLI worker adoption
  and UUID mapping work with fake torch properties, and released leases leave
  the machine idle for the next acquisition.
- [x] Final `make check`: **410 passed in 41.24s** after the last code change.
  Log: `/private/tmp/reserved-open-vocabulary-machine-placement-check.log`.
- [x] Correct README, architecture, design, proposal notes, and the recurring
  scope lesson/checklist. The earlier request-only section is historical.
- [x] Final whitespace and diff checks, including untracked files; validated
  15 Markdown JSON documents, all five example configs, and report links.
  Audited all SDK/CLI solver calls for full-status dataflow and verified no
  conventional resource-name constants in the solver.

The daemon protocol, atomic capacity check, and lease descriptor ownership are
unchanged by this context correction. The recorded real-card, Linux, ancillary
truncation, and large-search limitations remain. No type-checker or linter gate
was run.

## Name-only device contract

This section records the pre-integration stage. Main's positive-claim rule
supersedes its name-only acquisition results, while retaining name-only configs.

A final attribute audit found `type` was still required at config load and
privileged in the SDK and CLI. CUDA-shaped names were also being validated
during config load, generic acquisition, and adoption. The user specified that
`name` is the sole required field and all other attributes are open-ended.

The corrected contract is:

- Config requires only a unique non-empty string `name`. A device with no
  counters or metadata is valid. No metadata is inferred from its name.
- Every other key follows the same rule: string metadata or non-negative
  integer capacity. `type` is optional and can be either category according to
  its value. Null, booleans, fractions, and nested values remain invalid.
- `DeviceConstraint(*, name=None, **attributes)` has no positional type
  shorthand. Use `DeviceConstraint(type="cuda")` when matching configured
  metadata. The CLI gives only `name` special parsing treatment.
- The core, daemon policy, protocol, solvers, and CLI parser do not define
  resource names. The generator supplies conventions such as `ram_mb` and
  `compute_units`; operators can configure any other valid keys.
- CUDA name parsing moved from `core.py` to SDK launch/torch helpers. Generic
  config, acquisition, and adoption treat names as opaque identity. Hardware
  helpers still require addressable CUDA UUID names when used; a mapping error
  leaves the owner's lease alive. Generated CUDA names and UUID lookup behavior
  remain the same.

Working checklist:

- [x] Audit remaining attribute requirements and preserve all prior worktree
  and original-checkout user changes. Bound this follow-up to removing the
  globally privileged `type` key and separating hardware address validation.
- [x] Seven selected regression cases failed before the change. Verify bare
  names, metadata-only and counter-only devices, integer `type` counters, and
  generic keyword constraint construction.
- [x] Update all SDK calls and runnable examples to keyword attributes. Move
  CUDA validation tests with the helper; retain strict malformed-address tests.
- [x] Focused core, SDK, vocabulary, solver, CLI, and generator checks:
  **317 passed**.
- [x] Real-daemon tests cover name-only, untyped counter, and integer `type`
  devices through both SDK and CLI acquisition, worker launch, and adoption.
  Opaque CUDA-looking leases can be adopted; attempting unsupported hardware
  mapping reports a clear error while keeping the lease open.
- [x] Final `make check`: **438 passed in 49.99s** after the final code change.
  Log: `/private/tmp/reserved-open-vocabulary-name-only-check.log`.
- [x] Final source/signature audit confirms only `name` is a special constraint
  argument, and no `type`/CUDA/RAM/compute attribute constants remain in the core
  or generic parser/solver logic. Validated 16 Markdown JSON documents, 12 config
  examples, report links, and tracked/untracked whitespace. The only positional
  constraint call remaining in Python is the intentional rejection test.

The older nested-map proposal is marked as historical: its mandatory-kind
schema is not the current implementation. The root legacy example now loads
as generic ledger data, while still requiring UUID names for actual CUDA
launch/torch use. Earlier verification gaps for real GPUs, Linux services,
ancillary truncation, and large search workloads remain recorded above.

## Integration with current main

This records the merge before the generator naming follow-up below.

The user chose to target `main` and reconcile its newer behavior. This branch
merges `2b953fe` and preserves the following contracts without introducing
resource names into generic code:

- Query `"*"` claims a counter's full configured capacity, not its remaining
  capacity. Expansion happens separately for each candidate and resource key.
  Only explicit non-negative integer claims reach the daemon.
- Each device allocation must claim a positive amount of at least one
  resource. Empty and all-zero allocations reject the entire request without
  accounting changes or leases. Zero wildcard candidates are skipped unless
  another counter in the allocation is positive. Empty marker reservations
  remain valid. This supersedes the earlier zero-claim acquisition behavior
  recorded in the historical stages above.
- Every supplied metadata filter and resource key must be satisfied. A typo
  cannot be ignored alongside otherwise valid numeric or wildcard claims.
- The CPU config generator and its tests match `main` unchanged: CPU budgets
  use logical core counts and a default 80% of host RAM. Separate CPU/GPU RAM
  fraction options are retained, and the current docs describe them.

No RAM/compute aliases return. `ram`, `ram_mb`, `compute`, and `compute_units`
remain distinct opaque keys outside the generator's naming conventions and
examples. A unique non-empty `name` is still the only required config
attribute. A catalog entry with no counters is valid but has no reservable
capacity. `type` remains optional, follows the same string/integer categories,
and is not a positional SDK argument.

Final integration checklist and evidence:

- [x] Review the newer main changes and reconcile the core, SDK, CLI, solver,
  documentation, and tests. Confirm the generator and its tests have no diff
  against `origin/main`.
- [x] Focused accounting, state, solver, vocabulary, wildcard, CLI, SDK, and
  generator tests: **406 passed**. Command: `.venv/bin/python -m pytest
  tests/test_core.py tests/test_daemon_state.py tests/test_solvers.py
  tests/test_open_vocabulary.py tests/test_resource_wildcards.py
  tests/test_reserve_cli.py tests/test_sdk_client.py tests/test_generate_config.py
  -q --tb=short`.
- [x] Real socket/subprocess lease checks: **55 passed in 53.17s** with
  `.venv/bin/python -m pytest tests/test_inherited_lease.py -q --tb=short`.
  Wildcard grants and inherited workers receive concrete numeric claims;
  invalid SDK, Request, CLI, and direct protocol allocations create no leases;
  a stale full-capacity plan fails without changing an existing lease.
- [x] Restore main's positive-claim state-machine regressions and run the
  final project check in the development environment:
  `PATH="$PWD/.venv/bin:$PATH" make check`: **531 passed in 66.51s**.
  Log: `/private/tmp/reserved-open-vocabulary-main-final-check.log`.
  This includes atomic rejection, independent release, inherited/duplicated
  lease lifetime, process exit/crash cleanup, restart invalidation, machine-wide
  sequential placement, and 90 exhaustive small placement comparisons.
- [x] Load all six root/example JSON configs; validate 16 Markdown JSON
  documents and relative link paths; inspect the final diff and whitespace.
  Resource-name matches in the generic SDK and CLI are documentation examples.
- [x] Confirm the remote `main` still points to `2b953fe` before publication;
  inspect the original checkout and preserve its uncommitted changes.

The remaining limitations are unchanged: exact recursive placement can take
exponential work; real CUDA hardware and Linux service-manager behavior are
unverified here; the pre-existing ancillary truncation cleanup gap remains
documented above. CUDA mapping tests use fake torch views in real parent/child
processes. This experiment adds no constraint-variable language, queuing,
enforcement, persistence, or multi-machine behavior.

## RAM naming convention follow-up

The user prefers `ram` over `ram_mb`. The CPU and CUDA config generator now
emits `ram`, with values still in MiB and the same rounding, detection, and
independent RAM fraction options. Current configs, runnable examples, SDK/CLI
help examples, and user documentation use that convention.

The resource vocabulary remains open. Configs with `ram_mb` remain valid when
callers request that key; there is no translation between `ram` and `ram_mb`.
The core, protocol, solvers, and SDK/CLI parsing and accounting are unchanged.
Older tests retain arbitrary resource names, including `ram_mb`, to exercise
that contract. Prior review stages above describe their original conventions.

Working checklist and evidence:

- [x] Review generator, tests, README, architecture, and design. Bound the
  change to generated key names and matching examples; retain memory units,
  budgets, resource semantics, and all reservation guarantees.
- [x] Update existing generator expectations. Focused generator, vocabulary,
  wildcard, and CLI checks: **154 passed** with `.venv/bin/python -m pytest
  tests/test_generate_config.py tests/test_open_vocabulary.py
  tests/test_resource_wildcards.py tests/test_reserve_cli.py -q --tb=short`.
- [x] Run `examples/cpu_job.py`, `examples/launch_worker.py`, and CLI
  `type=cpu,ram=256` against an isolated real daemon using `examples/cpu.json`.
  Each succeeds; status shows `ram=768/1024` while held and restores
  `ram=1024/1024` after the last lease closes.
- [x] Final `PATH="$PWD/.venv/bin:$PATH" make check`: **531 passed in 67.32s**.
  Log: `/private/tmp/reserved-ram-convention-check.log`.
- [x] Load all six example configs; validate 16 Markdown JSON documents and
  relative links; inspect the final diff and whitespace. Preserve original
  checkout changes. Remaining platform/hardware verification gaps are unchanged.

## Native compute-count convention follow-up

The user selected CPU `threads`, NVIDIA GPU `sms`, and Metal `cores`.
The generator now emits `threads` from `os.cpu_count()` and `sms` from torch's
`multi_processor_count`. Memory remains `ram` in MiB with unchanged detection,
rounding, budgets, and fraction flags. Metal detection remains manual.

Current docs, help text, config examples, and the Metal worker use these names.
The Metal example claims `cores="*"`, so it follows the configured budget.
The old example's arbitrary 100-unit budget is replaced with a 38-core M2 Max
example, consistent with [Apple's specifications](https://support.apple.com/en-us/111835).
The root legacy sample uses 82 SMs for its RTX 3090 entries, as described in
[NVIDIA's GA102 whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf),
and 30 GPU cores for its 36 GiB M3 Max example, consistent with
[Apple's M3 Max specifications](https://support.apple.com/en-us/117736).

The runtime remains generic. It does not infer keys from device type or
translate `compute_units`, `compute`, `threads`, `sms`, or `cores`. Older
configs remain usable when callers request their exact keys. No fixed
percentage scale, performance-equivalence model, or alternative-plan language
is introduced by this naming change.

Working checklist and evidence:

- [x] Read generator/tests and current user, architecture, and design docs.
  Bound the change to naming conventions and matching native-count examples.
  Reservation policy, accounting, transport, hardware mapping, and lifetimes
  are unchanged; their existing guarantees remain covered by the full suite.
- [x] Update existing generator expectations. Focused generator, vocabulary,
  wildcard, and CLI checks: **154 passed** using `.venv/bin/python -m pytest
  tests/test_generate_config.py tests/test_open_vocabulary.py
  tests/test_resource_wildcards.py tests/test_reserve_cli.py -q --tb=short`.
- [x] Real isolated daemons accept numeric SDK claims and wildcard CLI claims
  for `threads`, `sms`, and `cores`. Inherited workers receive those exact keys,
  and closing the last lease restores all capacity. The Metal example script
  also succeeds. CUDA properties are simulated; these checks perform resource
  accounting without GPU execution.
- [x] Final `PATH="$PWD/.venv/bin:$PATH" make check`: **531 passed in 66.27s**.
  Log: `/private/tmp/reserved-native-counts-check.log`.
- [x] Load all six root/example configs; validate 16 Markdown JSON documents
  and relative links; inspect the final diff and whitespace. Platform and real
  GPU verification gaps remain as documented above.
