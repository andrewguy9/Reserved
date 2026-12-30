# Reserved learnings

## Resource vocabulary must remain opaque through parsing and placement

The open-vocabulary experiment generalized the ledger but initially retained
two old assumptions elsewhere: the CLI translated `ram` to `ram_mb` and
`compute` to `compute_units`, while both solvers ranked devices by a resource
counter, defaulting to `ram_mb`. User review identified both as inconsistent
with the intended boundary: the generator establishes naming conventions;
the other layers consume arbitrary configured names.

Evidence from the follow-up regression checks:

- Five CLI cases failed before removing aliases and special validation:
  conventional short/long names could not coexist, and conventional resource
  names could not be used as string metadata like other names.
- Twelve solver cases failed before adopting device-count objectives. With
  capacities of 4 and 10, claims of 4 and 6 used two devices instead of one.
  Spread kept different reservations on the same device. Greedy choices also
  rejected a flexible claim followed by a pinned claim despite a valid joint
  assignment.

The fixes preserve CLI keys verbatim and score complete placements by device
identities. Consolidate minimizes distinct devices across existing and incoming
reservations. Spread keeps incoming footprints small, then minimizes reservation
pairs sharing devices across the machine snapshot.
Counter values determine feasibility. Tests cover resource renaming and unit
scaling, reservation boundaries, and independently enumerated small placements.

The corresponding implementation checklist now requires auditing all layers
for resource-name assumptions and stating the unit of placement policy. The
lesson is specific to these Reserved review findings; device-kind mechanics
such as CUDA UUID handling remain explicit adapters.

## Placement policy must include existing machine reservations

The first device-count solver update compared only reservations arriving in one
request. SDK and CLI paths passed `status["devices"]` and discarded
`status["reservations"]`. This missed the user's intended machine-wide policy:
if A already holds 10% of a device and B later requests 20%, Consolidate should
reuse A's device if it fits, while Spread should prefer an idle device.

A pre-fix probe confirmed that Consolidate chose an idle device ahead of an
occupied one in config order, and Spread chose an occupied device ahead of an
idle one. Device-count scoring alone was insufficient without active lease
context. The corrected interface takes `solve(specs, snapshot)` with both
arrays required. It seeds reservation counts from distinct device names in each
active reservation; repeated allocations count once, equal labels remain
separate reservations, and availability is not reduced a second time.

Regression coverage includes sequential acquisitions through `Reservation`,
`Request`, and the actual CLI, plus small exhaustive comparisons with active
reservation footprints. The checklist now requires stating whether existing
leases are part of placement policy and testing across separate acquisitions.

## Name-only identity must also hold at API and mechanics boundaries

A contract audit found that the generic ledger still required string `type`
metadata and validated CUDA-shaped names at config load. The SDK's positional
`type` parameter and CLI parsing also privileged that key, while grant/adoption
parsing rejected otherwise valid opaque CUDA-looking names. Seven new cases
failed before the cleanup, including name-only and metadata-only devices,
integer `type` resources, and generic keyword constraints.

The loader now requires only a unique non-empty string name. Other keys use
the same string/integer rules. Constraints use `DeviceConstraint(*, name=None,
**attributes)` and the CLI treats only `name` as special. CUDA address parsing
moved from the core into SDK launch/torch helpers; generic grants and adoption
only validate the allocation record. Hardware mapping errors remain explicit,
and a failed launch-environment mapping leaves the owner's lease alive.

The checklist now calls out globally required attributes and the boundary
between opaque ledger identity and optional hardware-address conventions.
