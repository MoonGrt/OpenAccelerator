# Network memory banking

OpenAccel splits network activation and parameter storage into independently configurable,
address-interleaved banks. Banking is a generation-time hardware choice; it does not change
`network.json`, parameter IDs, tensor layouts, or numerical results.

## Configuration

The default configuration uses four banks for each memory:

```text
NETWORK_ACTIVATION_BANKS=4
NETWORK_PARAMETER_BANKS=4
```

Both values accept `1`, `2`, `4`, or `8`. They can be selected with `make menuconfig` or
temporarily overridden on a build command:

```text
make run MODEL=LeNet5 NETWORK_ACTIVATION_BANKS=2 NETWORK_PARAMETER_BANKS=8
```

The two values are part of the RTL and static-library cache key. Builds with different physical
memories therefore cannot reuse incompatible generated hardware.

## Address mapping

For `B` banks, logical word address `A` maps to:

```text
bank = A & (B - 1)
row  = A >> log2(B)
```

Consecutive words are distributed across consecutive banks. Requiring a power-of-two bank count
keeps this mapping identical in SystemVerilog, Chisel, and SpinalHDL and avoids divider hardware.
Bank depths are rounded up, so tensor and parameter element counts do not need to be multiples of
the bank count.

## Port and conflict rules

- Reads remain asynchronous and each generated consumer has an explicit logical read port.
- Parameter loading has one write stream and one implicit element counter per parameter ID.
- Each activation bank accepts at most one write per cycle. Producers targeting different banks
  proceed in parallel.
- If multiple producers target the same bank, the lowest physical write-port index wins. Every
  losing producer observes `write_ready=0`, holds its address/data and retries. This rule also
  covers duplicate-address writes and is identical in all three backends.
- A node cannot raise `done` until its final output write is accepted. Dependencies therefore
  never start from a partially committed tensor.
- Chisel and SpinalHDL forward a pending activation write to a same-address asynchronous read so
  their read-after-write behavior matches the SystemVerilog implementation.

The generic Transformer executor issues at most one logical write in each active scheduler state
and asserts that every request is accepted. CNN structural/shared mappings may have independent
engines active at once, so their node output ports use explicit ready/valid backpressure. Internal
assertions reject out-of-range acceptance and more than one accepted write per bank.

SystemVerilog emits compact bank arrays; Chisel and SpinalHDL use asynchronous `Mem` primitives
with explicit write-first behavior. This preserves the established scheduler timing without
expanding every word into a separately named register. For example, the Chisel structural RTL for
ResidualCNN dropped from roughly 260 MiB to 572 KiB after this inference boundary was introduced.

This arbitration contract is structure-mapping ABI v9 and participates in the build-cache key.
Replacing these asynchronous memories with synchronous SRAM still requires an explicit
request/response latency in the IR scheduler and is therefore a separate architectural change.
