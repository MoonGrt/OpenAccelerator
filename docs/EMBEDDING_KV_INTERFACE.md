# Embedding and KV-buffer interfaces

This document defines the shared behavior of the SystemVerilog, Chisel, and
SpinalHDL token-storage components. Signal spelling follows generated
SystemVerilog; Scala sources use the corresponding camel-case names.

## EmbeddingLookup

`EmbeddingLookup` is a stream wrapper around a statically sized signed lookup
table. The default demonstration instance uses four tokens and three elements
per embedding; both dimensions are generation parameters.

### Parameters

| Parameter | Meaning | Default |
| --- | --- | ---: |
| `DATA_WIDTH` | Signed table and output element width | 8 |
| `TOKEN_WIDTH` | Unsigned token-ID width | 16 |
| `VOCAB_SIZE` | Number of table rows | 4 |
| `EMBEDDING_DIM` | Elements in each row | 3 |

### Loading and lookup

- `parameter_valid/ready/data` loads exactly `VOCAB_SIZE * EMBEDDING_DIM`
  elements in token-major, element-minor order.
- `table_loaded` rises after the last accepted parameter and remains high until
  synchronous reset. Additional parameters are rejected.
- `token_valid/ready/id` accepts a token only after the table is complete and
  while no previous token is producing output.
- `token_error` is high whenever a valid request has `token_id >= VOCAB_SIZE`;
  an invalid request is not accepted.
- `output_valid/ready/data/index/last` emits one complete embedding in ascending
  element order. Data, index, and last remain stable during backpressure.
- Reset invalidates the table and any active output without physically clearing
  storage; parameters must then be loaded again.

The configuration-driven network uses the smaller combinational
`EmbeddingNode`. Its scheduler supplies a token ID, vocabulary size, and the
already-addressed parameter value. Invalid IDs produce zero; the standalone
wrapper exposes the error explicitly so users can reject malformed streams.

Schema-v2 `embedding` nodes use an int8 parameter tensor with shape
`[vocab_size, embedding_dim]`. Input bytes are interpreted as unsigned token
IDs, and the output shape is `input_shape + [embedding_dim]`.

## Gather

Schema-v2 `gather` is the general activation-tensor lookup operation. It takes
a data tensor and a rank-one int8 index tensor. The `axis` attribute is fixed
when RTL is generated, and the output replaces the selected data dimension
with the index count. Indices are signed non-negative values.

`GatherNode` computes the row-major index and source offsets and owns the
out-of-range rule. The generic network scheduler first reads and registers one
index, then reads the selected data on the next cycle. This two-phase access
avoids an asynchronous memory-read cascade. A negative or out-of-range index
produces zero in hardware; the software golden rejects it so malformed test
inputs are visible before RTL generation or regression.

## KvTensorBuffer

`KvTensorBuffer` retains separate signed key and value arrays for a statically
bounded token window.

### Parameters

| Parameter | Meaning | Default |
| --- | --- | ---: |
| `DATA_WIDTH` | Key/value element width | 8 |
| `MAX_TOKENS` | Maximum visible token count | 4 |
| `ELEMENTS_PER_TOKEN` | Elements in each K or V token | 3 |

### Append contract

- One `append_valid/ready` handshake stores one K/V element pair.
- The append position is implicit and advances element-major within the current
  token, then token-major.
- `visible_tokens` increases only after all `ELEMENTS_PER_TOKEN` pairs for a
  token have been accepted. A partially written token cannot be read.
- `full` is high at `MAX_TOKENS`; further append traffic is rejected.

### Read contract

- A request carries `read_is_value`, `read_token`, and `read_element`.
- A valid in-range request handshakes on `read_valid/ready` and creates one
  `response_valid/ready/data` response.
- `read_error` marks a valid request whose token is not yet visible or whose
  element is outside the configured dimension. Invalid requests are not
  accepted.
- The one-entry response register permits a new request in the same cycle that
  the previous response is consumed. Response data remains stable under
  backpressure.

`clear` and synchronous reset set the visible length to zero, abandon a partial
token and discard a pending response. They do not clear the physical arrays.
This gives constant-time transaction reuse while preventing stale values from
becoming architecturally visible.

## Verification

```text
make -C hw/common component COMPONENT=EmbeddingLookup BACKEND=verilog
make -C hw/common component COMPONENT=KvTensorBuffer BACKEND=chisel
make -C hw/common run BACKEND=spinal
make -C tests/unit/component_network run \
  NETWORK_FILE=network_embedding.json BACKEND=verilog
make -C tests/unit/component_network run \
  NETWORK_FILE=network_gather.json BACKEND=spinal
```

The shared operator regression covers partial parameter loading, invalid token
IDs, two consecutive lookups, output stalls, token-granular KV visibility,
independent K/V reads, full capacity, clear, reuse, and reset. The Gather
fixture additionally covers two-phase index/data reads and output ordering.
