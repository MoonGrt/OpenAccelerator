// Descriptor dimensions are validated before RTL generation; the executor
// deliberately uses integer loop/address temporaries for all static shapes.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
// Blocking assignments in clocked blocks update local arithmetic temporaries;
// architectural state is written only with nonblocking assignments.
/* verilator lint_off BLKSEQ */
// SystemVerilog-native schema-v2 DAG executor. Activations use a lifetime-
// allocated word arena; parameters use per-tensor implicit stream counters.
module OpenAccelNetwork #(
  parameter integer ACTIVATION_BANKS = 4,
  parameter integer PARAMETER_BANKS = 4
) (
  input  wire               clk,
  input  wire               reset,
  input  wire               enable,
  input  wire               param_valid,
  output wire               param_ready,
  input  wire [15:0]        param_id,
  input  wire signed [31:0] param_data,
  input  wire               input_valid,
  output wire               input_ready,
  input  wire signed [7:0]  input_data,
  output wire               score_valid,
  input  wire               score_ready,
  output wire [15:0]        score_index,
  output wire signed [31:0] score_data,
  output wire               class_valid,
  input  wire               class_ready,
  output wire [15:0]        class_data
);

  import OpenAccelDescriptorPkg::*;
  import OpenAccelOpcodePkg::*;
  // Executor states. Matrix operations use the final five states to drive the
  // reusable MatMulEngine through configuration, loading, execution, and drain.
  localparam S_INPUT = 0, S_DISPATCH = 1, S_MAC = 2, S_COPY = 3, S_POOL = 4, S_REDUCE = 5,
            S_LNSUM = 6, S_LNVAR = 7, S_LNOUT = 8, S_SMAXMAX = 9, S_SMAXSUM = 10, S_SMAXOUT = 11,
            S_SCORE = 12, S_CLASS = 13, S_MM_CFG = 14, S_MM_LOADA = 15, S_MM_LOADB = 16,
            S_MM_START = 17, S_MM_OUTPUT = 18, S_GATHER_INDEX = 19, S_FLUSH = 20;
  localparam integer ARENA_READ_PORTS = 8;
  wire [31:0] arena_read_address [0:ARENA_READ_PORTS - 1];
  wire signed [31:0] arena_read_data [0:ARENA_READ_PORTS - 1];
  wire arena_write_valid_ports [0:0];
  wire arena_write_ready_ports [0:0];
  wire [31:0] arena_write_address_ports [0:0];
  wire signed [31:0] arena_write_data_ports [0:0];
  wire arena_write_conflict;
  reg arena_write_valid;
  reg [31:0] arena_write_address;
  reg signed [31:0] arena_write_data;
  localparam integer PARAMETER_READ_PORTS = 11;
  wire [31:0] parameter_read_address [0:PARAMETER_READ_PORTS - 1];
  wire signed [31:0] parameter_read_data [0:PARAMETER_READ_PORTS - 1];
  wire signed [31:0] parameter_read_storage_data [0:PARAMETER_READ_PORTS - 1];
  wire [1:0] parameter_read_encoding [0:PARAMETER_READ_PORTS - 1];
  integer state, node_index, input_count, output_index, inner_index;
  reg signed [63:0] accumulator, sum_value, mean_value, variance_value;
  reg [31:0] denominator;
  integer in0, in1, outt, in_base, in1_base, out_base, out_elements, in_elements, axis,
      inner_limit, source_index, source2_index, parameter_index, bias_index;
  integer k_limit, channel_index;
  integer mm_batch, mm_m_base, mm_n_base, mm_k_base, mm_load_count, mm_out_count;
  integer mm_batches, mm_total_m, mm_total_n, mm_m_size, mm_n_size, mm_k_size, mm_output_index,
      mm_output_n, mm_a_logical_output, mm_b_logical_output,
      mm_a_logical_inner, mm_b_logical_inner;
  wire parameters_full;
  reg source_in_bounds;
  reg signed [63:0] next_value, transformed, difference, next_variance;
  reg signed [31:0] sample, sample2;
  reg signed [31:0] gather_index_value;
  reg [63:0] exponent_sum;
  reg signed [31:0] row_max;
  wire mm_cfg_valid, mm_cfg_ready, mm_a_valid, mm_a_ready, mm_b_valid, mm_b_ready, mm_start_valid,
      mm_start_ready, mm_c_valid;
  wire signed [7:0] mm_a_data;
  wire signed [OA_MATRIX_WEIGHT_WIDTH-1:0] mm_b_data;
  wire signed [31:0] mm_b_storage_data;
  wire signed [31:0] mm_c_data;
  wire mm_c_ready;
  wire signed [31:0] normalization_sample;
  wire signed [63:0] normalization_sum_next;
  wire signed [63:0] normalization_variance_next;
  wire signed [63:0] normalization_result;
  wire signed [31:0] softmax_sample;
  wire               softmax_enabled;
  wire        [7:0]  softmax_difference;
  wire signed [31:0] softmax_maximum_next;
  wire        [63:0] softmax_sum_next;
  wire signed [31:0] softmax_probability;
  wire signed [31:0] copy_sample;
  wire signed [31:0] copy_sample2;
  wire        [7:0]  activation_lut_index;
  wire signed [7:0]  activation_lut_data;
  wire signed [63:0] activation_result;
  wire        [5:0]  tensor_shift;
  wire signed [63:0] tensor_result;
  wire signed [31:0] pool_sample;
  wire signed [63:0] pool_next;
  wire signed [63:0] pool_result;
  wire signed [31:0] reduction_sample;
  wire signed [63:0] reduction_next;
  wire signed [63:0] reduction_result;
  wire signed [31:0] convolution_sample;
  wire dispatch_linear, dispatch_matrix, dispatch_convolution, dispatch_pooling;
  wire dispatch_reduction, dispatch_normalization, dispatch_softmax, dispatch_zero_copy;
  wire [31:0] decoded_coordinate_0, decoded_coordinate_1;
  wire [31:0] decoded_coordinate_2, decoded_coordinate_3;
  wire [31:0] spatial_input_offset, spatial_weight_offset;
  wire [31:0] spatial_output_channel, spatial_reduction_length;
  wire spatial_in_bounds;
  wire [31:0] reduction_input_offset, reduction_address_length;
  wire [31:0] transform_input1_id, transform_source_offset;
  wire transform_use_secondary, transform_source_in_bounds;
  wire [31:0] broadcast_input0_offset, broadcast_input1_offset;
  wire [31:0] mm_a_input_offset, mm_b_input_offset, mm_b_weight_offset;
  wire [31:0] mm_a_address, mm_b_address;
  wire [31:0] _unused_mm_a_batch, _unused_mm_a_row, _unused_mm_a_column;
  wire [31:0] _unused_mm_a_reduction, _unused_mm_a_input1, _unused_mm_a_weight;
  wire [31:0] _unused_mm_a_bias, _unused_mm_b_batch, _unused_mm_b_row;
  wire [31:0] _unused_mm_b_column, _unused_mm_b_reduction, _unused_mm_b_input0;
  wire [31:0] _unused_mm_b_bias;
  wire execution_output_last, execution_inner_last, execution_row_last;
  wire [31:0] execution_next_output, execution_next_inner;
  wire argmax_input_ready;
  wire argmax_output_valid;
  wire [15:0] argmax_output_index;
  wire signed [63:0] convolution_next;
  wire signed [7:0] rotary_even;
  wire signed [7:0] rotary_odd;
  wire signed [7:0] rotary_result;
  wire embedding_token_error;
  wire signed [63:0] embedding_result;
  wire [31:0] gather_index_offset;
  wire [31:0] gather_source_offset;
  wire gather_index_error;
  wire signed [63:0] gather_result;
  wire [31:0] requant_output_index;
  wire [31:0] requant_channel_index;
  wire signed [63:0] requant_source;
  wire signed [7:0] per_channel_requantized;

  assign arena_write_valid_ports[0] = arena_write_valid;
  assign arena_write_address_ports[0] = arena_write_address;
  assign arena_write_data_ports[0] = arena_write_data;

  TensorArena #(
      .ELEMENTS(OA_ARENA_WORDS),
      .READ_PORTS(ARENA_READ_PORTS),
      .WRITE_PORTS(1),
      .BANKS(ACTIVATION_BANKS)
  ) tensor_arena (
      .clk(clk),
      .read_address(arena_read_address),
      .read_data(arena_read_data),
      .write_valid(arena_write_valid_ports),
      .write_ready(arena_write_ready_ports),
      .write_address(arena_write_address_ports),
      .write_data(arena_write_data_ports),
      .write_conflict(arena_write_conflict)
  );

  always @(posedge clk) begin
    if (!reset && arena_write_valid_ports[0]) begin
      assert (arena_write_ready_ports[0])
        else $error("generic network issued an unaccepted TensorArena write");
      assert (!arena_write_conflict)
        else $error("single-port generic network reported a TensorArena conflict");
    end
  end

  ParameterStore #(
      .READ_PORTS(PARAMETER_READ_PORTS),
      .BANKS(PARAMETER_BANKS),
      .PARAM_COUNT(OA_PARAM_COUNT),
      .PARAM_ELEMENTS(OA_PARAM_ELEMENTS),
      .PARAM_BASE(OA_P_BASE),
      .PARAM_SIZE(OA_P_COUNT),
      .PARAM_STORAGE_BASE(OA_P_STORAGE_BASE),
      .PARAM_WORD_COUNT(OA_P_WORD_COUNT),
      .PARAM_WIDTH(OA_P_WIDTH),
      .PARAM_SIGNED(OA_P_SIGNED),
      .PARAM_ENCODING(OA_P_ENCODING)
  ) parameter_store (
      .clk(clk),
      .reset(reset),
      .accept_enable(state == S_INPUT && input_count == 0),
      .param_valid(param_valid),
      .param_ready(param_ready),
      .param_id(param_id),
      .param_data(param_data),
      .full(parameters_full),
      .read_address(parameter_read_address),
      .read_data(parameter_read_data),
      .read_storage_data(parameter_read_storage_data),
      .read_encoding(parameter_read_encoding)
  );

  NetworkDispatcher network_dispatcher (
      .opcode(OA_OP[node_index]),
      .linear(dispatch_linear),
      .matrix(dispatch_matrix),
      .convolution(dispatch_convolution),
      .pooling(dispatch_pooling),
      .reduction(dispatch_reduction),
      .normalization(dispatch_normalization),
      .softmax(dispatch_softmax),
      .zero_copy(dispatch_zero_copy)
  );

  ExecutionCounter execution_counter (
      .output_index(output_index),
      .inner_index(inner_index),
      .output_limit(state == S_SCORE ? OA_SCORE_COUNT : out_elements),
      .inner_limit(inner_limit),
      .row_length(inner_limit),
      .output_last(execution_output_last),
      .inner_last(execution_inner_last),
      .row_last(execution_row_last),
      .next_output(execution_next_output),
      .next_inner(execution_next_inner)
  );

  TensorCoordinateDecoder output_coordinate_decoder (
      .rank(OA_T_RANK[OA_OUT[node_index]][2:0]),
      .dimension_1(OA_T_D1[OA_OUT[node_index]]),
      .dimension_2(OA_T_D2[OA_OUT[node_index]]),
      .dimension_3(OA_T_D3[OA_OUT[node_index]]),
      .linear_index(output_index),
      .coordinate_0(decoded_coordinate_0),
      .coordinate_1(decoded_coordinate_1),
      .coordinate_2(decoded_coordinate_2),
      .coordinate_3(decoded_coordinate_3)
  );

  SpatialWindowAddressGenerator spatial_window_address_generator (
      .convolution(dispatch_convolution),
      .input_channels(OA_T_D0[OA_IN0[node_index]]),
      .input_rows(OA_T_D1[OA_IN0[node_index]]),
      .input_columns(OA_T_D2[OA_IN0[node_index]]),
      .output_channels(OA_T_D0[OA_OUT[node_index]]),
      .output_rows(OA_T_D1[OA_OUT[node_index]]),
      .output_columns(OA_T_D2[OA_OUT[node_index]]),
      .kernel_rows(OA_KH[node_index]),
      .kernel_columns(OA_KW[node_index]),
      .stride_rows(OA_SH[node_index]),
      .stride_columns(OA_SW[node_index]),
      .dilation_rows(OA_DH[node_index]),
      .dilation_columns(OA_DW[node_index]),
      .padding_rows(OA_PH[node_index]),
      .padding_columns(OA_PW[node_index]),
      .groups(OA_GROUPS[node_index]),
      .output_index(output_index),
      .inner_index(inner_index),
      .input_offset(spatial_input_offset),
      .weight_offset(spatial_weight_offset),
      .output_channel(spatial_output_channel),
      .reduction_length(spatial_reduction_length),
      .in_bounds(spatial_in_bounds)
  );

  ReductionAddressGenerator reduction_address_generator (
      .global_average(OA_OP[node_index] == OP_GLOBAL_AVG),
      .input_rank(OA_T_RANK[OA_IN0[node_index]][2:0]),
      .dimension_0(OA_T_D0[OA_IN0[node_index]]),
      .dimension_1(OA_T_D1[OA_IN0[node_index]]),
      .dimension_2(OA_T_D2[OA_IN0[node_index]]),
      .dimension_3(OA_T_D3[OA_IN0[node_index]]),
      .axis(OA_AXIS[node_index][1:0]),
      .output_coordinate_0(decoded_coordinate_0),
      .output_coordinate_1(decoded_coordinate_1),
      .output_coordinate_2(decoded_coordinate_2),
      .output_coordinate_3(decoded_coordinate_3),
      .output_index(output_index),
      .inner_index(inner_index),
      .reduction_length(reduction_address_length),
      .input_offset(reduction_input_offset)
  );

  // Layout-only nodes share one rank-aware address generator. A safe tensor
  // ID is used for unary nodes whose second input descriptor is -1.
  assign transform_input1_id = OA_IN1[node_index] >= 0 ? OA_IN1[node_index] : 0;
  TensorTransformAddressGenerator tensor_transform_address_generator (
      .opcode(OA_OP[node_index]),
      .input0_rank(OA_T_RANK[OA_IN0[node_index]][2:0]),
      .input0_dimension_0(OA_T_D0[OA_IN0[node_index]]),
      .input0_dimension_1(OA_T_D1[OA_IN0[node_index]]),
      .input0_dimension_2(OA_T_D2[OA_IN0[node_index]]),
      .input0_dimension_3(OA_T_D3[OA_IN0[node_index]]),
      .input1_rank(OA_T_RANK[transform_input1_id][2:0]),
      .input1_dimension_0(OA_T_D0[transform_input1_id]),
      .input1_dimension_1(OA_T_D1[transform_input1_id]),
      .input1_dimension_2(OA_T_D2[transform_input1_id]),
      .input1_dimension_3(OA_T_D3[transform_input1_id]),
      .output_rank(OA_T_RANK[OA_OUT[node_index]][2:0]),
      .output_coordinate_0(decoded_coordinate_0),
      .output_coordinate_1(decoded_coordinate_1),
      .output_coordinate_2(decoded_coordinate_2),
      .output_coordinate_3(decoded_coordinate_3),
      .output_index(output_index),
      .axis(OA_AXIS[node_index][1:0]),
      .permutation_0(OA_PERM0[node_index][1:0]),
      .permutation_1(OA_PERM1[node_index][1:0]),
      .permutation_2(OA_PERM2[node_index][1:0]),
      .permutation_3(OA_PERM3[node_index][1:0]),
      .start_0(OA_START0[node_index]),
      .start_1(OA_START1[node_index]),
      .start_2(OA_START2[node_index]),
      .start_3(OA_START3[node_index]),
      .step_0(OA_STEP0[node_index]),
      .step_1(OA_STEP1[node_index]),
      .step_2(OA_STEP2[node_index]),
      .step_3(OA_STEP3[node_index]),
      .padding_top(OA_PAD0[node_index]),
      .padding_left(OA_PAD2[node_index]),
      .scale_rows(OA_SCALE_H[node_index]),
      .scale_columns(OA_SCALE_W[node_index]),
      .source_offset(transform_source_offset),
      .use_secondary(transform_use_secondary),
      .source_in_bounds(transform_source_in_bounds)
  );

  BroadcastAddressGenerator broadcast_address_generator (
      .input0_rank(OA_T_RANK[OA_IN0[node_index]][2:0]),
      .input0_dimension_0(OA_T_D0[OA_IN0[node_index]]),
      .input0_dimension_1(OA_T_D1[OA_IN0[node_index]]),
      .input0_dimension_2(OA_T_D2[OA_IN0[node_index]]),
      .input0_dimension_3(OA_T_D3[OA_IN0[node_index]]),
      .input1_rank(OA_T_RANK[transform_input1_id][2:0]),
      .input1_dimension_0(OA_T_D0[transform_input1_id]),
      .input1_dimension_1(OA_T_D1[transform_input1_id]),
      .input1_dimension_2(OA_T_D2[transform_input1_id]),
      .input1_dimension_3(OA_T_D3[transform_input1_id]),
      .output_rank(OA_T_RANK[OA_OUT[node_index]][2:0]),
      .output_coordinate_0(decoded_coordinate_0),
      .output_coordinate_1(decoded_coordinate_1),
      .output_coordinate_2(decoded_coordinate_2),
      .output_coordinate_3(decoded_coordinate_3),
      .input0_offset(broadcast_input0_offset),
      .input1_offset(broadcast_input1_offset)
  );

  // The two load streams traverse a tile in different orders. Independent
  // generators decode their synthetic logical output coordinates into the
  // same Linear/MatMul row-major address contract used by the Scala backends.
  MatrixAddressGenerator matrix_a_address_generator (
      .linear(OA_OP[node_index] == OP_LINEAR),
      .input0_rank(OA_T_RANK[OA_IN0[node_index]][2:0]),
      .input0_dimension_0(OA_T_D0[OA_IN0[node_index]]),
      .input0_dimension_1(OA_T_D1[OA_IN0[node_index]]),
      .input0_dimension_2(OA_T_D2[OA_IN0[node_index]]),
      .input0_dimension_3(OA_T_D3[OA_IN0[node_index]]),
      .input1_dimension_0(OA_T_D0[transform_input1_id]),
      .input1_dimension_1(OA_T_D1[transform_input1_id]),
      .input1_dimension_2(OA_T_D2[transform_input1_id]),
      .input1_dimension_3(OA_T_D3[transform_input1_id]),
      .output_rank(OA_T_RANK[OA_OUT[node_index]][2:0]),
      .output_dimension_0(OA_T_D0[OA_OUT[node_index]]),
      .output_dimension_1(OA_T_D1[OA_OUT[node_index]]),
      .output_dimension_2(OA_T_D2[OA_OUT[node_index]]),
      .output_dimension_3(OA_T_D3[OA_OUT[node_index]]),
      .transpose_a(OA_TRANSPOSE_A[node_index]),
      .transpose_b(OA_TRANSPOSE_B[node_index]),
      .output_features(OA_OUT_FEATURES[node_index]),
      .output_index(mm_a_logical_output),
      .inner_index(mm_a_logical_inner),
      .batch_index(_unused_mm_a_batch),
      .row_index(_unused_mm_a_row),
      .column_index(_unused_mm_a_column),
      .reduction_length(_unused_mm_a_reduction),
      .input0_offset(mm_a_input_offset),
      .input1_offset(_unused_mm_a_input1),
      .weight_offset(_unused_mm_a_weight),
      .bias_offset(_unused_mm_a_bias)
  );

  MatrixAddressGenerator matrix_b_address_generator (
      .linear(OA_OP[node_index] == OP_LINEAR),
      .input0_rank(OA_T_RANK[OA_IN0[node_index]][2:0]),
      .input0_dimension_0(OA_T_D0[OA_IN0[node_index]]),
      .input0_dimension_1(OA_T_D1[OA_IN0[node_index]]),
      .input0_dimension_2(OA_T_D2[OA_IN0[node_index]]),
      .input0_dimension_3(OA_T_D3[OA_IN0[node_index]]),
      .input1_dimension_0(OA_T_D0[transform_input1_id]),
      .input1_dimension_1(OA_T_D1[transform_input1_id]),
      .input1_dimension_2(OA_T_D2[transform_input1_id]),
      .input1_dimension_3(OA_T_D3[transform_input1_id]),
      .output_rank(OA_T_RANK[OA_OUT[node_index]][2:0]),
      .output_dimension_0(OA_T_D0[OA_OUT[node_index]]),
      .output_dimension_1(OA_T_D1[OA_OUT[node_index]]),
      .output_dimension_2(OA_T_D2[OA_OUT[node_index]]),
      .output_dimension_3(OA_T_D3[OA_OUT[node_index]]),
      .transpose_a(OA_TRANSPOSE_A[node_index]),
      .transpose_b(OA_TRANSPOSE_B[node_index]),
      .output_features(OA_OUT_FEATURES[node_index]),
      .output_index(mm_b_logical_output),
      .inner_index(mm_b_logical_inner),
      .batch_index(_unused_mm_b_batch),
      .row_index(_unused_mm_b_row),
      .column_index(_unused_mm_b_column),
      .reduction_length(_unused_mm_b_reduction),
      .input0_offset(_unused_mm_b_input0),
      .input1_offset(mm_b_input_offset),
      .weight_offset(mm_b_weight_offset),
      .bias_offset(_unused_mm_b_bias)
  );
  assign mm_a_address = in_base + mm_a_input_offset;
  assign mm_b_address = OA_OP[node_index] == OP_LINEAR
      ? OA_WEIGHT[node_index] + mm_b_weight_offset
      : in1_base + mm_b_input_offset;

  // Fixed read-port roles keep parameter traffic explicit and prevent the
  // whole parameter array from becoming a flattened module interface.
  assign parameter_read_address[0] = state == S_MM_LOADB && OA_OP[node_index] == OP_LINEAR
      ? OA_WEIGHT[node_index] + (mm_n_base + mm_load_count % mm_n_size) * k_limit +
        mm_k_base + mm_load_count / mm_n_size
      : parameter_index;
  assign parameter_read_address[1] = state == S_MM_OUTPUT && OA_OP[node_index] == OP_LINEAR
      ? OA_BIAS[node_index] + mm_output_n : bias_index;
  assign parameter_read_address[2] = OA_RQ_SHIFT[node_index] >= 0
      ? OA_RQ_SHIFT[node_index]
      : (OA_RQ_CHANNEL_SHIFT[node_index] >= 0
          ? OA_RQ_CHANNEL_SHIFT[node_index] + requant_channel_index : 0);
  assign parameter_read_address[3] = OA_MULTIPLIER[node_index] >= 0
      ? OA_MULTIPLIER[node_index] + channel_index : 0;
  assign parameter_read_address[4] = OA_BIAS[node_index] >= 0
      ? OA_BIAS[node_index] + channel_index : 0;
  assign parameter_read_address[5] = OA_SHIFT[node_index] >= 0
      ? OA_SHIFT[node_index] + channel_index : 0;
  assign parameter_read_address[6] = OA_GAMMA[node_index] >= 0
      ? OA_GAMMA[node_index] + output_index % inner_limit
      : (OA_OP[node_index] == OP_ROPE && OA_COSINE[node_index] >= 0
          ? OA_COSINE[node_index] + (output_index % inner_limit) / 2 : 0);
  assign parameter_read_address[7] = OA_BETA[node_index] >= 0
      ? OA_BETA[node_index] + output_index % inner_limit
      : (OA_OP[node_index] == OP_ROPE && OA_SINE[node_index] >= 0
          ? OA_SINE[node_index] + (output_index % inner_limit) / 2 : 0);
  assign parameter_read_address[8] = OA_VALUE[node_index] >= 0
      ? OA_VALUE[node_index] + output_index : 0;
  assign parameter_read_address[9] = OA_OP[node_index] == OP_EMBEDDING
      ? OA_WEIGHT[node_index] + arena_read_data[0][7:0] * OA_EMBEDDING_DIM[node_index] +
        output_index % OA_EMBEDDING_DIM[node_index]
      : 0;
  assign parameter_read_address[10] = OA_RQ_CHANNEL_MULT[node_index] >= 0
      ? OA_RQ_CHANNEL_MULT[node_index] + requant_channel_index : 0;

  assign requant_output_index = state == S_MM_OUTPUT ? mm_output_index : output_index;
  assign requant_channel_index = OA_RQ_CHANNELS[node_index] > 0
      ? (requant_output_index / OA_RQ_INNER[node_index]) % OA_RQ_CHANNELS[node_index]
      : 0;
  assign requant_source = state == S_MM_OUTPUT
      ? $signed(mm_c_data) +
          (mm_k_base == 0
              ? (OA_OP[node_index] == OP_LINEAR ? parameter_read_data[1] : 0)
              : arena_read_data[7])
      : (state == S_MAC ? convolution_next : {{32{copy_sample[31]}}, copy_sample});

  PerChannelRequantize #(.DATA_WIDTH(8), .ACC_WIDTH(64)) per_channel_requantize (
      .value(requant_source), .multiplier(parameter_read_data[10]),
      .shift(parameter_read_data[2][5:0]), .result(per_channel_requantized)
  );

  assign normalization_sample =
      state == S_LNSUM || state == S_LNVAR
          ? arena_read_data[2]
          : (state == S_LNOUT ? arena_read_data[2] : arena_read_data[0]);

  NormalizationNode normalization_node (
      .opcode(OA_OP[node_index][7:0]),
      .sample(normalization_sample),
      .accumulator(state == S_LNSUM ? sum_value : variance_value),
      .mean(mean_value),
      .denominator(denominator),
      .multiplier(OA_MULTIPLIER[node_index] >= 0 ? parameter_read_data[3] : 32'sd0),
      .bias(OA_BIAS[node_index] >= 0 ? parameter_read_data[4] : 32'sd0),
      .shift(OA_SHIFT[node_index] >= 0 ? parameter_read_data[5][5:0] : 6'd0),
      .gamma(OA_GAMMA[node_index] >= 0 ? parameter_read_data[6] : 32'sd0),
      .beta(OA_BETA[node_index] >= 0 ? parameter_read_data[7] : 32'sd0),
      .sum_next(normalization_sum_next),
      .variance_next(normalization_variance_next),
      .result(normalization_result)
  );

  assign softmax_sample = arena_read_data[3];
  assign softmax_enabled = OA_OP[node_index] == OP_MASKED_SOFTMAX
      ? arena_read_data[1] != 0 : 1'b1;
  assign softmax_difference = row_max - softmax_sample > 255
      ? 8'd255 : row_max - softmax_sample;

  SoftmaxNode softmax_node (
      .sample(softmax_sample),
      .row_maximum(row_max),
      .first(inner_index == 0),
      .enabled(softmax_enabled),
      .exponential(OA_SOFTMAX[softmax_difference]),
      .exponential_sum(exponent_sum),
      .maximum_next(softmax_maximum_next),
      .sum_next(softmax_sum_next),
      .probability(softmax_probability)
  );

  // Layout/address generation stays in the scheduler. The reusable nodes own
  // the bit-exact activation and elementwise arithmetic applied to that data.
  assign copy_sample = OA_OP[node_index] == OP_PAD2D && !source_in_bounds
      ? OA_CONSTANT[node_index] : arena_read_data[0];
  assign copy_sample2 = arena_read_data[1];
  assign activation_lut_index = copy_sample[7:0] + 8'd128;
  assign activation_lut_data = OA_OP[node_index] == OP_GELU
      ? OA_GELU[activation_lut_index]
      : (OA_OP[node_index] == OP_SIGMOID
          ? OA_SIGMOID[activation_lut_index]
          : (OA_OP[node_index] == OP_TANH
              ? OA_TANH[activation_lut_index]
              : OA_SILU[activation_lut_index]));

  ActivationNode activation_node (
      .opcode(OA_OP[node_index][7:0]),
      .value(copy_sample),
      .activation_parameter(OA_PARAMETER[node_index]),
      .lut_data(activation_lut_data),
      .result(activation_result)
  );

  assign tensor_shift = OA_RQ_SHIFT[node_index] >= 0 ? parameter_read_data[2][5:0] : 6'd0;

  TensorNode tensor_node (
      .opcode(OA_OP[node_index][7:0]),
      .input0(copy_sample),
      .input1(copy_sample2),
      .multiplier(OA_RQ_MULT[node_index]),
      .right_shift(OA_RQ_RIGHT[node_index][5:0]),
      .divisor(OA_RQ_DIV[node_index]),
      .shift(tensor_shift),
      .has_shift(OA_RQ_SHIFT[node_index] >= 0),
      .result(tensor_result)
  );

  RotaryNode rotary_node (
      .input_even(output_index[0] ? copy_sample2[7:0] : copy_sample[7:0]),
      .input_odd(output_index[0] ? copy_sample[7:0] : copy_sample2[7:0]),
      .input_cos(parameter_read_data[6][15:0]),
      .input_sin(parameter_read_data[7][15:0]),
      .output_even(rotary_even),
      .output_odd(rotary_odd)
  );
  assign rotary_result = output_index[0] ? rotary_odd : rotary_even;

  EmbeddingNode embedding_node (
      .token_id(copy_sample[7:0]),
      .vocabulary_size(OA_VOCAB_SIZE[node_index][15:0]),
      .table_value(parameter_read_data[9]),
      .token_error(embedding_token_error),
      .result(embedding_result)
  );

  GatherNode gather_node (
      .output_index(output_index),
      .index_count(OA_GATHER_INDEX_COUNT[node_index]),
      .axis_dimension(OA_GATHER_AXIS_DIM[node_index]),
      .inner_size(OA_GATHER_INNER[node_index]),
      .index_value(gather_index_value),
      .source_value(arena_read_data[0]),
      .index_offset(gather_index_offset),
      .source_offset(gather_source_offset),
      .index_error(gather_index_error),
      .result(gather_result)
  );

  assign pool_sample = source_in_bounds
      ? arena_read_data[0]
      : (OA_OP[node_index] == OP_AVG_POOL ? 32'sd0 : -32'sd128);

  PoolNode pool_node (
      .opcode(OA_OP[node_index][7:0]),
      .sample(pool_sample),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .divisor(inner_limit),
      .next_value(pool_next),
      .result(pool_result)
  );

  assign reduction_sample = arena_read_data[0];

  ReductionNode reduction_node (
      .opcode(OA_OP[node_index][7:0]),
      .sample(reduction_sample),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .divisor(inner_limit),
      .next_value(reduction_next),
      .result(reduction_result)
  );

  assign convolution_sample = source_in_bounds ? arena_read_data[0] : 32'sd0;

  ConvNode convolution_node (
      .sample(convolution_sample),
      .weight(parameter_read_data[0]),
      .bias(parameter_read_data[1]),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .sample_valid(source_in_bounds),
      .next_value(convolution_next)
  );

  function automatic signed [63:0] round_div(
    input signed [63:0] value,
    input signed [63:0] divisor
  );
    reg signed [63:0] magnitude;
    begin
      magnitude = value < 0 ? -value : value;
      round_div = value < 0
          ? -((magnitude + divisor / 2) / divisor)
          : ((magnitude + divisor / 2) / divisor);
    end
  endfunction

  function automatic signed [31:0] sat8(input signed [63:0] value);
    begin
      sat8 = value > 127 ? 127 : (value < -128 ? -128 : value);
    end
  endfunction

  function automatic [31:0] isqrt(input [63:0] value);
    integer bit_number;
    reg [31:0] root;
    reg [31:0] trial;
    begin
      root = 0;
      for (bit_number = 31; bit_number >= 0; bit_number = bit_number - 1) begin
        trial = root | (32'd1 << bit_number);
        if (trial * trial <= value)
          root = trial;
      end
      isqrt = root;
    end
  endfunction

  task automatic finish_node;
    begin
      output_index <= 0;
      inner_index <= 0;
      accumulator <= 0;
      sum_value <= 0;
      if (node_index == OA_NODE_COUNT - 1) begin
        state <= S_FLUSH;
      end else begin
        node_index <= node_index + 1;
        state <= S_DISPATCH;
      end
    end
  endtask

  ArgMax #(
      .DATA_WIDTH(32),
      .ELEMENTS(OA_SCORE_COUNT),
      .INDEX_WIDTH(16)
  ) u_argmax (
      .clk(clk),
      .reset(reset),
      .input_valid(score_valid && score_ready),
      .input_ready(argmax_input_ready),
      .input_data(score_data),
      .output_valid(argmax_output_valid),
      .output_ready(class_valid && class_ready),
      .output_index(argmax_output_index)
  );

  MatMulEngine #(
      .ROWS(OA_ARRAY_M),
      .COLS(OA_ARRAY_N),
      .MAX_K(OA_ARRAY_MAX_K),
      .WEIGHT_WIDTH(OA_MATRIX_WEIGHT_WIDTH),
      .SPARSE_2_OF_4(OA_MATRIX_SPARSE_2_OF_4)
  ) matrix_engine (
      .clk(clk),
      .reset(reset),
      .cfg_valid(mm_cfg_valid),
      .cfg_ready(mm_cfg_ready),
      .cfg_m(mm_m_size[3:0]),
      .cfg_n(mm_n_size[3:0]),
      .cfg_k(mm_k_size[6:0]),
      .a_valid(mm_a_valid),
      .a_ready(mm_a_ready),
      .a_data(mm_a_data),
      .b_valid(mm_b_valid),
      .b_ready(mm_b_ready),
      .b_data(mm_b_data),
      .b_storage_data(mm_b_storage_data),
      .start_valid(mm_start_valid),
      .start_ready(mm_start_ready),
      .c_valid(mm_c_valid),
      .c_ready(mm_c_ready),
      .c_data(mm_c_data)
  );

  // MatMulEngine stream control and operand addressing.
  assign mm_cfg_valid = state == S_MM_CFG;
  assign mm_a_valid = state == S_MM_LOADA;
  assign mm_b_valid = state == S_MM_LOADB;
  assign mm_start_valid = state == S_MM_START;
  assign mm_c_ready = state == S_MM_OUTPUT;
  assign mm_a_data = $signed(arena_read_data[4][7:0]);
  assign mm_b_data =
      OA_OP[node_index] == OP_LINEAR
          ? $signed(parameter_read_data[0][OA_MATRIX_WEIGHT_WIDTH-1:0])
          : $signed(arena_read_data[5][OA_MATRIX_WEIGHT_WIDTH-1:0]);
  assign mm_b_storage_data = OA_OP[node_index] == OP_LINEAR
      ? parameter_read_storage_data[0] : 32'sd0;

  // Decode the current IR node into tensor offsets, loop limits, and source
  // addresses. Defaults prevent inferred latches for inactive node types.
  always @(*) begin
    // Safe defaults for all node families.
    in0 = 0;
    in1 = 0;
    outt = 0;
    in_base = 0;
    in1_base = 0;
    out_base = 0;
    out_elements = 1;
    in_elements = 1;
    inner_limit = 1;
    source_index = 0;
    source2_index = 0;
    parameter_index = 0;
    bias_index = 0;
    source_in_bounds = 1;
    k_limit = 1;
    channel_index = 0;
    axis = 0;

    // Matrix-engine defaults describe a single 1x1x1 tile.
    mm_batches = 1;
    mm_total_m = 1;
    mm_total_n = 1;
    mm_m_size = 1;
    mm_n_size = 1;
    mm_k_size = 1;
    mm_output_index = 0;
    mm_output_n = 0;
    mm_a_logical_output = 0;
    mm_b_logical_output = 0;
    mm_a_logical_inner = 0;
    mm_b_logical_inner = 0;

    if (node_index < OA_NODE_COUNT) begin
      in0 = OA_IN0[node_index];
      in1 = OA_IN1[node_index];
      outt = OA_OUT[node_index];
      in_base = OA_T_OFF[in0];
      if (in1 >= 0)
        in1_base = OA_T_OFF[in1];
      out_base = OA_T_OFF[outt];
      out_elements = OA_T_E[outt];
      in_elements = OA_T_E[in0];

      // Weighted operators.
      if (OA_OP[node_index] == OP_LINEAR) begin
        k_limit = OA_T_D0[in0];
        if (OA_T_RANK[in0] > 1)
          k_limit = OA_T_RANK[in0] == 2
              ? OA_T_D1[in0]
              : (OA_T_RANK[in0] == 3 ? OA_T_D2[in0] : OA_T_D3[in0]);
      end else if (OA_OP[node_index] == OP_CONV || OA_OP[node_index] == OP_DEPTH ||
                   OA_OP[node_index] == OP_POINT) begin
        inner_limit = spatial_reduction_length;
        source_in_bounds = spatial_in_bounds;
        source_index = in_base + spatial_input_offset;
        parameter_index = OA_WEIGHT[node_index] + spatial_weight_offset;
        bias_index = OA_BIAS[node_index] + spatial_output_channel;
      end else if (OA_OP[node_index] == OP_MATMUL) begin
        k_limit = OA_T_RANK[outt] == 3
            ? (OA_TRANSPOSE_A[node_index] ? OA_T_D1[in0] : OA_T_D2[in0])
            : (OA_TRANSPOSE_A[node_index] ? OA_T_D0[in0] : OA_T_D1[in0]);

      // Pooling and reduction operators.
      end else if (OA_OP[node_index] == OP_MAX_POOL || OA_OP[node_index] == OP_AVG_POOL) begin
        inner_limit = spatial_reduction_length;
        source_in_bounds = spatial_in_bounds;
        source_index = in_base + spatial_input_offset;
      end else if (OA_OP[node_index] == OP_GLOBAL_AVG) begin
        inner_limit = reduction_address_length;
        source_index = in_base + reduction_input_offset;
      end else if (OA_OP[node_index] == OP_REDUCE_MEAN || OA_OP[node_index] == OP_REDUCE_SUM ||
                   OA_OP[node_index] == OP_REDUCE_MAX) begin
        axis = OA_AXIS[node_index];
        inner_limit = reduction_address_length;
        source_index = in_base + reduction_input_offset;

      // Elementwise and layout-only operators.
      end else begin
        source_index = in_base + output_index;
        if (in1 >= 0)
          source2_index = in1_base + output_index;
        if (OA_OP[node_index] == OP_ADD || OA_OP[node_index] == OP_TENSOR_MUL ||
            OA_OP[node_index] == OP_TENSOR_MAX || OA_OP[node_index] == OP_TENSOR_MIN) begin
          source_index = in_base + broadcast_input0_offset;
          source2_index = in1_base + broadcast_input1_offset;
        end
        if (OA_OP[node_index] == OP_LAYER_NORM || OA_OP[node_index] == OP_AFFINE_LAYER_NORM ||
            OA_OP[node_index] == OP_RMS_NORM || OA_OP[node_index] == OP_SOFTMAX ||
            OA_OP[node_index] == OP_MASKED_SOFTMAX)
          inner_limit = OA_T_RANK[in0] == 1
              ? OA_T_D0[in0]
              : (OA_T_RANK[in0] == 2
                     ? OA_T_D1[in0]
                     : (OA_T_RANK[in0] == 3 ? OA_T_D2[in0] : OA_T_D3[in0]));

        if (OA_OP[node_index] == OP_MASKED_SOFTMAX)
          source2_index = in1_base + (state == S_SMAXOUT
              ? output_index
              : (output_index / inner_limit) * inner_limit + inner_index);

        if (OA_OP[node_index] == OP_ROPE) begin
          inner_limit = OA_T_RANK[in0] == 1
              ? OA_T_D0[in0]
              : (OA_T_RANK[in0] == 2
                     ? OA_T_D1[in0]
                     : (OA_T_RANK[in0] == 3 ? OA_T_D2[in0] : OA_T_D3[in0]));
          source2_index = in_base + (output_index ^ 1);
        end

        if (OA_OP[node_index] == OP_EMBEDDING)
          source_index = in_base + output_index / OA_EMBEDDING_DIM[node_index];

        if (OA_OP[node_index] == OP_GATHER) begin
          source2_index = in1_base + gather_index_offset;
          source_index = in_base + gather_source_offset;
        end

        if (OA_OP[node_index] == OP_PERMUTE || OA_OP[node_index] == OP_CONCAT ||
            OA_OP[node_index] == OP_PAD2D || OA_OP[node_index] == OP_SLICE ||
            OA_OP[node_index] == OP_RESIZE) begin
          source_index = (transform_use_secondary ? in1_base : in_base) +
                         transform_source_offset;
          source_in_bounds = transform_source_in_bounds;
        end else if (OA_OP[node_index] == OP_BATCH_NORM) begin
          channel_index = output_index / (OA_T_D1[outt] * OA_T_D2[outt]);
          parameter_index = OA_MULTIPLIER[node_index] + channel_index;
          bias_index = OA_BIAS[node_index] + channel_index;
        end
      end

      // Matrix operators are tiled onto the physical MatMulEngine dimensions.
      if (OA_OP[node_index] == OP_LINEAR) begin
        mm_total_m = in_elements / k_limit;
        mm_total_n = OA_OUT_FEATURES[node_index];
      end else if (OA_OP[node_index] == OP_MATMUL) begin
        mm_batches = OA_T_RANK[outt] == 3 ? OA_T_D0[outt] : 1;
        mm_total_m = OA_T_RANK[outt] == 3 ? OA_T_D1[outt] : OA_T_D0[outt];
        mm_total_n = OA_T_RANK[outt] == 3 ? OA_T_D2[outt] : OA_T_D1[outt];
      end
      mm_m_size = (mm_total_m - mm_m_base) < OA_ARRAY_M
          ? (mm_total_m - mm_m_base)
          : OA_ARRAY_M;
      mm_n_size = (mm_total_n - mm_n_base) < OA_ARRAY_N
          ? (mm_total_n - mm_n_base)
          : OA_ARRAY_N;
      mm_k_size = (k_limit - mm_k_base) <
              (OA_MATRIX_SPARSE_2_OF_4 ? (OA_ARRAY_MAX_K / 4) * 4 : OA_ARRAY_MAX_K)
          ? (k_limit - mm_k_base)
          : (OA_MATRIX_SPARSE_2_OF_4 ? (OA_ARRAY_MAX_K / 4) * 4 : OA_ARRAY_MAX_K);
      mm_output_n = mm_n_base + mm_out_count % mm_n_size;
      mm_output_index =
          (mm_batch * mm_total_m + mm_m_base + mm_out_count / mm_n_size) * mm_total_n +
          mm_output_n;
      mm_a_logical_output = OA_OP[node_index] == OP_LINEAR
          ? (mm_m_base + mm_load_count / mm_k_size) * mm_total_n
          : (OA_T_RANK[outt] == 3
              ? (mm_batch * mm_total_m + mm_m_base + mm_load_count / mm_k_size) *
                mm_total_n
              : (mm_m_base + mm_load_count / mm_k_size) * mm_total_n);
      mm_b_logical_output = OA_OP[node_index] == OP_LINEAR
          ? mm_n_base + mm_load_count % mm_n_size
          : (OA_T_RANK[outt] == 3
              ? mm_batch * mm_total_m * mm_total_n + mm_n_base +
                mm_load_count % mm_n_size
              : mm_n_base + mm_load_count % mm_n_size);
      mm_a_logical_inner = mm_k_base + mm_load_count % mm_k_size;
      mm_b_logical_inner = mm_k_base +
          (OA_MATRIX_SPARSE_2_OF_4 ? 4 * (mm_load_count / mm_n_size)
                                   : mm_load_count / mm_n_size);

    end
  end

  // Fixed asynchronous read roles make arena ownership explicit while keeping
  // the scheduler's established single-cycle address/data cadence.
  assign arena_read_address[0] = source_index;
  assign arena_read_address[1] = source2_index;
  assign arena_read_address[2] = state == S_LNSUM || state == S_LNVAR
      ? in_base + (output_index / inner_limit) * inner_limit + inner_index
      : (state == S_LNOUT ? in_base + output_index : source_index);
  assign arena_read_address[3] = state == S_SMAXOUT
      ? in_base + output_index
      : in_base + (output_index / inner_limit) * inner_limit + inner_index;
  assign arena_read_address[4] = mm_a_address;
  assign arena_read_address[5] = mm_b_address;
  assign arena_read_address[6] = OA_T_OFF[OA_OUTPUT_TENSOR] + output_index;
  assign arena_read_address[7] = out_base + mm_output_index;

  assign input_ready = state == S_INPUT && parameters_full && enable && !param_valid;
  assign score_valid = state == S_SCORE && argmax_input_ready;
  assign score_index = output_index [15:0];
  assign score_data = arena_read_data[6];
  assign class_valid = state == S_CLASS && argmax_output_valid;
  assign class_data = argmax_output_index;

  // Sequential executor: load parameters/input, dispatch each node, then stream
  // logits followed by the winning class.
  always @(posedge clk) begin
    if (reset) begin
      state <= S_INPUT;
      node_index <= 0;
      input_count <= 0;
      output_index <= 0;
      inner_index <= 0;
      accumulator <= 0;
      sum_value <= 0;
      mean_value <= 0;
      variance_value <= 0;
      denominator <= 1;
      mm_batch <= 0;
      mm_m_base <= 0;
      mm_n_base <= 0;
      mm_k_base <= 0;
      mm_load_count <= 0;
      mm_out_count <= 0;
      gather_index_value <= 0;
      arena_write_valid <= 0;
      arena_write_address <= 0;
      arena_write_data <= 0;
    end else begin
      // Writes are registered for one cycle. Dispatch naturally provides the
      // commit cycle between nodes; S_FLUSH does the same before score output.
      arena_write_valid <= 0;
      case (state)
      S_INPUT: begin
        if (input_valid && input_ready) begin
          arena_write_valid <= 1;
          arena_write_address <= OA_T_OFF[0] + input_count;
          arena_write_data <= $signed(input_data);
          if (input_count == OA_INPUT_COUNT - 1) begin
            input_count <= 0;
            node_index <= 0;
            state <= S_DISPATCH;
          end else
            input_count <= input_count + 1;
        end
      end

      S_DISPATCH: begin
        output_index <= 0;
        inner_index <= 0;
        accumulator <= 0;
        sum_value <= 0;
        mean_value <= 0;
        variance_value <= 0;
        mm_batch <= 0;
        mm_m_base <= 0;
        mm_n_base <= 0;
        mm_k_base <= 0;
        mm_load_count <= 0;
        mm_out_count <= 0;
        if (dispatch_linear || dispatch_matrix)
          state <= S_MM_CFG;
        else if (dispatch_convolution)
          state <= S_MAC;
        else if (dispatch_pooling)
          state <= S_POOL;
        else if (dispatch_reduction)
          state <= S_REDUCE;
        else if (dispatch_normalization)
          state <= OA_OP[node_index] == OP_RMS_NORM ? S_LNVAR : S_LNSUM;
        else if (dispatch_softmax)
          state <= S_SMAXMAX;
        else if (OA_OP[node_index] == OP_GATHER)
          state <= S_GATHER_INDEX;
        else if (dispatch_zero_copy)
          finish_node();
        else
          state <= S_COPY;
      end

      // Convolution family: one signed MAC per cycle.
      S_MAC: begin
        sample = convolution_sample;
        next_value = convolution_next;
        if (execution_inner_last) begin
          transformed = next_value;
          if (OA_RQ_SHIFT[node_index] >= 0)
            transformed = round_div(
                transformed, 64'sd1 <<< parameter_read_data[2]);
          else if (OA_RQ_MULT[node_index] > 0)
            transformed = round_div(
                transformed * OA_RQ_MULT[node_index],
                64'sd1 <<< OA_RQ_RIGHT[node_index]);
          else if (OA_RQ_DIV[node_index] > 0)
            transformed = round_div(transformed, OA_RQ_DIV[node_index]);
          else if (OA_RQ_CHANNEL_MULT[node_index] >= 0)
            transformed = {{56{per_channel_requantized[7]}}, per_channel_requantized};
          arena_write_valid <= 1;
          arena_write_address <= out_base + output_index;
          arena_write_data <= OA_T_I32[outt] ? transformed[31:0] : sat8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (execution_output_last)
            finish_node();
          else
            output_index <= execution_next_output;
        end else begin
          accumulator <= next_value;
          inner_index <= execution_next_inner;
        end
      end

      // Gather uses two phases so the index-tensor read cannot form a
      // combinational memory-read cascade into the selected data read.
      S_GATHER_INDEX: begin
        gather_index_value <= arena_read_data[1];
        state <= S_COPY;
      end

      // Elementwise activation, arithmetic, and layout operators.
      S_COPY: begin
        sample = copy_sample;
        sample2 = copy_sample2;
        transformed = sample;
        case (OA_OP[node_index])
          OP_RELU, OP_RELU6, OP_LEAKY, OP_HARD_SWISH,
          OP_GELU, OP_SIGMOID, OP_TANH, OP_SILU:
            transformed = activation_result;
          OP_ADD, OP_TENSOR_MUL, OP_TENSOR_MAX, OP_TENSOR_MIN, OP_REQUANTIZE:
            transformed = tensor_result;
          OP_PARAMETER_ADD: transformed = sample + parameter_read_data[8];
          OP_BATCH_NORM:
            transformed = normalization_result;
          OP_ROPE: transformed = rotary_result;
          OP_EMBEDDING: transformed = embedding_result;
          OP_GATHER: transformed = gather_result;
          default: transformed = sample;
        endcase
        if (OA_RQ_CHANNEL_MULT[node_index] >= 0)
          transformed = {{56{per_channel_requantized[7]}}, per_channel_requantized};
        arena_write_valid <= 1;
        arena_write_address <= out_base + output_index;
        arena_write_data <= OA_T_I32[outt] ? transformed[31:0] : sat8(transformed);
        if (execution_output_last)
          finish_node();
        else begin
          output_index <= execution_next_output;
          if (OA_OP[node_index] == OP_GATHER)
            state <= S_GATHER_INDEX;
        end
      end

      S_POOL: begin
        sample = pool_sample;
        next_value = pool_next;
        if (execution_inner_last) begin
          arena_write_valid <= 1;
          arena_write_address <= out_base + output_index;
          arena_write_data <= sat8(pool_result);
          inner_index <= 0;
          accumulator <= 0;
          if (execution_output_last)
            finish_node();
          else
            output_index <= execution_next_output;
        end else begin
          accumulator <= next_value;
          inner_index <= execution_next_inner;
        end
      end

      S_REDUCE: begin
        sample = reduction_sample;
        next_value = reduction_next;
        if (execution_inner_last) begin
          transformed = reduction_result;
          arena_write_valid <= 1;
          arena_write_address <= out_base + output_index;
          arena_write_data <= OA_T_I32[outt] ? transformed[31:0] : sat8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (execution_output_last)
            finish_node();
          else
            output_index <= execution_next_output;
        end else begin
          accumulator <= next_value;
          inner_index <= execution_next_inner;
        end
      end

      // LayerNorm uses three passes: mean, variance, then normalized output.
      S_LNSUM: begin
        next_value = normalization_sum_next;
        if (execution_inner_last) begin
          mean_value <= next_value / inner_limit;
          sum_value <= 0;
          inner_index <= 0;
          variance_value <= 0;
          state <= S_LNVAR;
        end else begin
          sum_value <= next_value;
          inner_index <= execution_next_inner;
        end
      end

      S_LNVAR: begin
        next_variance = normalization_variance_next;
        if (execution_inner_last) begin
          denominator <= isqrt(next_variance / inner_limit) == 0
              ? 1
              : isqrt(next_variance / inner_limit);
          inner_index <= 0;
          state <= S_LNOUT;
        end else begin
          variance_value <= next_variance;
          inner_index <= execution_next_inner;
        end
      end

      S_LNOUT: begin
        transformed = normalization_result;
        arena_write_valid <= 1;
        arena_write_address <= out_base + output_index;
        arena_write_data <= sat8(transformed);
        if (execution_output_last)
          finish_node();
        else if (execution_row_last) begin
          output_index <= execution_next_output;
          inner_index <= 0;
          sum_value <= 0;
          mean_value <= 0;
          variance_value <= 0;
          state <= OA_OP[node_index] == OP_RMS_NORM ? S_LNVAR : S_LNSUM;
        end else
          output_index <= execution_next_output;
      end

      // Softmax uses three passes per row: maximum, exponent sum, output.
      S_SMAXMAX: begin
        row_max <= softmax_maximum_next;
        if (execution_inner_last) begin
          inner_index <= 0;
          exponent_sum <= 0;
          state <= S_SMAXSUM;
        end else
          inner_index <= execution_next_inner;
      end

      S_SMAXSUM: begin
        exponent_sum <= softmax_sum_next;
        if (execution_inner_last) begin
          inner_index <= 0;
          state <= S_SMAXOUT;
        end else
          inner_index <= execution_next_inner;
      end

      S_SMAXOUT: begin
        arena_write_valid <= 1;
        arena_write_address <= out_base + output_index;
        arena_write_data <= softmax_probability;
        if (execution_output_last)
          finish_node();
        else if (execution_row_last) begin
          output_index <= execution_next_output;
          inner_index <= 0;
          state <= S_SMAXMAX;
        end else
          output_index <= execution_next_output;
      end

      // Tiled matrix-engine handshake sequence.
      S_MM_CFG: if (mm_cfg_ready) begin
        mm_load_count <= 0;
        state <= S_MM_LOADA;
      end

      S_MM_LOADA: if (mm_a_ready) begin
        if (mm_load_count == mm_m_size * mm_k_size - 1) begin
          mm_load_count <= 0;
          state <= S_MM_LOADB;
        end else
          mm_load_count <= mm_load_count + 1;
      end

      S_MM_LOADB: if (mm_b_ready) begin
        if (mm_load_count ==
            (OA_MATRIX_SPARSE_2_OF_4 ? (mm_k_size / 4) * mm_n_size
                                     : mm_k_size * mm_n_size) - 1) begin
          mm_load_count <= 0;
          state <= S_MM_START;
        end else
          mm_load_count <= mm_load_count + 1;
      end

      S_MM_START: if (mm_start_ready) begin
        mm_out_count <= 0;
        state <= S_MM_OUTPUT;
      end

      S_MM_OUTPUT: if (mm_c_valid) begin
        next_value = mm_c_data +
                     (mm_k_base == 0
                          ? (OA_OP[node_index] == OP_LINEAR
                                 ? parameter_read_data[1]
                                 : 0)
                          : arena_read_data[7]);
        transformed = next_value;
        arena_write_valid <= 1;
        arena_write_address <= out_base + mm_output_index;
        if (mm_k_base + mm_k_size == k_limit) begin
          if (OA_RQ_SHIFT[node_index] >= 0)
            transformed = round_div(
                transformed, 64'sd1 <<< parameter_read_data[2]);
          else if (OA_RQ_MULT[node_index] > 0)
            transformed = round_div(
                transformed * OA_RQ_MULT[node_index],
                64'sd1 <<< OA_RQ_RIGHT[node_index]);
          else if (OA_RQ_DIV[node_index] > 0)
            transformed = round_div(transformed, OA_RQ_DIV[node_index]);
          else if (OA_RQ_CHANNEL_MULT[node_index] >= 0)
            transformed = {{56{per_channel_requantized[7]}}, per_channel_requantized};
          arena_write_data <= OA_T_I32[outt] ? transformed[31:0] : sat8(transformed);
        end else
          arena_write_data <= next_value[31:0];

        if (mm_out_count == mm_m_size * mm_n_size - 1) begin
          mm_out_count <= 0;
          if (mm_k_base + mm_k_size < k_limit) begin
            mm_k_base <= mm_k_base + mm_k_size;
            state <= S_MM_CFG;
          end else if (mm_n_base + mm_n_size < mm_total_n) begin
            mm_k_base <= 0;
            mm_n_base <= mm_n_base + mm_n_size;
            state <= S_MM_CFG;
          end else if (mm_m_base + mm_m_size < mm_total_m) begin
            mm_k_base <= 0;
            mm_n_base <= 0;
            mm_m_base <= mm_m_base + mm_m_size;
            state <= S_MM_CFG;
          end else if (mm_batch + 1 < mm_batches) begin
            mm_k_base <= 0;
            mm_n_base <= 0;
            mm_m_base <= 0;
            mm_batch <= mm_batch + 1;
            state <= S_MM_CFG;
          end else
            finish_node();
        end else
          mm_out_count <= mm_out_count + 1;
      end

      S_SCORE: if (score_valid && score_ready) begin
        if (execution_output_last) begin
          state <= S_CLASS;
        end else
          output_index <= execution_next_output;
      end

      S_CLASS: if (class_valid && class_ready) begin
        state <= S_INPUT;
        input_count <= 0;
      end

      S_FLUSH: state <= S_SCORE;

      default: state <= S_INPUT;
      endcase
    end
  end

endmodule

/* verilator lint_on BLKSEQ */
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
