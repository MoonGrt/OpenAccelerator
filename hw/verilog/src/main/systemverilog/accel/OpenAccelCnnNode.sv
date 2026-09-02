// All shapes and parameter offsets are compiler-validated constants. Integer
// temporaries keep the iterative node engine readable across tensor ranks.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
/* verilator lint_off BLKSEQ */
// Runtime-configured tensor node used by generated CNN structures.
//
// Structural mappings instantiate one engine per network node. Shared mappings
// instantiate one engine per operator family and statically arbitrate ready
// nodes onto it. Tensor and parameter storage remain in the generated top.
module OpenAccelCnnNode #(
  parameter integer NODE_INDEX = 0,
  parameter integer ARRAY_M = 4,
  parameter integer ARRAY_N = 4,
  parameter integer ARRAY_MAX_K = 32,
  parameter integer WEIGHT_WIDTH = 8,
  parameter integer CONV_MAC_LANES = 1,
  parameter integer DEPTHWISE_CHANNEL_LANES = 1,
  parameter integer USE_MATMUL = 0
) (
  input  wire                     clk,
  input  wire                     reset,
  input  wire                     start,
  output reg                      busy,
  output reg                      done,

  input  wire signed [31:0]       cfg_op,
  input  wire signed [31:0]       cfg_fused_activation,
  input  wire signed [31:0]       cfg_fused_parameter,
  input  wire signed [31:0]       cfg_in0_base,
  input  wire signed [31:0]       cfg_in1_base,
  input  wire signed [31:0]       cfg_out_base,
  input  wire signed [31:0]       cfg_in0_elements,
  input  wire signed [31:0]       cfg_in1_elements,
  input  wire signed [31:0]       cfg_out_elements,
  input  wire signed [31:0]       cfg_in_d0,
  input  wire signed [31:0]       cfg_in_d1,
  input  wire signed [31:0]       cfg_in_d2,
  input  wire signed [31:0]       cfg_out_d0,
  input  wire signed [31:0]       cfg_out_d1,
  input  wire signed [31:0]       cfg_out_d2,
  input  wire signed [31:0]       cfg_in_rank,
  input  wire signed [31:0]       cfg_kernel_h,
  input  wire signed [31:0]       cfg_kernel_w,
  input  wire signed [31:0]       cfg_stride_h,
  input  wire signed [31:0]       cfg_stride_w,
  input  wire signed [31:0]       cfg_padding_h,
  input  wire signed [31:0]       cfg_padding_w,
  input  wire signed [31:0]       cfg_dilation_h,
  input  wire signed [31:0]       cfg_dilation_w,
  input  wire signed [31:0]       cfg_pad_top,
  input  wire signed [31:0]       cfg_pad_bottom,
  input  wire signed [31:0]       cfg_pad_left,
  input  wire signed [31:0]       cfg_pad_right,
  input  wire signed [31:0]       cfg_start0,
  input  wire signed [31:0]       cfg_start1,
  input  wire signed [31:0]       cfg_start2,
  input  wire signed [31:0]       cfg_step0,
  input  wire signed [31:0]       cfg_step1,
  input  wire signed [31:0]       cfg_step2,
  input  wire signed [31:0]       cfg_scale_h,
  input  wire signed [31:0]       cfg_scale_w,
  input  wire signed [31:0]       cfg_axis,
  input  wire signed [31:0]       cfg_groups,
  input  wire signed [31:0]       cfg_parameter,
  input  wire signed [31:0]       cfg_constant,
  input  wire signed [31:0]       cfg_rq_multiplier,
  input  wire signed [31:0]       cfg_rq_right_shift,
  input  wire signed [31:0]       cfg_rq_divisor,
  input  wire signed [31:0]       cfg_rq_multiplier_base,
  input  wire signed [31:0]       cfg_rq_shift_base,
  input  wire signed [31:0]       cfg_rq_channels,
  input  wire signed [31:0]       cfg_rq_inner,
  input  wire signed [31:0]       cfg_weight_base,
  input  wire signed [31:0]       cfg_bias_base,
  input  wire signed [31:0]       cfg_shift_base,
  input  wire signed [31:0]       cfg_gamma_base,
  input  wire signed [31:0]       cfg_beta_base,
  input  wire                     cfg_output_int32,

  output reg         [31:0]       activation_address0,
  input  wire signed [31:0]       activation_data0,
  output reg         [31:0]       activation_address1,
  input  wire signed [31:0]       activation_data1,
  output reg         [31:0]       weight_address,
  input  wire signed [31:0]       weight_data,
  output reg         [31:0]       conv_activation_address [0:CONV_MAC_LANES-1],
  input  wire signed [31:0]       conv_activation_data [0:CONV_MAC_LANES-1],
  output reg         [31:0]       conv_weight_address [0:CONV_MAC_LANES-1],
  input  wire signed [31:0]       conv_weight_data [0:CONV_MAC_LANES-1],
  output reg         [31:0]       depthwise_activation_address [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1],
  input  wire signed [31:0]       depthwise_activation_data [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1],
  output reg         [31:0]       depthwise_weight_address [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1],
  input  wire signed [31:0]       depthwise_weight_data [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1],
  output reg         [31:0]       depthwise_bias_address [0:DEPTHWISE_CHANNEL_LANES-1],
  input  wire signed [31:0]       depthwise_bias_data [0:DEPTHWISE_CHANNEL_LANES-1],
  output reg         [31:0]       bias_address,
  input  wire signed [31:0]       bias_data,
  output reg         [31:0]       shift_address,
  input  wire        [5:0]        shift_data,
  output reg         [31:0]       requant_multiplier_address,
  input  wire signed [31:0]       requant_multiplier_data,
  output reg         [31:0]       requant_shift_address,
  input  wire        [5:0]        requant_shift_data,
  output reg         [31:0]       gamma_address,
  input  wire signed [31:0]       gamma_data,
  output reg         [31:0]       beta_address,
  input  wire signed [31:0]       beta_data,
  output wire        [7:0]        gelu_index,
  input  wire signed [7:0]        gelu_data,

  output reg                      write_valid,
  input  wire                     write_ready,
  output reg         [31:0]       write_address,
  output reg signed  [31:0]       write_data
);
  import OpenAccelOpcodePkg::*;

  localparam integer S_IDLE = 0;
  localparam integer S_MAC = 1;
  localparam integer S_COPY = 2;
  localparam integer S_POOL = 3;
  localparam integer S_REDUCE = 4;
  localparam integer S_LN_SUM = 5;
  localparam integer S_LN_VARIANCE = 6;
  localparam integer S_LN_OUTPUT = 7;
  localparam integer S_VIEW = 8;
  localparam integer S_MM_CFG = 9;
  localparam integer S_MM_LOADA = 10;
  localparam integer S_MM_LOADB = 11;
  localparam integer S_MM_START = 12;
  localparam integer S_MM_OUTPUT = 13;
  localparam integer S_DEPTHWISE_MAC = 14;
  localparam integer S_DEPTHWISE_WRITE = 15;

  integer state;
  integer output_index;
  integer inner_index;
  integer inner_limit;
  integer output_channel;
  integer output_row;
  integer output_column;
  integer input_channel;
  integer local_channel;
  integer kernel_row;
  integer kernel_column;
  integer source_row;
  integer source_column;
  integer input_coordinate0;
  integer input_coordinate1;
  integer input_coordinate2;
  integer output_coordinate0;
  integer output_coordinate1;
  integer output_coordinate2;
  integer group_inputs;
  integer group_outputs;
  integer group_start;
  integer requant_channel;
  // Separate loop variables prevent synthesis tools from treating one
  // module-level integer as a multiply-driven signal across always blocks.
  integer address_lane;
  integer datapath_lane;
  integer depthwise_address_channel;
  integer depthwise_address_tap;
  integer depthwise_pack_channel;
  integer depthwise_pack_tap;
  integer lane_inner [0:CONV_MAC_LANES-1];
  integer lane_local_channel [0:CONV_MAC_LANES-1];
  integer lane_kernel_row [0:CONV_MAC_LANES-1];
  integer lane_kernel_column [0:CONV_MAC_LANES-1];
  integer lane_input_channel [0:CONV_MAC_LANES-1];
  integer lane_source_row [0:CONV_MAC_LANES-1];
  integer lane_source_column [0:CONV_MAC_LANES-1];
  integer depthwise_channel_base;
  integer depthwise_write_lane;
  reg write_completes_node;
  integer depthwise_channel [0:DEPTHWISE_CHANNEL_LANES-1];
  integer depthwise_tap [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  integer depthwise_kernel_row [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  integer depthwise_kernel_column [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  integer depthwise_source_row [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  integer depthwise_source_column [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  reg depthwise_tap_valid [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  reg depthwise_source_valid [0:DEPTHWISE_CHANNEL_LANES-1][0:CONV_MAC_LANES-1];
  integer mm_n_base;
  integer mm_k_base;
  integer mm_load_count;
  integer mm_out_count;
  integer mm_n_size;
  integer mm_k_size;
  reg source_in_bounds;
  reg conv_lane_valid [0:CONV_MAC_LANES-1];
  reg signed [63:0] accumulator;
  reg signed [63:0] mean_value;
  reg signed [63:0] variance_value;
  reg signed [31:0] denominator;
  reg signed [63:0] sample_value;
  reg signed [63:0] next_value;
  reg signed [63:0] transformed;
  reg signed [63:0] copy_transformed;
  wire signed [63:0] activation_result;
  wire signed [31:0] pool_sample;
  wire signed [63:0] pool_next_value;
  wire signed [63:0] pool_result;
  wire signed [63:0] reduction_next_value;
  wire signed [63:0] reduction_result;
  wire signed [63:0] linear_next_value;
  wire signed [63:0] tensor_result;
  reg signed [63:0] conv_next_value;
  wire signed [63:0] normalization_sum_next;
  wire signed [63:0] normalization_variance_next;
  wire signed [63:0] normalization_result;
  wire signed [63:0] final_requantized;
  wire signed [31:0] final_output_value;
  wire signed [63:0] fused_activation_result;
  reg signed [63:0] difference;
  reg signed [63:0] next_variance;

  wire mm_cfg_valid = USE_MATMUL && state == S_MM_CFG;
  wire mm_cfg_ready;
  wire mm_a_valid = USE_MATMUL && state == S_MM_LOADA;
  wire mm_a_ready;
  wire mm_b_valid = USE_MATMUL && state == S_MM_LOADB;
  wire mm_b_ready;
  wire mm_start_valid = USE_MATMUL && state == S_MM_START;
  wire mm_start_ready;
  wire mm_c_valid;
  wire mm_c_ready = USE_MATMUL && state == S_MM_OUTPUT;
  wire signed [31:0] mm_c_data;
  wire signed [63:0] mm_c_extended = {{32{mm_c_data[31]}}, mm_c_data};
  wire signed [63:0] mm_bias_extended = {{32{bias_data[31]}}, bias_data};
  wire signed [63:0] mm_partial_extended =
      {{32{activation_data1[31]}}, activation_data1};
  wire signed [63:0] mm_accumulated_value = mm_c_extended +
      (mm_k_base == 0 ? mm_bias_extended : mm_partial_extended);
  wire signed [63:0] requant_source;
  wire signed [7:0] per_channel_requantized;
  wire depthwise_input_valid = state == S_DEPTHWISE_MAC && inner_index < inner_limit;
  wire depthwise_input_ready;
  wire depthwise_output_valid;
  wire depthwise_output_ready =
      (state == S_DEPTHWISE_MAC && depthwise_output_valid && inner_index < inner_limit) ||
      (state == S_DEPTHWISE_WRITE && depthwise_output_valid &&
       (depthwise_write_lane == DEPTHWISE_CHANNEL_LANES - 1 ||
        depthwise_channel_base + depthwise_write_lane == cfg_out_d0 - 1));
  reg [DEPTHWISE_CHANNEL_LANES*CONV_MAC_LANES*8-1:0] depthwise_input_pack;
  reg [DEPTHWISE_CHANNEL_LANES*CONV_MAC_LANES*8-1:0] depthwise_weight_pack;
  reg [DEPTHWISE_CHANNEL_LANES*32-1:0] depthwise_bias_pack;
  reg [DEPTHWISE_CHANNEL_LANES-1:0] depthwise_lane_mask;
  wire [DEPTHWISE_CHANNEL_LANES*32-1:0] depthwise_output_pack;
  wire signed [31:0] depthwise_selected_output =
      $signed(depthwise_output_pack[depthwise_write_lane*32 +: 32]);

  DepthwiseChannelEngine #(
    .CHANNEL_LANES(DEPTHWISE_CHANNEL_LANES),
    .KERNEL_TAPS(CONV_MAC_LANES),
    .DATA_WIDTH(8),
    .ACC_WIDTH(32)
  ) depthwise_channel_engine (
    .clk(clk),
    .reset(reset),
    .input_valid(depthwise_input_valid),
    .input_ready(depthwise_input_ready),
    .input_data(depthwise_input_pack),
    .weight_data(depthwise_weight_pack),
    .bias_data(depthwise_bias_pack),
    .lane_mask(depthwise_lane_mask),
    .output_valid(depthwise_output_valid),
    .output_ready(depthwise_output_ready),
    .output_data(depthwise_output_pack)
  );

  generate
    if (USE_MATMUL) begin : gen_linear_matrix_engine
      MatMulEngine #(
        .ROWS(ARRAY_M), .COLS(ARRAY_N), .MAX_K(ARRAY_MAX_K),
        .WEIGHT_WIDTH(WEIGHT_WIDTH)
      ) matrix_engine (
        .clk(clk), .reset(reset),
        .cfg_valid(mm_cfg_valid), .cfg_ready(mm_cfg_ready),
        .cfg_m(4'd1), .cfg_n(mm_n_size[3:0]), .cfg_k(mm_k_size[6:0]),
        .a_valid(mm_a_valid), .a_ready(mm_a_ready),
        .a_data(activation_data0[7:0]),
        .b_valid(mm_b_valid), .b_ready(mm_b_ready),
        .b_data(weight_data[WEIGHT_WIDTH-1:0]),
        .b_storage_data(32'sd0),
        .start_valid(mm_start_valid), .start_ready(mm_start_ready),
        .c_valid(mm_c_valid), .c_ready(mm_c_ready), .c_data(mm_c_data)
      );
    end else begin : gen_no_matrix_engine
      assign mm_cfg_ready = 1'b0;
      assign mm_a_ready = 1'b0;
      assign mm_b_ready = 1'b0;
      assign mm_start_ready = 1'b0;
      assign mm_c_valid = 1'b0;
      assign mm_c_data = 32'sd0;
    end
  endgenerate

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

  function automatic signed [31:0] saturate_int8(input signed [63:0] value);
    begin
      saturate_int8 = value > 127 ? 127 : (value < -128 ? -128 : value);
    end
  endfunction

  function automatic [31:0] integer_sqrt(input [63:0] value);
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
      integer_sqrt = root;
    end
  endfunction

  assign gelu_index = activation_data0[7:0] + 8'd128;

  ActivationNode activation_node (
      .opcode(cfg_op[7:0]),
      .value(activation_data0),
      .activation_parameter(cfg_parameter),
      .lut_data(gelu_data),
      .result(activation_result)
  );

  assign pool_sample = source_in_bounds
      ? activation_data0
      : (cfg_op == OP_AVG_POOL ? 32'sd0 : -32'sd128);

  PoolNode pool_node (
      .opcode(cfg_op[7:0]),
      .sample(pool_sample),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .divisor(inner_limit),
      .next_value(pool_next_value),
      .result(pool_result)
  );

  ReductionNode reduction_node (
      .opcode(cfg_op[7:0]),
      .sample(activation_data0),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .divisor(inner_limit),
      .next_value(reduction_next_value),
      .result(reduction_result)
  );

  LinearNode #(.WEIGHT_WIDTH(WEIGHT_WIDTH)) linear_node (
      .activation(activation_data0),
      .weight(weight_data),
      .bias(bias_data),
      .accumulator(accumulator),
      .first(inner_index == 0),
      .next_value(linear_next_value)
  );

  TensorNode tensor_node (
      .opcode(cfg_op[7:0]),
      .input0(activation_data0),
      .input1(activation_data1),
      .multiplier(cfg_rq_multiplier),
      .right_shift(cfg_rq_right_shift[5:0]),
      .divisor(cfg_rq_divisor),
      .shift(requant_shift_data),
      .has_shift(cfg_rq_shift_base >= 0 && cfg_rq_multiplier_base < 0),
      .result(tensor_result)
  );

  NormalizationNode normalization_node (
      .opcode(cfg_op[7:0]),
      .sample(activation_data0),
      .accumulator(state == S_LN_SUM ? accumulator : variance_value),
      .mean(mean_value),
      .denominator(denominator),
      .multiplier(weight_data),
      .bias(bias_data),
      .shift(shift_data),
      .gamma(gamma_data),
      .beta(beta_data),
      .sum_next(normalization_sum_next),
      .variance_next(normalization_variance_next),
      .result(normalization_result)
  );

  assign requant_source = state == S_MM_OUTPUT
      ? mm_accumulated_value
      : (state == S_DEPTHWISE_WRITE
          ? {{32{depthwise_selected_output[31]}}, depthwise_selected_output}
      : (state == S_MAC
          ? (cfg_op == OP_LINEAR ? linear_next_value : conv_next_value)
          : {{32{activation_data0[31]}}, activation_data0}));

  PerChannelRequantize #(.DATA_WIDTH(8), .ACC_WIDTH(64)) per_channel_requantize (
      .value(requant_source), .multiplier(requant_multiplier_data),
      .shift(requant_shift_data), .result(per_channel_requantized)
  );

  assign final_requantized = cfg_rq_shift_base >= 0 && cfg_rq_multiplier_base < 0
      ? round_div(requant_source, 64'sd1 <<< requant_shift_data)
      : (cfg_rq_multiplier_base >= 0
          ? {{56{per_channel_requantized[7]}}, per_channel_requantized}
          : requant_source);
  assign final_output_value = cfg_output_int32
      ? final_requantized[31:0]
      : saturate_int8(final_requantized);

  // A fused activation consumes the already requantized int8 value. LUT-based activations remain
  // separate graph nodes; the structure pass currently fuses only arithmetic activations.
  ActivationNode fused_activation_node (
      .opcode(cfg_fused_activation[7:0]),
      .value(final_output_value),
      .activation_parameter(cfg_fused_parameter),
      .lut_data(gelu_data),
      .result(fused_activation_result)
  );

  always @(*) begin
    activation_address0 = cfg_in0_base;
    activation_address1 = cfg_in1_base;
    weight_address = cfg_weight_base < 0 ? 0 : cfg_weight_base;
    bias_address = cfg_bias_base < 0 ? 0 : cfg_bias_base;
    shift_address = cfg_shift_base < 0 ? 0 : cfg_shift_base;
    requant_channel = cfg_rq_channels > 0
        ? ((state == S_DEPTHWISE_WRITE
                ? depthwise_channel_base + depthwise_write_lane
                : (state == S_MM_OUTPUT ? mm_n_base + mm_out_count : output_index)) /
            cfg_rq_inner) % cfg_rq_channels
        : 0;
    requant_multiplier_address = cfg_rq_multiplier_base < 0
        ? 0 : cfg_rq_multiplier_base + requant_channel;
    requant_shift_address = cfg_rq_shift_base < 0
        ? 0 : cfg_rq_shift_base +
            (cfg_rq_multiplier_base >= 0 ? requant_channel : 0);
    gamma_address = cfg_gamma_base < 0 ? 0 : cfg_gamma_base;
    beta_address = cfg_beta_base < 0 ? 0 : cfg_beta_base;
    for (address_lane = 0; address_lane < CONV_MAC_LANES; address_lane = address_lane + 1) begin
      conv_activation_address[address_lane] = cfg_in0_base;
      conv_weight_address[address_lane] = cfg_weight_base < 0 ? 0 : cfg_weight_base;
      conv_lane_valid[address_lane] = 0;
      lane_inner[address_lane] = inner_index + address_lane;
      lane_local_channel[address_lane] = 0;
      lane_kernel_row[address_lane] = 0;
      lane_kernel_column[address_lane] = 0;
      lane_input_channel[address_lane] = 0;
      lane_source_row[address_lane] = 0;
      lane_source_column[address_lane] = 0;
    end
    for (depthwise_address_channel = 0;
         depthwise_address_channel < DEPTHWISE_CHANNEL_LANES;
         depthwise_address_channel = depthwise_address_channel + 1) begin
      depthwise_channel[depthwise_address_channel] =
          depthwise_channel_base + depthwise_address_channel;
      depthwise_bias_address[depthwise_address_channel] =
          cfg_bias_base < 0 ? 0 : cfg_bias_base;
      for (depthwise_address_tap = 0;
           depthwise_address_tap < CONV_MAC_LANES;
           depthwise_address_tap = depthwise_address_tap + 1) begin
        depthwise_activation_address[depthwise_address_channel][depthwise_address_tap] =
            cfg_in0_base;
        depthwise_weight_address[depthwise_address_channel][depthwise_address_tap] =
            cfg_weight_base < 0 ? 0 : cfg_weight_base;
        depthwise_tap[depthwise_address_channel][depthwise_address_tap] =
            inner_index + depthwise_address_tap;
        depthwise_kernel_row[depthwise_address_channel][depthwise_address_tap] = 0;
        depthwise_kernel_column[depthwise_address_channel][depthwise_address_tap] = 0;
        depthwise_source_row[depthwise_address_channel][depthwise_address_tap] = 0;
        depthwise_source_column[depthwise_address_channel][depthwise_address_tap] = 0;
        depthwise_tap_valid[depthwise_address_channel][depthwise_address_tap] = 0;
        depthwise_source_valid[depthwise_address_channel][depthwise_address_tap] = 0;
      end
    end
    source_in_bounds = 1;
    inner_limit = 1;
    output_channel = 0;
    output_row = 0;
    output_column = 0;
    input_channel = 0;
    local_channel = 0;
    kernel_row = 0;
    kernel_column = 0;
    source_row = 0;
    source_column = 0;
    group_inputs = 1;
    group_outputs = 1;
    group_start = 0;
    input_coordinate0 = 0;
    input_coordinate1 = 0;
    input_coordinate2 = 0;
    output_coordinate0 = 0;
    output_coordinate1 = 0;
    output_coordinate2 = 0;
    mm_n_size = cfg_out_elements - mm_n_base < ARRAY_N
        ? cfg_out_elements - mm_n_base : ARRAY_N;
    mm_k_size = cfg_in0_elements - mm_k_base < ARRAY_MAX_K
        ? cfg_in0_elements - mm_k_base : ARRAY_MAX_K;

    if (cfg_op == OP_LINEAR) begin
      inner_limit = cfg_in0_elements;
      activation_address0 = cfg_in0_base + inner_index;
      weight_address = cfg_weight_base + output_index * inner_limit + inner_index;
      bias_address = cfg_bias_base + output_index;
    end else if (cfg_op == OP_CONV || cfg_op == OP_POINT) begin
      group_inputs = cfg_in_d0 / cfg_groups;
      group_outputs = cfg_out_d0 / cfg_groups;
      inner_limit = group_inputs * cfg_kernel_h * cfg_kernel_w;
      output_channel = output_index / (cfg_out_d1 * cfg_out_d2);
      output_row = (output_index / cfg_out_d2) % cfg_out_d1;
      output_column = output_index % cfg_out_d2;
      local_channel = inner_index / (cfg_kernel_h * cfg_kernel_w);
      kernel_row = (inner_index / cfg_kernel_w) % cfg_kernel_h;
      kernel_column = inner_index % cfg_kernel_w;
      input_channel = (output_channel / group_outputs) * group_inputs + local_channel;
      source_row = output_row * cfg_stride_h + kernel_row * cfg_dilation_h - cfg_padding_h;
      source_column = output_column * cfg_stride_w + kernel_column * cfg_dilation_w - cfg_padding_w;
      source_in_bounds = source_row >= 0 && source_row < cfg_in_d1 &&
                         source_column >= 0 && source_column < cfg_in_d2;
      if (source_in_bounds)
        activation_address0 = cfg_in0_base + input_channel * cfg_in_d1 * cfg_in_d2 +
                              source_row * cfg_in_d2 + source_column;
      weight_address = cfg_weight_base + output_channel * inner_limit + inner_index;
      bias_address = cfg_bias_base + output_channel;
      // Consecutive reduction taps are assigned to independent read/MAC
      // lanes. Padding and the final partial group are masked per lane.
      for (address_lane = 0; address_lane < CONV_MAC_LANES; address_lane = address_lane + 1) begin
        lane_local_channel[address_lane] =
            lane_inner[address_lane] / (cfg_kernel_h * cfg_kernel_w);
        lane_kernel_row[address_lane] =
            (lane_inner[address_lane] / cfg_kernel_w) % cfg_kernel_h;
        lane_kernel_column[address_lane] = lane_inner[address_lane] % cfg_kernel_w;
        lane_input_channel[address_lane] = (output_channel / group_outputs) * group_inputs +
            lane_local_channel[address_lane];
        lane_source_row[address_lane] = output_row * cfg_stride_h +
            lane_kernel_row[address_lane] * cfg_dilation_h - cfg_padding_h;
        lane_source_column[address_lane] = output_column * cfg_stride_w +
            lane_kernel_column[address_lane] * cfg_dilation_w - cfg_padding_w;
        conv_lane_valid[address_lane] = lane_inner[address_lane] < inner_limit &&
            lane_source_row[address_lane] >= 0 && lane_source_row[address_lane] < cfg_in_d1 &&
            lane_source_column[address_lane] >= 0 && lane_source_column[address_lane] < cfg_in_d2;
        if (conv_lane_valid[address_lane])
          conv_activation_address[address_lane] = cfg_in0_base +
              lane_input_channel[address_lane] * cfg_in_d1 * cfg_in_d2 +
              lane_source_row[address_lane] * cfg_in_d2 + lane_source_column[address_lane];
        if (lane_inner[address_lane] < inner_limit)
          conv_weight_address[address_lane] = cfg_weight_base +
              output_channel * inner_limit + lane_inner[address_lane];
      end
    end else if (cfg_op == OP_DEPTH) begin
      inner_limit = cfg_kernel_h * cfg_kernel_w;
      output_row = output_index / cfg_out_d2;
      output_column = output_index % cfg_out_d2;
      for (depthwise_address_channel = 0;
           depthwise_address_channel < DEPTHWISE_CHANNEL_LANES;
           depthwise_address_channel = depthwise_address_channel + 1) begin
        depthwise_bias_address[depthwise_address_channel] =
            depthwise_channel[depthwise_address_channel] < cfg_out_d0 && cfg_bias_base >= 0
                ? cfg_bias_base + depthwise_channel[depthwise_address_channel] : 0;
        for (depthwise_address_tap = 0;
             depthwise_address_tap < CONV_MAC_LANES;
             depthwise_address_tap = depthwise_address_tap + 1) begin
          depthwise_kernel_row[depthwise_address_channel][depthwise_address_tap] =
              (depthwise_tap[depthwise_address_channel][depthwise_address_tap] /
               cfg_kernel_w) % cfg_kernel_h;
          depthwise_kernel_column[depthwise_address_channel][depthwise_address_tap] =
              depthwise_tap[depthwise_address_channel][depthwise_address_tap] % cfg_kernel_w;
          depthwise_source_row[depthwise_address_channel][depthwise_address_tap] =
              output_row * cfg_stride_h +
              depthwise_kernel_row[depthwise_address_channel][depthwise_address_tap] *
                  cfg_dilation_h - cfg_padding_h;
          depthwise_source_column[depthwise_address_channel][depthwise_address_tap] =
              output_column * cfg_stride_w +
              depthwise_kernel_column[depthwise_address_channel][depthwise_address_tap] *
                  cfg_dilation_w - cfg_padding_w;
          depthwise_tap_valid[depthwise_address_channel][depthwise_address_tap] =
              depthwise_channel[depthwise_address_channel] < cfg_out_d0 &&
              depthwise_tap[depthwise_address_channel][depthwise_address_tap] < inner_limit;
          depthwise_source_valid[depthwise_address_channel][depthwise_address_tap] =
              depthwise_tap_valid[depthwise_address_channel][depthwise_address_tap] &&
              depthwise_source_row[depthwise_address_channel][depthwise_address_tap] >= 0 &&
              depthwise_source_row[depthwise_address_channel][depthwise_address_tap] < cfg_in_d1 &&
              depthwise_source_column[depthwise_address_channel][depthwise_address_tap] >= 0 &&
              depthwise_source_column[depthwise_address_channel][depthwise_address_tap] < cfg_in_d2;
          if (depthwise_source_valid[depthwise_address_channel][depthwise_address_tap])
            depthwise_activation_address[depthwise_address_channel][depthwise_address_tap] =
                cfg_in0_base + depthwise_channel[depthwise_address_channel] *
                    cfg_in_d1 * cfg_in_d2 +
                depthwise_source_row[depthwise_address_channel][depthwise_address_tap] *
                    cfg_in_d2 +
                depthwise_source_column[depthwise_address_channel][depthwise_address_tap];
          if (depthwise_tap_valid[depthwise_address_channel][depthwise_address_tap])
            depthwise_weight_address[depthwise_address_channel][depthwise_address_tap] =
                cfg_weight_base + depthwise_channel[depthwise_address_channel] * inner_limit +
                depthwise_tap[depthwise_address_channel][depthwise_address_tap];
        end
      end
    end else if (cfg_op == OP_MAX_POOL || cfg_op == OP_AVG_POOL) begin
      inner_limit = cfg_kernel_h * cfg_kernel_w;
      output_channel = output_index / (cfg_out_d1 * cfg_out_d2);
      output_row = (output_index / cfg_out_d2) % cfg_out_d1;
      output_column = output_index % cfg_out_d2;
      kernel_row = inner_index / cfg_kernel_w;
      kernel_column = inner_index % cfg_kernel_w;
      source_row = output_row * cfg_stride_h + kernel_row - cfg_padding_h;
      source_column = output_column * cfg_stride_w + kernel_column - cfg_padding_w;
      source_in_bounds = source_row >= 0 && source_row < cfg_in_d1 &&
                         source_column >= 0 && source_column < cfg_in_d2;
      if (source_in_bounds)
        activation_address0 = cfg_in0_base + output_channel * cfg_in_d1 * cfg_in_d2 +
                              source_row * cfg_in_d2 + source_column;
    end else if (cfg_op == OP_GLOBAL_AVG || cfg_op == OP_REDUCE_MEAN ||
                 cfg_op == OP_REDUCE_SUM || cfg_op == OP_REDUCE_MAX) begin
      inner_limit = cfg_in0_elements / cfg_out_elements;
      activation_address0 = cfg_in0_base + output_index * inner_limit + inner_index;
    end else if (cfg_op == OP_LAYER_NORM || cfg_op == OP_AFFINE_LAYER_NORM ||
                 cfg_op == OP_RMS_NORM) begin
      inner_limit = cfg_in_rank == 1 ? cfg_in_d0
          : (cfg_in_rank == 2 ? cfg_in_d1 : cfg_in_d2);
      group_start = (output_index / inner_limit) * inner_limit;
      if (state == S_LN_SUM || state == S_LN_VARIANCE)
        activation_address0 = cfg_in0_base + group_start + inner_index;
      else
        activation_address0 = cfg_in0_base + output_index;
      gamma_address = cfg_gamma_base < 0 ? 0 : cfg_gamma_base + output_index % inner_limit;
      beta_address = cfg_beta_base < 0 ? 0 : cfg_beta_base + output_index % inner_limit;
    end else if (cfg_op == OP_CONCAT) begin
      if (output_index < cfg_in0_elements)
        activation_address0 = cfg_in0_base + output_index;
      else
        activation_address0 = cfg_in1_base + output_index - cfg_in0_elements;
    end else if (cfg_op == OP_BATCH_NORM) begin
      // BatchNorm is elementwise within each channel.  Advance the tensor
      // address for every output element; only its affine parameters are
      // shared by all spatial positions in the channel.
      activation_address0 = cfg_in0_base + output_index;
      output_channel = output_index / (cfg_out_d1 * cfg_out_d2);
      weight_address = cfg_weight_base + output_channel;
      bias_address = cfg_bias_base + output_channel;
      shift_address = cfg_shift_base + output_channel;
    end else if (cfg_op == OP_PAD2D) begin
      output_coordinate0 = output_index / (cfg_out_d1 * cfg_out_d2);
      output_coordinate1 = (output_index / cfg_out_d2) % cfg_out_d1;
      output_coordinate2 = output_index % cfg_out_d2;
      source_row = output_coordinate1 - cfg_pad_top;
      source_column = output_coordinate2 - cfg_pad_left;
      source_in_bounds = source_row >= 0 && source_row < cfg_in_d1 &&
                         source_column >= 0 && source_column < cfg_in_d2;
      if (source_in_bounds)
        activation_address0 = cfg_in0_base + output_coordinate0 * cfg_in_d1 * cfg_in_d2 +
                              source_row * cfg_in_d2 + source_column;
    end else if (cfg_op == OP_SLICE) begin
      output_coordinate0 = output_index / (cfg_out_d1 * cfg_out_d2);
      output_coordinate1 = (output_index / cfg_out_d2) % cfg_out_d1;
      output_coordinate2 = output_index % cfg_out_d2;
      input_coordinate0 = cfg_start0 + output_coordinate0 * cfg_step0;
      input_coordinate1 = cfg_start1 + output_coordinate1 * cfg_step1;
      input_coordinate2 = cfg_start2 + output_coordinate2 * cfg_step2;
      activation_address0 = cfg_in0_base +
          input_coordinate0 * cfg_in_d1 * cfg_in_d2 +
          input_coordinate1 * cfg_in_d2 + input_coordinate2;
    end else if (cfg_op == OP_RESIZE) begin
      output_coordinate0 = output_index / (cfg_out_d1 * cfg_out_d2);
      output_coordinate1 = (output_index / cfg_out_d2) % cfg_out_d1;
      output_coordinate2 = output_index % cfg_out_d2;
      activation_address0 = cfg_in0_base + output_coordinate0 * cfg_in_d1 * cfg_in_d2 +
          (output_coordinate1 / cfg_scale_h) * cfg_in_d2 + output_coordinate2 / cfg_scale_w;
    end else if (cfg_op == OP_REDUCE_SUM || cfg_op == OP_REDUCE_MAX) begin
      inner_limit = cfg_axis == 0 ? cfg_in_d0 : (cfg_axis == 1 ? cfg_in_d1 : cfg_in_d2);
      if (cfg_in_rank == 1)
        activation_address0 = cfg_in0_base + inner_index;
      else if (cfg_in_rank == 2) begin
        if (cfg_axis == 0)
          activation_address0 = cfg_in0_base + inner_index * cfg_in_d1 + output_index;
        else
          activation_address0 = cfg_in0_base + output_index * cfg_in_d1 + inner_index;
      end else begin
        if (cfg_axis == 0)
          activation_address0 = cfg_in0_base + inner_index * cfg_in_d1 * cfg_in_d2 +
                                output_index;
        else if (cfg_axis == 1) begin
          output_coordinate0 = output_index / cfg_in_d2;
          output_coordinate2 = output_index % cfg_in_d2;
          activation_address0 = cfg_in0_base + output_coordinate0 * cfg_in_d1 * cfg_in_d2 +
                                inner_index * cfg_in_d2 + output_coordinate2;
        end else
          activation_address0 = cfg_in0_base + output_index * cfg_in_d2 + inner_index;
      end
    end else begin
      activation_address0 = cfg_in0_base + output_index;
      activation_address1 = cfg_in1_base + output_index;
    end

    if (state == S_MM_LOADA)
      activation_address0 = cfg_in0_base + mm_k_base + mm_load_count;
    if (state == S_MM_LOADB)
      weight_address = cfg_weight_base +
          (mm_n_base + mm_load_count % mm_n_size) * cfg_in0_elements +
          mm_k_base + mm_load_count / mm_n_size;
    if (state == S_MM_OUTPUT) begin
      activation_address1 = cfg_out_base + mm_n_base + mm_out_count;
      bias_address = cfg_bias_base + mm_n_base + mm_out_count;
    end

  end

  // Packing memory responses separately from address generation avoids a
  // false combinational address/data feedback path in Verilator.
  always @(*) begin
    depthwise_input_pack = 0;
    depthwise_weight_pack = 0;
    depthwise_bias_pack = 0;
    depthwise_lane_mask = 0;
    for (depthwise_pack_channel = 0;
         depthwise_pack_channel < DEPTHWISE_CHANNEL_LANES;
         depthwise_pack_channel = depthwise_pack_channel + 1) begin
      depthwise_lane_mask[depthwise_pack_channel] =
          depthwise_channel[depthwise_pack_channel] < cfg_out_d0;
      depthwise_bias_pack[depthwise_pack_channel*32 +: 32] = depthwise_output_valid
          ? depthwise_output_pack[depthwise_pack_channel*32 +: 32]
          : depthwise_bias_data[depthwise_pack_channel];
      for (depthwise_pack_tap = 0;
           depthwise_pack_tap < CONV_MAC_LANES;
           depthwise_pack_tap = depthwise_pack_tap + 1) begin
        depthwise_input_pack[
            (depthwise_pack_channel*CONV_MAC_LANES+depthwise_pack_tap)*8 +: 8] =
            depthwise_source_valid[depthwise_pack_channel][depthwise_pack_tap]
                ? depthwise_activation_data[depthwise_pack_channel][depthwise_pack_tap][7:0]
                : 8'sd0;
        depthwise_weight_pack[
            (depthwise_pack_channel*CONV_MAC_LANES+depthwise_pack_tap)*8 +: 8] =
            depthwise_tap_valid[depthwise_pack_channel][depthwise_pack_tap]
                ? depthwise_weight_data[depthwise_pack_channel][depthwise_pack_tap][7:0]
                : 8'sd0;
      end
    end
  end

  // Keep lane arithmetic out of the address block. Asynchronous tensor and
  // parameter memories feed these values from the generated addresses; a
  // separate block makes that one-way dependency explicit to lint and synthesis.
  always @(*) begin
    conv_next_value = inner_index == 0
        ? {{32{bias_data[31]}}, bias_data}
        : accumulator;
    for (datapath_lane = 0; datapath_lane < CONV_MAC_LANES;
         datapath_lane = datapath_lane + 1) begin
      if (conv_lane_valid[datapath_lane])
        conv_next_value = conv_next_value +
            $signed(conv_activation_data[datapath_lane]) *
            $signed(conv_weight_data[datapath_lane]);
    end
  end

  // Keep datapath transformation separate from address generation. This
  // prevents the asynchronous tensor read from forming a false address/data
  // combinational cycle in generated structural networks.
  always @(*) begin
    copy_transformed = tensor_result;
    case (cfg_op)
      OP_BATCH_NORM:
        copy_transformed = normalization_result;
      OP_PAD2D:
        copy_transformed = source_in_bounds ? activation_data0 : cfg_constant;
      OP_RELU, OP_RELU6, OP_LEAKY, OP_HARD_SWISH,
      OP_GELU, OP_SIGMOID, OP_TANH, OP_SILU:
        copy_transformed = activation_result;
      default: copy_transformed = tensor_result;
    endcase
  end

  task automatic finish_node;
    begin
      busy <= 0;
      done <= 1;
      state <= S_IDLE;
      output_index <= 0;
      inner_index <= 0;
      accumulator <= 0;
      depthwise_channel_base <= 0;
      depthwise_write_lane <= 0;
    end
  endtask

  // Delay completion until the final buffered write is accepted. This keeps
  // dependent nodes from observing an incomplete tensor after bank conflict.
  task automatic finish_after_write;
    begin
      finish_node();
      busy <= 1;
      done <= 0;
      write_completes_node <= 1;
    end
  endtask

  always @(posedge clk) begin
    if (reset) begin
      state <= S_IDLE;
      busy <= 0;
      done <= 0;
      output_index <= 0;
      inner_index <= 0;
      accumulator <= 0;
      mean_value <= 0;
      variance_value <= 0;
      denominator <= 1;
      mm_n_base <= 0;
      mm_k_base <= 0;
      mm_load_count <= 0;
      mm_out_count <= 0;
      depthwise_channel_base <= 0;
      depthwise_write_lane <= 0;
      write_valid <= 0;
      write_completes_node <= 0;
      write_address <= 0;
      write_data <= 0;
    end else begin
      done <= 0;
      if (write_valid && !write_ready) begin
        // write_valid/write_address/write_data form a one-entry elastic buffer.
        write_valid <= 1;
      end else begin
        if (write_valid && write_ready) begin
          write_valid <= 0;
          if (write_completes_node) begin
            busy <= 0;
            done <= 1;
            write_completes_node <= 0;
          end
        end
        if (!(write_valid && write_ready && write_completes_node)) begin
      if (state == S_IDLE) begin
        if (start) begin
          busy <= 1;
          write_completes_node <= 0;
          output_index <= 0;
          inner_index <= 0;
          accumulator <= 0;
          mean_value <= 0;
          variance_value <= 0;
          denominator <= 1;
          mm_n_base <= 0;
          mm_k_base <= 0;
          mm_load_count <= 0;
          mm_out_count <= 0;
          depthwise_channel_base <= 0;
          depthwise_write_lane <= 0;
          case (cfg_op)
            OP_LINEAR: state <= USE_MATMUL ? S_MM_CFG : S_MAC;
            OP_CONV, OP_POINT: state <= S_MAC;
            OP_DEPTH: state <= S_DEPTHWISE_MAC;
            OP_MAX_POOL, OP_AVG_POOL: state <= S_POOL;
            OP_GLOBAL_AVG, OP_REDUCE_MEAN, OP_REDUCE_SUM, OP_REDUCE_MAX: state <= S_REDUCE;
            OP_LAYER_NORM, OP_AFFINE_LAYER_NORM: state <= S_LN_SUM;
            OP_RMS_NORM: state <= S_LN_VARIANCE;
            OP_IDENTITY, OP_FLATTEN, OP_RESHAPE: state <= S_VIEW;
            default: state <= S_COPY;
          endcase
        end
      end else if (state == S_VIEW) begin
        finish_node();
      end else if (state == S_MAC) begin
        sample_value = source_in_bounds ? activation_data0 : 0;
        next_value = cfg_op == OP_LINEAR
            ? linear_next_value
            : conv_next_value;
        if (((cfg_op == OP_CONV || cfg_op == OP_POINT) &&
             inner_index + CONV_MAC_LANES >= inner_limit) ||
            (!(cfg_op == OP_CONV || cfg_op == OP_POINT) &&
             inner_index == inner_limit - 1)) begin
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          write_data <= cfg_fused_activation >= 0
              ? saturate_int8(fused_activation_result)
              : final_output_value;
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_after_write();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index +
              ((cfg_op == OP_CONV || cfg_op == OP_POINT)
                  ? CONV_MAC_LANES : 1);
        end
      end else if (state == S_DEPTHWISE_MAC) begin
        if (depthwise_input_valid && depthwise_input_ready)
          inner_index <= inner_index + CONV_MAC_LANES;
        if (depthwise_output_valid && inner_index >= inner_limit) begin
          depthwise_write_lane <= 0;
          state <= S_DEPTHWISE_WRITE;
        end
      end else if (state == S_DEPTHWISE_WRITE) begin
        if (depthwise_output_valid) begin
          write_valid <= 1;
          write_address <= cfg_out_base +
              (depthwise_channel_base + depthwise_write_lane) *
                  (cfg_out_d1 * cfg_out_d2) + output_index;
          write_data <= cfg_fused_activation >= 0
              ? saturate_int8(fused_activation_result)
              : final_output_value;
          if (depthwise_write_lane == DEPTHWISE_CHANNEL_LANES - 1 ||
              depthwise_channel_base + depthwise_write_lane == cfg_out_d0 - 1) begin
            depthwise_write_lane <= 0;
            inner_index <= 0;
            if (depthwise_channel_base + DEPTHWISE_CHANNEL_LANES >= cfg_out_d0) begin
              depthwise_channel_base <= 0;
              if (output_index == cfg_out_d1 * cfg_out_d2 - 1)
                finish_after_write();
              else begin
                output_index <= output_index + 1;
                state <= S_DEPTHWISE_MAC;
              end
            end else begin
              depthwise_channel_base <=
                  depthwise_channel_base + DEPTHWISE_CHANNEL_LANES;
              state <= S_DEPTHWISE_MAC;
            end
          end else begin
            depthwise_write_lane <= depthwise_write_lane + 1;
          end
        end
      end else if (state == S_COPY) begin
        write_valid <= 1;
        write_address <= cfg_out_base + output_index;
        transformed = copy_transformed;
        if (cfg_rq_multiplier_base >= 0)
          transformed = {{56{per_channel_requantized[7]}}, per_channel_requantized};
        write_data <= cfg_output_int32 ? transformed[31:0] : saturate_int8(transformed);
        if (output_index == cfg_out_elements - 1)
          finish_after_write();
        else
          output_index <= output_index + 1;
      end else if (state == S_POOL) begin
        if (inner_index == inner_limit - 1) begin
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          write_data <= saturate_int8(pool_result);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_after_write();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= pool_next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_REDUCE) begin
        if (inner_index == inner_limit - 1) begin
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          write_data <= cfg_output_int32
              ? reduction_result[31:0]
              : saturate_int8(reduction_result);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_after_write();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= reduction_next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_LN_SUM) begin
        next_value = normalization_sum_next;
        if (inner_index == inner_limit - 1) begin
          mean_value <= next_value / inner_limit;
          accumulator <= 0;
          variance_value <= 0;
          inner_index <= 0;
          state <= S_LN_VARIANCE;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_LN_VARIANCE) begin
        next_variance = normalization_variance_next;
        if (inner_index == inner_limit - 1) begin
          denominator <= integer_sqrt(next_variance / inner_limit) == 0
              ? 1
              : integer_sqrt(next_variance / inner_limit);
          variance_value <= 0;
          inner_index <= 0;
          state <= S_LN_OUTPUT;
        end else begin
          variance_value <= next_variance;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_LN_OUTPUT) begin
        transformed = normalization_result;
        write_valid <= 1;
        write_address <= cfg_out_base + output_index;
        write_data <= saturate_int8(transformed);
        if (output_index == cfg_out_elements - 1)
          finish_after_write();
        else begin
          output_index <= output_index + 1;
          if (output_index % inner_limit == inner_limit - 1) begin
            inner_index <= 0;
            accumulator <= 0;
            mean_value <= 0;
            variance_value <= 0;
            state <= cfg_op == OP_RMS_NORM ? S_LN_VARIANCE : S_LN_SUM;
          end
        end
      end else if (state == S_MM_CFG) begin
        if (mm_cfg_ready) begin
          mm_load_count <= 0;
          state <= S_MM_LOADA;
        end
      end else if (state == S_MM_LOADA) begin
        if (mm_a_ready) begin
          if (mm_load_count == mm_k_size - 1) begin
            mm_load_count <= 0;
            state <= S_MM_LOADB;
          end else
            mm_load_count <= mm_load_count + 1;
        end
      end else if (state == S_MM_LOADB) begin
        if (mm_b_ready) begin
          if (mm_load_count == mm_k_size * mm_n_size - 1) begin
            mm_load_count <= 0;
            state <= S_MM_START;
          end else
            mm_load_count <= mm_load_count + 1;
        end
      end else if (state == S_MM_START) begin
        if (mm_start_ready) begin
          mm_out_count <= 0;
          state <= S_MM_OUTPUT;
        end
      end else if (state == S_MM_OUTPUT) begin
        if (mm_c_valid) begin
          next_value = mm_c_data +
              (mm_k_base == 0 ? bias_data : activation_data1);
          write_valid <= 1;
          write_address <= cfg_out_base + mm_n_base + mm_out_count;
          write_data <= mm_k_base + mm_k_size == cfg_in0_elements
              ? (cfg_fused_activation >= 0
                  ? saturate_int8(fused_activation_result)
                  : final_output_value)
              : next_value[31:0];
          if (mm_out_count == mm_n_size - 1) begin
            mm_out_count <= 0;
            if (mm_k_base + mm_k_size < cfg_in0_elements) begin
              mm_k_base <= mm_k_base + mm_k_size;
              state <= S_MM_CFG;
            end else if (mm_n_base + mm_n_size < cfg_out_elements) begin
              mm_k_base <= 0;
              mm_n_base <= mm_n_base + mm_n_size;
              state <= S_MM_CFG;
            end else
              finish_after_write();
          end else
            mm_out_count <= mm_out_count + 1;
        end
      end
        end
      end
    end
  end
endmodule
/* verilator lint_on BLKSEQ */
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
