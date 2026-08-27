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
  parameter integer USE_MATMUL = 0
) (
  input  wire                     clk,
  input  wire                     reset,
  input  wire                     start,
  output reg                      busy,
  output reg                      done,

  input  wire signed [31:0]       cfg_op,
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
  input  wire signed [31:0]       cfg_weight_base,
  input  wire signed [31:0]       cfg_bias_base,
  input  wire signed [31:0]       cfg_shift_base,
  input  wire                     cfg_output_int32,

  output reg         [31:0]       activation_address0,
  input  wire signed [31:0]       activation_data0,
  output reg         [31:0]       activation_address1,
  input  wire signed [31:0]       activation_data1,
  output reg         [31:0]       weight_address,
  input  wire signed [31:0]       weight_data,
  output reg         [31:0]       bias_address,
  input  wire signed [31:0]       bias_data,
  output reg         [31:0]       shift_address,
  input  wire        [5:0]        requant_shift,
  output wire        [7:0]        gelu_index,
  input  wire signed [7:0]        gelu_data,

  output reg                      write_valid,
  output reg         [31:0]       write_address,
  output reg signed  [31:0]       write_data
);
  localparam integer OP_CONV = 1;
  localparam integer OP_DEPTH = 2;
  localparam integer OP_POINT = 3;
  localparam integer OP_IDENTITY = 4;
  localparam integer OP_RELU = 5;
  localparam integer OP_RELU6 = 6;
  localparam integer OP_LEAKY = 7;
  localparam integer OP_HARD_SWISH = 8;
  localparam integer OP_GELU = 9;
  localparam integer OP_MAX_POOL = 10;
  localparam integer OP_AVG_POOL = 11;
  localparam integer OP_GLOBAL_AVG = 12;
  localparam integer OP_FLATTEN = 13;
  localparam integer OP_LINEAR = 14;
  localparam integer OP_LAYER_NORM = 15;
  localparam integer OP_RESHAPE = 16;
  localparam integer OP_CONCAT = 25;
  localparam integer OP_BATCH_NORM = 26;
  localparam integer OP_SIGMOID = 27;
  localparam integer OP_TANH = 28;
  localparam integer OP_SILU = 29;
  localparam integer OP_TENSOR_MUL = 30;
  localparam integer OP_TENSOR_MAX = 31;
  localparam integer OP_TENSOR_MIN = 32;
  localparam integer OP_REDUCE_SUM = 33;
  localparam integer OP_REDUCE_MAX = 34;
  localparam integer OP_PAD2D = 35;
  localparam integer OP_SLICE = 36;
  localparam integer OP_RESIZE = 37;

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
  integer mm_n_base;
  integer mm_k_base;
  integer mm_load_count;
  integer mm_out_count;
  integer mm_n_size;
  integer mm_k_size;
  reg source_in_bounds;
  reg signed [63:0] accumulator;
  reg signed [63:0] mean_value;
  reg signed [63:0] variance_value;
  reg signed [31:0] denominator;
  reg signed [63:0] sample_value;
  reg signed [63:0] next_value;
  reg signed [63:0] transformed;
  reg signed [63:0] copy_transformed;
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

  generate
    if (USE_MATMUL) begin : gen_linear_matrix_engine
      MatMulEngine #(
        .ROWS(ARRAY_M), .COLS(ARRAY_N), .MAX_K(ARRAY_MAX_K)
      ) matrix_engine (
        .clk(clk), .reset(reset),
        .cfg_valid(mm_cfg_valid), .cfg_ready(mm_cfg_ready),
        .cfg_m(4'd1), .cfg_n(mm_n_size[3:0]), .cfg_k(mm_k_size[6:0]),
        .a_valid(mm_a_valid), .a_ready(mm_a_ready),
        .a_data(activation_data0[7:0]),
        .b_valid(mm_b_valid), .b_ready(mm_b_ready),
        .b_data(weight_data[7:0]),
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

  always @(*) begin
    activation_address0 = cfg_in0_base;
    activation_address1 = cfg_in1_base;
    weight_address = cfg_weight_base < 0 ? 0 : cfg_weight_base;
    bias_address = cfg_bias_base < 0 ? 0 : cfg_bias_base;
    shift_address = cfg_shift_base < 0 ? 0 : cfg_shift_base;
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
    end else if (cfg_op == OP_CONV || cfg_op == OP_DEPTH || cfg_op == OP_POINT) begin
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
    end else if (cfg_op == OP_GLOBAL_AVG) begin
      inner_limit = cfg_in0_elements / cfg_out_elements;
      activation_address0 = cfg_in0_base + output_index * inner_limit + inner_index;
    end else if (cfg_op == OP_LAYER_NORM) begin
      inner_limit = cfg_in0_elements;
      group_start = (output_index / inner_limit) * inner_limit;
      if (state == S_LN_SUM || state == S_LN_VARIANCE)
        activation_address0 = cfg_in0_base + group_start + inner_index;
      else
        activation_address0 = cfg_in0_base + output_index;
    end else if (cfg_op == OP_CONCAT) begin
      if (output_index < cfg_in0_elements)
        activation_address0 = cfg_in0_base + output_index;
      else
        activation_address0 = cfg_in1_base + output_index - cfg_in0_elements;
    end else if (cfg_op == OP_BATCH_NORM) begin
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

  // Keep datapath transformation separate from address generation. This
  // prevents the asynchronous tensor read from forming a false address/data
  // combinational cycle in generated structural networks.
  always @(*) begin
    copy_transformed = activation_data0;
    case (cfg_op)
      OP_RELU: copy_transformed = activation_data0 < 0 ? 0 : activation_data0;
      OP_RELU6: copy_transformed = activation_data0 < 0
          ? 0
          : (activation_data0 > cfg_parameter ? cfg_parameter : activation_data0);
      OP_LEAKY: copy_transformed = activation_data0 < 0
          ? round_div(activation_data0 * cfg_parameter, 128)
          : activation_data0;
      OP_HARD_SWISH: copy_transformed = activation_data0 <= -48
          ? 0
          : (activation_data0 >= 48
                ? activation_data0
                : round_div(activation_data0 * (activation_data0 + 48), 96));
      OP_GELU, OP_SIGMOID, OP_TANH, OP_SILU: copy_transformed = gelu_data;
      OP_TENSOR_MUL: begin
        copy_transformed = activation_data0 * activation_data1;
        if (cfg_rq_multiplier > 0)
          copy_transformed = round_div(
              copy_transformed * cfg_rq_multiplier, 64'sd1 <<< cfg_rq_right_shift);
        else if (cfg_rq_divisor > 0)
          copy_transformed = round_div(copy_transformed, cfg_rq_divisor);
        else if (cfg_shift_base >= 0)
          copy_transformed = round_div(copy_transformed, 64'sd1 <<< requant_shift);
      end
      OP_TENSOR_MAX:
        copy_transformed = activation_data0 > activation_data1 ? activation_data0 : activation_data1;
      OP_TENSOR_MIN:
        copy_transformed = activation_data0 < activation_data1 ? activation_data0 : activation_data1;
      OP_BATCH_NORM:
        copy_transformed = round_div(
            activation_data0 * weight_data + bias_data, 64'sd1 <<< requant_shift);
      OP_PAD2D:
        copy_transformed = source_in_bounds ? activation_data0 : cfg_constant;
      default: copy_transformed = activation_data0;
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
      write_valid <= 0;
      write_address <= 0;
      write_data <= 0;
    end else begin
      done <= 0;
      write_valid <= 0;
      if (state == S_IDLE) begin
        if (start) begin
          busy <= 1;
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
          case (cfg_op)
            OP_LINEAR: state <= USE_MATMUL ? S_MM_CFG : S_MAC;
            OP_CONV, OP_DEPTH, OP_POINT: state <= S_MAC;
            OP_MAX_POOL, OP_AVG_POOL: state <= S_POOL;
            OP_GLOBAL_AVG, OP_REDUCE_SUM, OP_REDUCE_MAX: state <= S_REDUCE;
            OP_LAYER_NORM: state <= S_LN_SUM;
            OP_IDENTITY, OP_FLATTEN, OP_RESHAPE: state <= S_VIEW;
            default: state <= S_COPY;
          endcase
        end
      end else if (state == S_VIEW) begin
        finish_node();
      end else if (state == S_MAC) begin
        sample_value = source_in_bounds ? activation_data0 : 0;
        next_value = (inner_index == 0 ? bias_data : accumulator) +
                     sample_value * weight_data;
        if (inner_index == inner_limit - 1) begin
          transformed = next_value;
          if (cfg_shift_base >= 0)
            transformed = round_div(transformed, 64'sd1 <<< requant_shift);
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          write_data <= cfg_output_int32 ? transformed[31:0] : saturate_int8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_COPY) begin
        write_valid <= 1;
        write_address <= cfg_out_base + output_index;
        write_data <= cfg_output_int32 ? copy_transformed[31:0] : saturate_int8(copy_transformed);
        if (output_index == cfg_out_elements - 1)
          finish_node();
        else
          output_index <= output_index + 1;
      end else if (state == S_POOL) begin
        sample_value = source_in_bounds ? activation_data0
                                        : (cfg_op == OP_AVG_POOL ? 0 : -128);
        next_value = cfg_op == OP_MAX_POOL
            ? ((inner_index == 0 || sample_value > accumulator) ? sample_value : accumulator)
            : accumulator + sample_value;
        if (inner_index == inner_limit - 1) begin
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          write_data <= saturate_int8(
              cfg_op == OP_AVG_POOL ? round_div(next_value, inner_limit) : next_value);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_REDUCE) begin
        next_value = cfg_op == OP_REDUCE_MAX
            ? ((inner_index == 0 || activation_data0 > accumulator)
                  ? activation_data0 : accumulator)
            : accumulator + activation_data0;
        if (inner_index == inner_limit - 1) begin
          write_valid <= 1;
          write_address <= cfg_out_base + output_index;
          transformed = cfg_op == OP_GLOBAL_AVG ? round_div(next_value, inner_limit) : next_value;
          write_data <= cfg_output_int32 ? transformed[31:0] : saturate_int8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == cfg_out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end else if (state == S_LN_SUM) begin
        next_value = accumulator + activation_data0;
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
        difference = activation_data0 - mean_value;
        next_variance = variance_value + difference * difference;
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
        difference = activation_data0 - mean_value;
        transformed = difference * 16 / denominator;
        write_valid <= 1;
        write_address <= cfg_out_base + output_index;
        write_data <= saturate_int8(transformed);
        if (output_index == cfg_out_elements - 1)
          finish_node();
        else begin
          output_index <= output_index + 1;
          if (output_index % inner_limit == inner_limit - 1) begin
            inner_index <= 0;
            accumulator <= 0;
            state <= S_LN_SUM;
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
          transformed = next_value;
          if (mm_k_base + mm_k_size == cfg_in0_elements && cfg_shift_base >= 0)
            transformed = round_div(transformed, 64'sd1 <<< requant_shift);
          write_valid <= 1;
          write_address <= cfg_out_base + mm_n_base + mm_out_count;
          write_data <= mm_k_base + mm_k_size == cfg_in0_elements
              ? (cfg_output_int32 ? transformed[31:0] : saturate_int8(transformed))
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
              finish_node();
          end else
            mm_out_count <= mm_out_count + 1;
        end
      end
    end
  end
endmodule
/* verilator lint_on BLKSEQ */
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
