// Arithmetic temporaries use blocking assignment inside the clocked executor;
// architectural state remains nonblocking.
/* verilator lint_off BLKSEQ */
// SystemVerilog-native schema-v2 DAG executor. Activations use a lifetime-
// allocated word arena; parameters use per-tensor implicit stream counters.
module OpenAccelNetwork (
  input  wire               clk,
  input  wire               reset,
  input  wire               enable,
  input  wire               param_valid,
  output reg                param_ready,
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
  // Executor states. Matrix operations use the final five states to drive the
  // reusable MatMulEngine through configuration, loading, execution, and drain.
  localparam S_INPUT = 0, S_DISPATCH = 1, S_MAC = 2, S_COPY = 3, S_POOL = 4, S_REDUCE = 5,
            S_LNSUM = 6, S_LNVAR = 7, S_LNOUT = 8, S_SMAXMAX = 9, S_SMAXSUM = 10, S_SMAXOUT = 11,
            S_SCORE = 12, S_CLASS = 13, S_MM_CFG = 14, S_MM_LOADA = 15, S_MM_LOADB = 16,
            S_MM_START = 17, S_MM_OUTPUT = 18;
  // These opcode values are the hardware ABI emitted by sw/runtime/ir.py.
  localparam OP_CONV = 1, OP_DEPTH = 2, OP_POINT = 3, OP_ID = 4, OP_RELU = 5, OP_RELU6 = 6,
            OP_LEAKY = 7, OP_HSWISH = 8, OP_GELU = 9, OP_MAXPOOL = 10, OP_AVGPOOL = 11, OP_GAP = 12,
            OP_FLATTEN = 13, OP_LINEAR = 14, OP_LN = 15, OP_RESHAPE = 16, OP_PERMUTE = 17,
            OP_ADD = 18, OP_PADD = 19, OP_MATMUL = 20, OP_REQUANT = 21, OP_SOFTMAX = 22,
            OP_MEAN = 23, OP_LNAFFINE = 24, OP_CONCAT = 25, OP_BATCHNORM = 26,
            OP_SIGMOID = 27, OP_TANH = 28, OP_SILU = 29, OP_MUL = 30, OP_MAX = 31,
            OP_MIN = 32, OP_REDUCE_SUM = 33, OP_REDUCE_MAX = 34, OP_PAD2D = 35,
            OP_SLICE = 36, OP_RESIZE = 37;
  reg signed [31:0] arena [0:OA_ARENA_WORDS - 1];
  reg signed [31:0] parameters [0:OA_PARAM_ELEMENTS - 1];
  reg [31:0] parameter_count [0:OA_PARAM_COUNT - 1];
  integer state, node_index, input_count, output_index, inner_index;
  reg signed [63:0] accumulator, sum_value, mean_value, variance_value;
  reg [31:0] denominator;
  reg signed [31:0] best_score;
  reg [15:0] best_class;
  integer i, in0, in1, outt, in_base, in1_base, out_base, out_elements, in_elements, rank, axis,
      inner_limit, source_index, source2_index, parameter_index, bias_index;
  integer oc, orow, ocol, ic, kr, kc, group_in, group_out, local_channel, batch_index, m_index,
      n_index, k_limit, source_row, source_col, channel_index;
  integer coord [0:3];
  integer scoord [0:3];
  integer out_rank;
  integer mm_batch, mm_m_base, mm_n_base, mm_k_base, mm_load_count, mm_out_count;
  integer mm_batches, mm_total_m, mm_total_n, mm_m_size, mm_n_size, mm_k_size, mm_output_index,
      mm_output_n;
  reg parameters_full;
  reg source_in_bounds;
  reg signed [63:0] next_value, transformed, difference, next_variance;
  reg signed [31:0] sample, sample2;
  reg [63:0] exponent_sum;
  reg signed [31:0] row_max;
  wire mm_cfg_valid, mm_cfg_ready, mm_a_valid, mm_a_ready, mm_b_valid, mm_b_ready, mm_start_valid,
      mm_start_ready, mm_c_valid;
  wire signed [7:0] mm_a_data, mm_b_data;
  wire signed [31:0] mm_c_data;
  wire mm_c_ready;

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

  function automatic integer flat4(
    input integer tensor_id,
    input integer coordinate_0,
    input integer coordinate_1,
    input integer coordinate_2,
    input integer coordinate_3
  );
    begin
      case (OA_T_RANK[tensor_id])
        1: flat4 = coordinate_0;
        2: flat4 = coordinate_0 * OA_T_D1[tensor_id] + coordinate_1;
        3: flat4 = (coordinate_0 * OA_T_D1[tensor_id] + coordinate_1) *
                   OA_T_D2[tensor_id] + coordinate_2;
        default: flat4 = ((coordinate_0 * OA_T_D1[tensor_id] + coordinate_1) *
                          OA_T_D2[tensor_id] + coordinate_2) * OA_T_D3[tensor_id] +
                         coordinate_3;
      endcase
    end
  endfunction

  function automatic integer dim4(input integer tensor_id, input integer selected);
    begin
      case (selected)
        0: dim4 = OA_T_D0[tensor_id];
        1: dim4 = OA_T_D1[tensor_id];
        2: dim4 = OA_T_D2[tensor_id];
        default: dim4 = OA_T_D3[tensor_id];
      endcase
    end
  endfunction

  task automatic decode_flat(
    input integer tensor_id,
    input integer index,
    output integer coordinate_0,
    output integer coordinate_1,
    output integer coordinate_2,
    output integer coordinate_3
  );
    begin
      coordinate_0 = 0;
      coordinate_1 = 0;
      coordinate_2 = 0;
      coordinate_3 = 0;
      case (OA_T_RANK[tensor_id])
        1: coordinate_0 = index;
        2: begin
          coordinate_0 = index / OA_T_D1[tensor_id];
          coordinate_1 = index % OA_T_D1[tensor_id];
        end
        3: begin
          coordinate_0 = index / (OA_T_D1[tensor_id] * OA_T_D2[tensor_id]);
          coordinate_1 = (index / OA_T_D2[tensor_id]) % OA_T_D1[tensor_id];
          coordinate_2 = index % OA_T_D2[tensor_id];
        end
        default: begin
          coordinate_0 = index /
              (OA_T_D1[tensor_id] * OA_T_D2[tensor_id] * OA_T_D3[tensor_id]);
          coordinate_1 = (index / (OA_T_D2[tensor_id] * OA_T_D3[tensor_id])) %
                         OA_T_D1[tensor_id];
          coordinate_2 = (index / OA_T_D3[tensor_id]) % OA_T_D2[tensor_id];
          coordinate_3 = index % OA_T_D3[tensor_id];
        end
      endcase
    end
  endtask

  task automatic finish_node;
    begin
      output_index <= 0;
      inner_index <= 0;
      accumulator <= 0;
      sum_value <= 0;
      if (node_index == OA_NODE_COUNT - 1) begin
        state <= S_SCORE;
        best_score <= -32'sh80000000;
        best_class <= 0;
      end else begin
        node_index <= node_index + 1;
        state <= S_DISPATCH;
      end
    end
  endtask

  MatMulEngine matrix_engine (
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
  assign mm_a_data =
      OA_OP[node_index] == OP_LINEAR
          ? $signed(
                arena[in_base +
                      ((mm_batch * mm_total_m) + mm_m_base + mm_load_count / mm_k_size) * k_limit +
                      mm_k_base + mm_load_count % mm_k_size] [7:0])
          : (OA_T_RANK[in0] == 3
                ? (OA_TRANSPOSE_A[node_index]
                        ? $signed(arena[in_base + mm_batch * OA_T_D1[in0] * OA_T_D2[in0] +
                                        (mm_k_base + mm_load_count % mm_k_size) * OA_T_D2[in0] +
                                        mm_m_base + mm_load_count / mm_k_size] [7:0])
                        : $signed(arena[in_base + mm_batch * OA_T_D1[in0] * OA_T_D2[in0] +
                                        (mm_m_base + mm_load_count / mm_k_size) * OA_T_D2[in0] +
                                        mm_k_base + mm_load_count % mm_k_size] [7:0]))
                : (OA_TRANSPOSE_A[node_index]
                        ? $signed(
                              arena[in_base + (mm_k_base + mm_load_count % mm_k_size) * OA_T_D1[in0] +
                                    mm_m_base + mm_load_count / mm_k_size] [7:0])
                        : $signed(
                              arena[in_base + (mm_m_base + mm_load_count / mm_k_size) * OA_T_D1[in0] +
                                    mm_k_base + mm_load_count % mm_k_size] [7:0])));
  assign mm_b_data =
      OA_OP[node_index] == OP_LINEAR
          ? $signed(
                parameters[OA_WEIGHT[node_index] + (mm_n_base + mm_load_count % mm_n_size) * k_limit +
                          mm_k_base + mm_load_count / mm_n_size] [7:0])
          : (OA_T_RANK[in1] == 3
                ? (OA_TRANSPOSE_B[node_index]
                        ? $signed(arena[in1_base + mm_batch * OA_T_D1[in1] * OA_T_D2[in1] +
                                        (mm_n_base + mm_load_count % mm_n_size) * OA_T_D2[in1] +
                                        mm_k_base + mm_load_count / mm_n_size] [7:0])
                        : $signed(arena[in1_base + mm_batch * OA_T_D1[in1] * OA_T_D2[in1] +
                                        (mm_k_base + mm_load_count / mm_n_size) * OA_T_D2[in1] +
                                        mm_n_base + mm_load_count % mm_n_size] [7:0]))
                : (OA_TRANSPOSE_B[node_index]
                        ? $signed(arena[in1_base +
                                        (mm_n_base + mm_load_count % mm_n_size) * OA_T_D1[in1] +
                                        mm_k_base + mm_load_count / mm_n_size] [7:0])
                        : $signed(arena[in1_base +
                                        (mm_k_base + mm_load_count / mm_n_size) * OA_T_D1[in1] +
                                        mm_n_base + mm_load_count % mm_n_size] [7:0])));

  // Decode the current IR node into tensor offsets, loop limits, and source
  // addresses. Defaults prevent inferred latches for inactive node types.
  always @(*) begin
    parameters_full = 1;
    for (i = 0; i < OA_PARAM_COUNT; i = i + 1)
      if (parameter_count[i] != OA_P_COUNT[i])
        parameters_full = 0;

    param_ready = 0;
    if (state == S_INPUT && input_count == 0 && param_id < OA_PARAM_COUNT &&
        parameter_count[param_id] < OA_P_COUNT[param_id])
      param_ready = 1;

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
    source_row = 0;
    source_col = 0;
    source_in_bounds = 1;
    oc = 0;
    orow = 0;
    ocol = 0;
    ic = 0;
    kr = 0;
    kc = 0;
    group_in = 1;
    group_out = 1;
    local_channel = 0;
    batch_index = 0;
    m_index = 0;
    n_index = 0;
    k_limit = 1;
    channel_index = 0;
    axis = 0;
    out_rank = 1;

    // Matrix-engine defaults describe a single 1x1x1 tile.
    mm_batches = 1;
    mm_total_m = 1;
    mm_total_n = 1;
    mm_m_size = 1;
    mm_n_size = 1;
    mm_k_size = 1;
    mm_output_index = 0;
    mm_output_n = 0;

    for (i = 0; i < 4; i = i + 1) begin
      coord[i] = 0;
      scoord[i] = 0;
    end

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
      out_rank = OA_T_RANK[outt];

      // Weighted operators.
      if (OA_OP[node_index] == OP_LINEAR) begin
        k_limit = OA_T_D0[in0];
        if (OA_T_RANK[in0] > 1)
          k_limit = OA_T_RANK[in0] == 2
              ? OA_T_D1[in0]
              : (OA_T_RANK[in0] == 3 ? OA_T_D2[in0] : OA_T_D3[in0]);
        inner_limit = k_limit;
        source_index =
            in_base + (output_index / OA_OUT_FEATURES[node_index]) * k_limit + inner_index;
        parameter_index = OA_WEIGHT[node_index] +
                          (output_index % OA_OUT_FEATURES[node_index]) * k_limit + inner_index;
        bias_index = OA_BIAS[node_index] + output_index % OA_OUT_FEATURES[node_index];
      end else if (OA_OP[node_index] == OP_CONV || OA_OP[node_index] == OP_DEPTH ||
                   OA_OP[node_index] == OP_POINT) begin
        group_in = OA_T_D0[in0] / OA_GROUPS[node_index];
        group_out = OA_T_D0[outt] / OA_GROUPS[node_index];
        inner_limit = group_in * OA_KH[node_index] * OA_KW[node_index];
        oc = output_index / (OA_T_D1[outt] * OA_T_D2[outt]);
        orow = (output_index / OA_T_D2[outt]) % OA_T_D1[outt];
        ocol = output_index % OA_T_D2[outt];
        local_channel = inner_index / (OA_KH[node_index] * OA_KW[node_index]);
        kr = (inner_index / OA_KW[node_index]) % OA_KH[node_index];
        kc = inner_index % OA_KW[node_index];
        ic = (oc / group_out) * group_in + local_channel;
        source_row = orow * OA_SH[node_index] + kr * OA_DH[node_index] - OA_PH[node_index];
        source_col = ocol * OA_SW[node_index] + kc * OA_DW[node_index] - OA_PW[node_index];
        source_in_bounds = source_row >= 0 && source_row < OA_T_D1[in0] &&
                           source_col >= 0 && source_col < OA_T_D2[in0];
        if (source_in_bounds)
          source_index = in_base + ic * OA_T_D1[in0] * OA_T_D2[in0] +
                         source_row * OA_T_D2[in0] + source_col;
        parameter_index = OA_WEIGHT[node_index] + oc * inner_limit + inner_index;
        bias_index = OA_BIAS[node_index] + oc;
      end else if (OA_OP[node_index] == OP_MATMUL) begin
        if (OA_T_RANK[outt] == 3) begin
          batch_index = output_index / (OA_T_D1[outt] * OA_T_D2[outt]);
          m_index = (output_index / OA_T_D2[outt]) % OA_T_D1[outt];
          n_index = output_index % OA_T_D2[outt];
          k_limit = OA_TRANSPOSE_A[node_index] ? OA_T_D1[in0] : OA_T_D2[in0];
          source_index = in_base + batch_index * OA_T_D1[in0] * OA_T_D2[in0] +
                         (OA_TRANSPOSE_A[node_index]
                              ? inner_index * OA_T_D2[in0] + m_index
                              : m_index * OA_T_D2[in0] + inner_index);
          source2_index = in1_base + batch_index * OA_T_D1[in1] * OA_T_D2[in1] +
                          (OA_TRANSPOSE_B[node_index]
                               ? n_index * OA_T_D2[in1] + inner_index
                               : inner_index * OA_T_D2[in1] + n_index);
        end else begin
          m_index = output_index / OA_T_D1[outt];
          n_index = output_index % OA_T_D1[outt];
          k_limit = OA_TRANSPOSE_A[node_index] ? OA_T_D0[in0] : OA_T_D1[in0];
          source_index = in_base +
                         (OA_TRANSPOSE_A[node_index]
                              ? inner_index * OA_T_D1[in0] + m_index
                              : m_index * OA_T_D1[in0] + inner_index);
          source2_index = in1_base +
                          (OA_TRANSPOSE_B[node_index]
                               ? n_index * OA_T_D1[in1] + inner_index
                               : inner_index * OA_T_D1[in1] + n_index);
        end
        inner_limit = k_limit;

      // Pooling and reduction operators.
      end else if (OA_OP[node_index] == OP_MAXPOOL || OA_OP[node_index] == OP_AVGPOOL) begin
        inner_limit = OA_KH[node_index] * OA_KW[node_index];
        oc = output_index / (OA_T_D1[outt] * OA_T_D2[outt]);
        orow = (output_index / OA_T_D2[outt]) % OA_T_D1[outt];
        ocol = output_index % OA_T_D2[outt];
        kr = inner_index / OA_KW[node_index];
        kc = inner_index % OA_KW[node_index];
        source_row = orow * OA_SH[node_index] + kr - OA_PH[node_index];
        source_col = ocol * OA_SW[node_index] + kc - OA_PW[node_index];
        source_in_bounds = source_row >= 0 && source_row < OA_T_D1[in0] &&
                           source_col >= 0 && source_col < OA_T_D2[in0];
        if (source_in_bounds)
          source_index = in_base + oc * OA_T_D1[in0] * OA_T_D2[in0] +
                         source_row * OA_T_D2[in0] + source_col;
      end else if (OA_OP[node_index] == OP_GAP) begin
        inner_limit = OA_T_D1[in0] * OA_T_D2[in0];
        source_index = in_base + output_index * inner_limit + inner_index;
      end else if (OA_OP[node_index] == OP_MEAN || OA_OP[node_index] == OP_REDUCE_SUM ||
                   OA_OP[node_index] == OP_REDUCE_MAX) begin
        axis = OA_AXIS[node_index];
        inner_limit = axis == 0
            ? OA_T_D0[in0]
            : (axis == 1 ? OA_T_D1[in0] : (axis == 2 ? OA_T_D2[in0] : OA_T_D3[in0]));
        decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
        for (i = 0; i < 4; i = i + 1)
          scoord[i] = i < axis ? coord[i] : (i == axis ? inner_index : coord[i - 1]);
        source_index = in_base + flat4(in0, scoord[0], scoord[1], scoord[2], scoord[3]);

      // Elementwise and layout-only operators.
      end else begin
        source_index = in_base + output_index;
        if (in1 >= 0)
          source2_index = in1_base + output_index;
        if (OA_OP[node_index] == OP_LN || OA_OP[node_index] == OP_LNAFFINE ||
            OA_OP[node_index] == OP_SOFTMAX)
          inner_limit = OA_T_RANK[in0] == 1
              ? OA_T_D0[in0]
              : (OA_T_RANK[in0] == 2
                     ? OA_T_D1[in0]
                     : (OA_T_RANK[in0] == 3 ? OA_T_D2[in0] : OA_T_D3[in0]));

        if (OA_OP[node_index] == OP_PERMUTE) begin
          decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
          scoord[OA_PERM0[node_index]] = coord[0];
          scoord[OA_PERM1[node_index]] = coord[1];
          if (out_rank > 2)
            scoord[OA_PERM2[node_index]] = coord[2];
          if (out_rank > 3)
            scoord[OA_PERM3[node_index]] = coord[3];
          source_index = in_base + flat4(in0, scoord[0], scoord[1], scoord[2], scoord[3]);
        end else if (OA_OP[node_index] == OP_CONCAT) begin
          axis = OA_AXIS[node_index];
          decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
          for (i = 0; i < 4; i = i + 1)
            scoord[i] = coord[i];
          if (coord[axis] < dim4(in0, axis))
            source_index = in_base + flat4(in0, scoord[0], scoord[1], scoord[2], scoord[3]);
          else begin
            scoord[axis] = coord[axis] - dim4(in0, axis);
            source_index = in1_base + flat4(in1, scoord[0], scoord[1], scoord[2], scoord[3]);
          end
        end else if (OA_OP[node_index] == OP_BATCHNORM) begin
          channel_index = output_index / (OA_T_D1[outt] * OA_T_D2[outt]);
          parameter_index = OA_MULTIPLIER[node_index] + channel_index;
          bias_index = OA_BIAS[node_index] + channel_index;
        end else if (OA_OP[node_index] == OP_PAD2D) begin
          decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
          source_row = coord[1] - OA_PAD0[node_index];
          source_col = coord[2] - OA_PAD2[node_index];
          source_in_bounds = source_row >= 0 && source_row < OA_T_D1[in0] &&
                             source_col >= 0 && source_col < OA_T_D2[in0];
          if (source_in_bounds)
            source_index = in_base + coord[0] * OA_T_D1[in0] * OA_T_D2[in0] +
                           source_row * OA_T_D2[in0] + source_col;
        end else if (OA_OP[node_index] == OP_SLICE) begin
          decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
          scoord[0] = OA_START0[node_index] + coord[0] * OA_STEP0[node_index];
          scoord[1] = OA_START1[node_index] + coord[1] * OA_STEP1[node_index];
          scoord[2] = OA_START2[node_index] + coord[2] * OA_STEP2[node_index];
          scoord[3] = OA_START3[node_index] + coord[3] * OA_STEP3[node_index];
          source_index = in_base + flat4(in0, scoord[0], scoord[1], scoord[2], scoord[3]);
        end else if (OA_OP[node_index] == OP_RESIZE) begin
          decode_flat(outt, output_index, coord[0], coord[1], coord[2], coord[3]);
          source_index = in_base + flat4(
              in0, coord[0], coord[1] / OA_SCALE_H[node_index],
              coord[2] / OA_SCALE_W[node_index], 0);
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
      mm_k_size = (k_limit - mm_k_base) < OA_ARRAY_MAX_K
          ? (k_limit - mm_k_base)
          : OA_ARRAY_MAX_K;
      mm_output_n = mm_n_base + mm_out_count % mm_n_size;
      mm_output_index =
          (mm_batch * mm_total_m + mm_m_base + mm_out_count / mm_n_size) * mm_total_n +
          mm_output_n;
    end
  end

  assign input_ready = state == S_INPUT && parameters_full && enable && !param_valid;
  assign score_valid = state == S_SCORE;
  assign score_index = output_index [15:0];
  assign score_data = arena[OA_T_OFF[OA_OUTPUT_TENSOR] + output_index];
  assign class_valid = state == S_CLASS;
  assign class_data = best_class;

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
      best_score <= -32'sh80000000;
      best_class <= 0;
      mm_batch <= 0;
      mm_m_base <= 0;
      mm_n_base <= 0;
      mm_k_base <= 0;
      mm_load_count <= 0;
      mm_out_count <= 0;
      for (i = 0; i < OA_PARAM_COUNT; i = i + 1)
        parameter_count[i] <= 0;
    end else case (state)
      S_INPUT: begin
        if (param_valid && param_ready) begin
          if (OA_P_WIDTH[param_id] == 1)
            parameters[OA_P_BASE[param_id] + parameter_count[param_id]] <= OA_P_SIGNED[param_id]
                ? $signed(param_data[7:0])
                : $signed({24'd0, param_data[7:0]});
          else
            parameters[OA_P_BASE[param_id] + parameter_count[param_id]] <= param_data;
          parameter_count[param_id] <= parameter_count[param_id] + 1;
        end else if (input_valid && input_ready) begin
          arena[OA_T_OFF[0] + input_count] <= $signed(input_data);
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
        variance_value <= 0;
        mm_batch <= 0;
        mm_m_base <= 0;
        mm_n_base <= 0;
        mm_k_base <= 0;
        mm_load_count <= 0;
        mm_out_count <= 0;
        case (OA_OP[node_index])
          OP_LINEAR, OP_MATMUL: state <= S_MM_CFG;
          OP_CONV, OP_DEPTH, OP_POINT: state <= S_MAC;
          OP_MAXPOOL, OP_AVGPOOL: state <= S_POOL;
          OP_GAP, OP_MEAN, OP_REDUCE_SUM, OP_REDUCE_MAX: state <= S_REDUCE;
          OP_LN, OP_LNAFFINE: state <= S_LNSUM;
          OP_SOFTMAX: state <= S_SMAXMAX;
          default: state <= S_COPY;
        endcase
      end

      // Convolution family: one signed MAC per cycle.
      S_MAC: begin
        sample = source_in_bounds ? arena[source_index] : 0;
        sample2 = OA_OP[node_index] == OP_MATMUL ? arena[source2_index]
                                                : parameters[parameter_index];
        next_value =
            (inner_index == 0
                 ? (OA_OP[node_index] == OP_MATMUL ? 0 : parameters[bias_index])
                 : accumulator) +
            sample * sample2;
        if (inner_index == inner_limit - 1) begin
          transformed = next_value;
          if (OA_RQ_SHIFT[node_index] >= 0)
            transformed = round_div(
                transformed, 64'sd1 <<< parameters[OA_RQ_SHIFT[node_index]]);
          else if (OA_RQ_MULT[node_index] > 0)
            transformed = round_div(
                transformed * OA_RQ_MULT[node_index],
                64'sd1 <<< OA_RQ_RIGHT[node_index]);
          else if (OA_RQ_DIV[node_index] > 0)
            transformed = round_div(transformed, OA_RQ_DIV[node_index]);
          arena[out_base + output_index] <= OA_T_I32[outt] ? transformed[31:0]
                                                           : sat8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end

      // Elementwise activation, arithmetic, and layout operators.
      S_COPY: begin
        sample = OA_OP[node_index] == OP_PAD2D && !source_in_bounds
            ? OA_CONSTANT[node_index] : arena[source_index];
        sample2 = arena[source2_index];
        transformed = sample;
        case (OA_OP[node_index])
          OP_RELU: transformed = sample < 0 ? 0 : sample;
          OP_RELU6:
            transformed = sample < 0
                ? 0
                : (sample > OA_PARAMETER[node_index] ? OA_PARAMETER[node_index] : sample);
          OP_LEAKY:
            transformed = sample < 0
                ? round_div(sample * OA_PARAMETER[node_index], 128)
                : sample;
          OP_HSWISH:
            transformed = sample <= -48
                ? 0
                : (sample >= 48 ? sample : round_div(sample * (sample + 48), 96));
          OP_GELU: transformed = OA_GELU[$unsigned(sample[7:0]) + 128];
          OP_SIGMOID: transformed = OA_SIGMOID[$unsigned(sample[7:0]) + 128];
          OP_TANH: transformed = OA_TANH[$unsigned(sample[7:0]) + 128];
          OP_SILU: transformed = OA_SILU[$unsigned(sample[7:0]) + 128];
          OP_ADD: transformed = sample + sample2;
          OP_MUL: transformed = sample * sample2;
          OP_MAX: transformed = sample > sample2 ? sample : sample2;
          OP_MIN: transformed = sample < sample2 ? sample : sample2;
          OP_PADD: transformed = sample + parameters[OA_VALUE[node_index] + output_index];
          OP_BATCHNORM:
            transformed = round_div(
                sample * parameters[parameter_index] + parameters[bias_index],
                64'sd1 <<< parameters[OA_SHIFT[node_index] + channel_index]);
          OP_REQUANT: begin
            if (OA_RQ_MULT[node_index] > 0)
              transformed = round_div(
                  sample * OA_RQ_MULT[node_index],
                  64'sd1 <<< OA_RQ_RIGHT[node_index]);
            else if (OA_RQ_DIV[node_index] > 0)
              transformed = round_div(sample, OA_RQ_DIV[node_index]);
          end
          default: transformed = sample;
        endcase
        if (OA_OP[node_index] == OP_MUL) begin
          if (OA_RQ_MULT[node_index] > 0)
            transformed = round_div(
                transformed * OA_RQ_MULT[node_index],
                64'sd1 <<< OA_RQ_RIGHT[node_index]);
          else if (OA_RQ_DIV[node_index] > 0)
            transformed = round_div(transformed, OA_RQ_DIV[node_index]);
          else if (OA_RQ_SHIFT[node_index] >= 0)
            transformed = round_div(
                transformed, 64'sd1 <<< parameters[OA_RQ_SHIFT[node_index]]);
        end
        arena[out_base + output_index] <= OA_T_I32[outt] ? transformed[31:0]
                                                         : sat8(transformed);
        if (output_index == out_elements - 1)
          finish_node();
        else
          output_index <= output_index + 1;
      end

      S_POOL: begin
        sample = source_in_bounds ? arena[source_index]
                                  : (OA_OP[node_index] == OP_AVGPOOL ? 0 : -128);
        next_value = OA_OP[node_index] == OP_MAXPOOL
            ? ((inner_index == 0 || sample > accumulator) ? sample : accumulator)
            : accumulator + sample;
        if (inner_index == inner_limit - 1) begin
          arena[out_base + output_index] <= sat8(
              OA_OP[node_index] == OP_AVGPOOL ? round_div(next_value, inner_limit) : next_value);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end

      S_REDUCE: begin
        sample = arena[source_index];
        next_value = OA_OP[node_index] == OP_REDUCE_MAX
            ? ((inner_index == 0 || sample > accumulator) ? sample : accumulator)
            : accumulator + sample;
        if (inner_index == inner_limit - 1) begin
          transformed = (OA_OP[node_index] == OP_GAP || OA_OP[node_index] == OP_MEAN)
              ? round_div(next_value, inner_limit) : next_value;
          arena[out_base + output_index] <= OA_T_I32[outt] ? transformed[31:0]
                                                           : sat8(transformed);
          inner_index <= 0;
          accumulator <= 0;
          if (output_index == out_elements - 1)
            finish_node();
          else
            output_index <= output_index + 1;
        end else begin
          accumulator <= next_value;
          inner_index <= inner_index + 1;
        end
      end

      // LayerNorm uses three passes: mean, variance, then normalized output.
      S_LNSUM: begin
        next_value =
            sum_value + arena[in_base + (output_index / inner_limit) * inner_limit + inner_index];
        if (inner_index == inner_limit - 1) begin
          mean_value <= next_value / inner_limit;
          sum_value <= 0;
          inner_index <= 0;
          variance_value <= 0;
          state <= S_LNVAR;
        end else begin
          sum_value <= next_value;
          inner_index <= inner_index + 1;
        end
      end

      S_LNVAR: begin
        difference =
            arena[in_base + (output_index / inner_limit) * inner_limit + inner_index] - mean_value;
        next_variance = variance_value + difference * difference;
        if (inner_index == inner_limit - 1) begin
          denominator <= isqrt(next_variance / inner_limit) == 0
              ? 1
              : isqrt(next_variance / inner_limit);
          inner_index <= 0;
          state <= S_LNOUT;
        end else begin
          variance_value <= next_variance;
          inner_index <= inner_index + 1;
        end
      end

      S_LNOUT: begin
        difference = arena[in_base + output_index] - mean_value;
        transformed = difference * 16 / $signed({1'b0, denominator});
        if (OA_OP[node_index] == OP_LNAFFINE)
          transformed = round_div(
                            transformed *
                                parameters[OA_GAMMA[node_index] + output_index % inner_limit],
                            64) +
                        parameters[OA_BETA[node_index] + output_index % inner_limit];
        arena[out_base + output_index] <= sat8(transformed);
        if (output_index == out_elements - 1)
          finish_node();
        else if (output_index % inner_limit == inner_limit - 1) begin
          output_index <= output_index + 1;
          inner_index <= 0;
          sum_value <= 0;
          state <= S_LNSUM;
        end else
          output_index <= output_index + 1;
      end

      // Softmax uses three passes per row: maximum, exponent sum, output.
      S_SMAXMAX: begin
        sample = arena[in_base + (output_index / inner_limit) * inner_limit + inner_index];
        if (inner_index == 0 || sample > row_max)
          row_max <= sample;
        if (inner_index == inner_limit - 1) begin
          if (inner_index == 0 || sample > row_max)
            row_max <= sample;
          inner_index <= 0;
          exponent_sum <= 0;
          state <= S_SMAXSUM;
        end else
          inner_index <= inner_index + 1;
      end

      S_SMAXSUM: begin
        sample = arena[in_base + (output_index / inner_limit) * inner_limit + inner_index];
        exponent_sum <=
            exponent_sum + OA_SOFTMAX[(row_max - sample) > 255 ? 255 : (row_max - sample)];
        if (inner_index == inner_limit - 1) begin
          exponent_sum <=
              exponent_sum + OA_SOFTMAX[(row_max - sample) > 255 ? 255 : (row_max - sample)];
          inner_index <= 0;
          state <= S_SMAXOUT;
        end else
          inner_index <= inner_index + 1;
      end

      S_SMAXOUT: begin
        sample = arena[in_base + output_index];
        arena[out_base + output_index] <=
            ((OA_SOFTMAX[(row_max - sample) > 255 ? 255 : (row_max - sample)] * 128 +
              exponent_sum / 2) /
             exponent_sum) > 127
                ? 127
                : ((OA_SOFTMAX[(row_max - sample) > 255 ? 255 : (row_max - sample)] * 128 +
                    exponent_sum / 2) /
                   exponent_sum);
        if (output_index == out_elements - 1)
          finish_node();
        else if (output_index % inner_limit == inner_limit - 1) begin
          output_index <= output_index + 1;
          inner_index <= 0;
          state <= S_SMAXMAX;
        end else
          output_index <= output_index + 1;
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
        if (mm_load_count == mm_k_size * mm_n_size - 1) begin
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
                                 ? parameters[OA_BIAS[node_index] + mm_output_n]
                                 : 0)
                          : arena[out_base + mm_output_index]);
        transformed = next_value;
        if (mm_k_base + mm_k_size == k_limit) begin
          if (OA_RQ_SHIFT[node_index] >= 0)
            transformed = round_div(
                transformed, 64'sd1 <<< parameters[OA_RQ_SHIFT[node_index]]);
          else if (OA_RQ_MULT[node_index] > 0)
            transformed = round_div(
                transformed * OA_RQ_MULT[node_index],
                64'sd1 <<< OA_RQ_RIGHT[node_index]);
          else if (OA_RQ_DIV[node_index] > 0)
            transformed = round_div(transformed, OA_RQ_DIV[node_index]);
          arena[out_base + mm_output_index] <= OA_T_I32[outt] ? transformed[31:0]
                                                              : sat8(transformed);
        end else
          arena[out_base + mm_output_index] <= next_value[31:0];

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

      S_SCORE: if (score_ready) begin
        sample = arena[OA_T_OFF[OA_OUTPUT_TENSOR] + output_index];
        if (sample > best_score) begin
          best_score <= sample;
          best_class <= output_index[15:0];
        end
        if (output_index == OA_SCORE_COUNT - 1) begin
          if (sample > best_score)
            best_class <= output_index[15:0];
          state <= S_CLASS;
        end else
          output_index <= output_index + 1;
      end

      S_CLASS: if (class_ready) begin
        state <= S_INPUT;
        input_count <= 0;
      end

      default: state <= S_INPUT;
    endcase
  end

endmodule
/* verilator lint_on BLKSEQ */
