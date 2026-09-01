// Runtime dimensions are validated against generated bounds before narrower
// row/column/depth counters are used as memory indices.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
// Blocked int8 matrix engine used by generated network schedulers.
//
// The engine stores one compact A[M,K] and B[K,N] transaction, injects both
// matrices into an output-stationary systolic array with row/column skew, and
// returns C[M,N] in row-major order. ROWS, COLS, and MAX_K are generation-time
// physical limits; cfg_m, cfg_n, and cfg_k select the active runtime shape.
module MatMulEngine #(
    parameter ROWS = 4,
    parameter COLS = 4,
    parameter MAX_K = 32,
    parameter WEIGHT_WIDTH = 8,
    parameter SPARSE_2_OF_4 = 0
) (
    input  wire                     clk,
    input  wire                     reset,

    input  wire                     cfg_valid,
    output wire                     cfg_ready,
    input  wire [3:0]               cfg_m,
    input  wire [3:0]               cfg_n,
    input  wire [6:0]               cfg_k,

    input  wire                     a_valid,
    output wire                     a_ready,
    input  wire signed [7:0]        a_data,
    input  wire                     b_valid,
    output wire                     b_ready,
    input  wire signed [WEIGHT_WIDTH-1:0] b_data,
    input  wire signed [31:0]       b_storage_data,

    input  wire                     start_valid,
    output wire                     start_ready,

    output wire                     c_valid,
    input  wire                     c_ready,
    output wire signed [31:0]       c_data
);
  localparam STATE_LOAD   = 0;
  localparam STATE_CLEAR  = 1;
  localparam STATE_RUN    = 2;
  localparam STATE_OUTPUT = 3;

  integer state;
  integer a_count;
  integer b_count;
  integer cycle;
  integer out_count;

  reg [3:0] active_m;
  reg [3:0] active_n;
  reg [6:0] active_k;

  // A is padded to the physical K stride. B is padded to the physical N
  // stride. This lets every active row/column read one operand per cycle.
  reg signed [7:0] a_mem [0:ROWS * MAX_K - 1];
  reg signed [WEIGHT_WIDTH-1:0] b_mem [0:MAX_K * COLS - 1];
  reg signed [31:0] sparse_b_mem [0:(MAX_K / 4) * COLS - 1];
  reg signed [31:0] sparse_result [0:ROWS - 1][0:COLS - 1];

  wire signed [7:0] a_left [0:ROWS - 1];
  wire signed [WEIGHT_WIDTH-1:0] b_top [0:COLS - 1];
  wire              a_lane_valid [0:ROWS - 1];
  wire              b_lane_valid [0:COLS - 1];
  wire signed [31:0] result [0:ROWS - 1][0:COLS - 1];

  // This engine consumes the result matrix directly, so array boundary
  // exports are disabled and connected only to otherwise-unused wires.
  wire signed [7:0] unused_a_right [0:ROWS - 1];
  wire signed [WEIGHT_WIDTH-1:0] unused_b_bottom [0:COLS - 1];
  wire              unused_a_valid [0:ROWS - 1];
  wire              unused_b_valid [0:COLS - 1];

  genvar row;
  genvar col;

  function automatic integer sparse_position0(input [7:0] pattern);
    case (pattern)
      0, 1, 2: sparse_position0 = 0;
      3, 4: sparse_position0 = 1;
      5: sparse_position0 = 2;
      default: sparse_position0 = 0;
    endcase
  endfunction

  function automatic integer sparse_position1(input [7:0] pattern);
    case (pattern)
      0: sparse_position1 = 1;
      1, 3: sparse_position1 = 2;
      2, 4, 5: sparse_position1 = 3;
      default: sparse_position1 = 0;
    endcase
  endfunction

  generate
    for (row = 0; row < ROWS; row = row + 1) begin : gen_a_injection
      assign a_lane_valid[row] =
          state == STATE_RUN && row < active_m && cycle >= row && cycle - row < active_k;
      assign a_left[row] =
          a_lane_valid[row] ? a_mem[row * MAX_K + cycle - row] : 8'sd0;
    end

    for (col = 0; col < COLS; col = col + 1) begin : gen_b_injection
      assign b_lane_valid[col] =
          state == STATE_RUN && col < active_n && cycle >= col && cycle - col < active_k;
      assign b_top[col] =
          b_lane_valid[col] ? b_mem[(cycle - col) * COLS + col] : 8'sd0;
    end
  endgenerate

  generate
    if (SPARSE_2_OF_4 == 0) begin : gen_dense_array
      SystolicArray #(
          .ROWS(ROWS),
          .COLS(COLS),
          .WEIGHT_WIDTH(WEIGHT_WIDTH),
          .EXPORT_BOUNDARY(0)
      ) array (
          .clk(clk),
          .reset(reset),
          .clear(state == STATE_CLEAR),
          .a_left(a_left),
          .a_valid(a_lane_valid),
          .b_top(b_top),
          .b_valid(b_lane_valid),
          .a_right(unused_a_right),
          .a_valid_right(unused_a_valid),
          .b_bottom(unused_b_bottom),
          .b_valid_bottom(unused_b_valid),
          .result(result)
      );
    end else begin : gen_sparse_results
      for (row = 0; row < ROWS; row = row + 1)
        for (col = 0; col < COLS; col = col + 1)
          assign result[row][col] = sparse_result[row][col];
    end
  endgenerate

  // A configuration is accepted only before either operand starts loading.
  // Giving cfg_valid priority also prevents a configuration/data ambiguity.
  assign cfg_ready = state == STATE_LOAD && a_count == 0 && b_count == 0 &&
                     cfg_m > 0 && cfg_m <= ROWS && cfg_n > 0 && cfg_n <= COLS &&
                     cfg_k > 0 && cfg_k <= MAX_K &&
                     (SPARSE_2_OF_4 == 0 || cfg_k[1:0] == 0);

  assign a_ready = state == STATE_LOAD && active_k != 0 &&
                   a_count < active_m * active_k && !cfg_valid;
  assign b_ready = state == STATE_LOAD && active_k != 0 &&
                   b_count < (SPARSE_2_OF_4 ? (active_k / 4) * active_n
                                            : active_k * active_n) && !cfg_valid;
  assign start_ready = state == STATE_LOAD &&
                       a_count == active_m * active_k &&
                       b_count == (SPARSE_2_OF_4 ? (active_k / 4) * active_n
                                                : active_k * active_n);

  assign c_valid = state == STATE_OUTPUT;
  assign c_data = result[out_count / active_n][out_count % active_n];

  always @(posedge clk) begin
    if (reset) begin
      state <= STATE_LOAD;
      a_count <= 0;
      b_count <= 0;
      active_m <= 0;
      active_n <= 0;
      active_k <= 0;
      cycle <= 0;
      out_count <= 0;
      for (integer clear_row = 0; clear_row < ROWS; clear_row = clear_row + 1)
        for (integer clear_col = 0; clear_col < COLS; clear_col = clear_col + 1)
          sparse_result[clear_row][clear_col] <= 32'sd0;
    end else begin
      case (state)
        STATE_LOAD: begin
          if (cfg_valid && cfg_ready) begin
            active_m <= cfg_m;
            active_n <= cfg_n;
            active_k <= cfg_k;
          end else begin
            if (a_valid && a_ready) begin
              a_mem[(a_count / active_k) * MAX_K + a_count % active_k] <= a_data;
              a_count <= a_count + 1;
            end

            if (b_valid && b_ready) begin
              if (SPARSE_2_OF_4)
                sparse_b_mem[(b_count / active_n) * COLS + b_count % active_n]
                    <= b_storage_data;
              else
                b_mem[(b_count / active_n) * COLS + b_count % active_n] <= b_data;
              b_count <= b_count + 1;
            end

            if (start_valid && start_ready)
              state <= STATE_CLEAR;
          end
        end

        STATE_CLEAR: begin
          cycle <= 0;
          if (SPARSE_2_OF_4)
            for (integer clear_row = 0; clear_row < ROWS; clear_row = clear_row + 1)
              for (integer clear_col = 0; clear_col < COLS; clear_col = clear_col + 1)
                sparse_result[clear_row][clear_col] <= 32'sd0;
          state <= STATE_RUN;
        end

        STATE_RUN: begin
          if (SPARSE_2_OF_4)
            for (integer sparse_row = 0; sparse_row < ROWS; sparse_row = sparse_row + 1)
              for (integer sparse_col = 0; sparse_col < COLS; sparse_col = sparse_col + 1)
                if (sparse_row < active_m && sparse_col < active_n)
                  sparse_result[sparse_row][sparse_col] <=
                      sparse_result[sparse_row][sparse_col] +
                      $signed(a_mem[sparse_row * MAX_K + cycle * 4 +
                          sparse_position0(sparse_b_mem[cycle * COLS + sparse_col][23:16])]) *
                      $signed(sparse_b_mem[cycle * COLS + sparse_col][7:0]) +
                      $signed(a_mem[sparse_row * MAX_K + cycle * 4 +
                          sparse_position1(sparse_b_mem[cycle * COLS + sparse_col][23:16])]) *
                      $signed(sparse_b_mem[cycle * COLS + sparse_col][15:8]);
          if (cycle == (SPARSE_2_OF_4 ? active_k / 4 - 1
                                      : active_k + active_m + active_n - 3)) begin
            out_count <= 0;
            state <= STATE_OUTPUT;
          end else begin
            cycle <= cycle + 1;
          end
        end

        STATE_OUTPUT: begin
          if (c_ready) begin
            if (out_count == active_m * active_n - 1) begin
              state <= STATE_LOAD;
              a_count <= 0;
              b_count <= 0;
            end else begin
              out_count <= out_count + 1;
            end
          end
        end

        default: state <= STATE_LOAD;
      endcase
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
