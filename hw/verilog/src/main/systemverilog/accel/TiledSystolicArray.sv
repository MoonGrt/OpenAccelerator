// Generation-time configurable tile grid with a lane-zero joined mode.
// Runtime dimensions use a stable six-bit interface while generated array
// indices are narrower. Protocol range checks make every truncation safe.
/* verilator lint_off WIDTH */
`define TILED_SYSTOLIC_ARRAY_TILE_PORT(N) \
  , input wire tile``N``_cfg_valid \
  , output wire tile``N``_cfg_ready \
  , input wire [5:0] tile``N``_cfg_m \
  , input wire [5:0] tile``N``_cfg_n \
  , input wire [5:0] tile``N``_cfg_k \
  , input wire tile``N``_a_valid \
  , output wire tile``N``_a_ready \
  , input wire signed [7:0] tile``N``_a_data \
  , input wire tile``N``_b_valid \
  , output wire tile``N``_b_ready \
  , input wire signed [7:0] tile``N``_b_data \
  , input wire tile``N``_start_valid \
  , output wire tile``N``_start_ready \
  , output wire tile``N``_c_valid \
  , input wire tile``N``_c_ready \
  , output wire signed [31:0] tile``N``_c_data

module TiledSystolicArray #(
  parameter TILE_M = 4,
  parameter TILE_N = 4,
  parameter GRID_M = 2,
  parameter GRID_N = 2,
  parameter MAX_K = 32
) (
  input  wire               clk,
  input  wire               reset,
  input  wire               cfg_join,

  input  wire               cfg_valid,
  output wire               cfg_ready,
  input  wire [5:0]         cfg_m,
  input  wire [5:0]         cfg_n,
  input  wire [5:0]         cfg_k,
  input  wire               a_valid,
  output wire               a_ready,
  input  wire signed [7:0]  a_data,
  input  wire               b_valid,
  output wire               b_ready,
  input  wire signed [7:0]  b_data,
  input  wire               start_valid,
  output wire               start_ready,
  output wire               c_valid,
  input  wire               c_ready,
  output wire signed [31:0] c_data
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(1)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(2)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(3)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(4)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(5)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(6)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(7)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(8)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(9)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(10)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(11)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(12)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(13)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(14)
  `TILED_SYSTOLIC_ARRAY_TILE_PORT(15)
);
  localparam LANES = GRID_M * GRID_N;
  localparam PORT_LANES = 16;
  localparam FULL_M = GRID_M * TILE_M;
  localparam FULL_N = GRID_N * TILE_N;
  localparam S_LOAD = 2'd0;
  localparam S_CLEAR = 2'd1;
  localparam S_COMPUTE = 2'd2;
  localparam S_OUTPUT = 2'd3;
  localparam COMPUTE_WIDTH = $clog2(FULL_M + FULL_N + MAX_K);

  wire cfg_valid_i [0:PORT_LANES-1];
  reg cfg_ready_i [0:PORT_LANES-1];
  wire [5:0] cfg_m_i [0:PORT_LANES-1];
  wire [5:0] cfg_n_i [0:PORT_LANES-1];
  wire [5:0] cfg_k_i [0:PORT_LANES-1];
  wire a_valid_i [0:PORT_LANES-1];
  reg a_ready_i [0:PORT_LANES-1];
  wire signed [7:0] a_data_i [0:PORT_LANES-1];
  wire b_valid_i [0:PORT_LANES-1];
  reg b_ready_i [0:PORT_LANES-1];
  wire signed [7:0] b_data_i [0:PORT_LANES-1];
  wire start_valid_i [0:PORT_LANES-1];
  reg start_ready_i [0:PORT_LANES-1];
  reg c_valid_i [0:PORT_LANES-1];
  wire c_ready_i [0:PORT_LANES-1];
  reg signed [31:0] c_data_i [0:PORT_LANES-1];

  assign cfg_valid_i[0] = cfg_valid;
  assign cfg_m_i[0] = cfg_m;
  assign cfg_n_i[0] = cfg_n;
  assign cfg_k_i[0] = cfg_k;
  assign a_valid_i[0] = a_valid;
  assign a_data_i[0] = a_data;
  assign b_valid_i[0] = b_valid;
  assign b_data_i[0] = b_data;
  assign start_valid_i[0] = start_valid;
  assign c_ready_i[0] = c_ready;

  assign cfg_ready = cfg_ready_i[0];
  assign a_ready = a_ready_i[0];
  assign b_ready = b_ready_i[0];
  assign start_ready = start_ready_i[0];
  assign c_valid = c_valid_i[0];
  assign c_data = c_data_i[0];

`define TILED_SYSTOLIC_ARRAY_CONNECT_TILE(N) \
  assign cfg_valid_i[N] = tile``N``_cfg_valid; \
  assign cfg_m_i[N] = tile``N``_cfg_m; \
  assign cfg_n_i[N] = tile``N``_cfg_n; \
  assign cfg_k_i[N] = tile``N``_cfg_k; \
  assign a_valid_i[N] = tile``N``_a_valid; \
  assign a_data_i[N] = tile``N``_a_data; \
  assign b_valid_i[N] = tile``N``_b_valid; \
  assign b_data_i[N] = tile``N``_b_data; \
  assign start_valid_i[N] = tile``N``_start_valid; \
  assign c_ready_i[N] = tile``N``_c_ready; \
  assign tile``N``_cfg_ready = cfg_ready_i[N]; \
  assign tile``N``_a_ready = a_ready_i[N]; \
  assign tile``N``_b_ready = b_ready_i[N]; \
  assign tile``N``_start_ready = start_ready_i[N]; \
  assign tile``N``_c_valid = c_valid_i[N]; \
  assign tile``N``_c_data = c_data_i[N];
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(1)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(2)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(3)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(4)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(5)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(6)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(7)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(8)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(9)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(10)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(11)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(12)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(13)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(14)
  `TILED_SYSTOLIC_ARRAY_CONNECT_TILE(15)

  reg join_mode;
  reg [1:0] state [0:LANES-1];
  reg configured [0:LANES-1];
  reg [5:0] active_m [0:LANES-1];
  reg [5:0] active_n [0:LANES-1];
  reg [5:0] active_k [0:LANES-1];
  reg signed [7:0] a_memory [0:LANES-1][0:TILE_M-1][0:MAX_K-1];
  reg signed [7:0] b_memory [0:LANES-1][0:TILE_N-1][0:MAX_K-1];
  reg [5:0] a_row [0:LANES-1];
  reg [5:0] a_depth [0:LANES-1];
  reg [5:0] b_depth [0:LANES-1];
  reg [5:0] b_col [0:LANES-1];
  reg a_done [0:LANES-1];
  reg b_done [0:LANES-1];
  reg a_has_data [0:LANES-1];
  reg b_has_data [0:LANES-1];
  reg [COMPUTE_WIDTH-1:0] compute_cycle [0:LANES-1];
  reg [5:0] output_row [0:LANES-1];
  reg [5:0] output_col [0:LANES-1];

  // The joined grid is feed-forward. Verilator cannot prove that across
  // unpacked array ports and reports a false combinational feedback path.
  /* verilator lint_off UNOPTFLAT */
  reg signed [7:0] array_a_left [0:LANES-1][0:TILE_M-1];
  reg array_a_valid [0:LANES-1][0:TILE_M-1];
  reg signed [7:0] array_b_top [0:LANES-1][0:TILE_N-1];
  reg array_b_valid [0:LANES-1][0:TILE_N-1];
  /* verilator lint_on UNOPTFLAT */
  reg array_clear [0:LANES-1];
  wire signed [7:0] array_a_right [0:LANES-1][0:TILE_M-1];
  wire array_a_valid_right [0:LANES-1][0:TILE_M-1];
  wire signed [7:0] array_b_bottom [0:LANES-1][0:TILE_N-1];
  wire array_b_valid_bottom [0:LANES-1][0:TILE_N-1];
  wire signed [31:0] array_result
    [0:LANES-1][0:TILE_M-1][0:TILE_N-1];

  genvar tile_gen;
  generate
    for (tile_gen = 0; tile_gen < LANES; tile_gen = tile_gen + 1) begin : tiles
      SystolicArray #(
        .ROWS(TILE_M),
        .COLS(TILE_N),
        .EXPORT_BOUNDARY(LANES > 1)
      ) array (
        .clk(clk),
        .reset(reset),
        .clear(array_clear[tile_gen]),
        .a_left(array_a_left[tile_gen]),
        .a_valid(array_a_valid[tile_gen]),
        .b_top(array_b_top[tile_gen]),
        .b_valid(array_b_valid[tile_gen]),
        .a_right(array_a_right[tile_gen]),
        .a_valid_right(array_a_valid_right[tile_gen]),
        .b_bottom(array_b_bottom[tile_gen]),
        .b_valid_bottom(array_b_valid_bottom[tile_gen]),
        .result(array_result[tile_gen])
      );
    end
  endgenerate

  wire [LANES-1:0] idle_empty_vector;
  genvar idle_gen;
  generate
    for (idle_gen = 0; idle_gen < LANES; idle_gen = idle_gen + 1) begin : idle_lanes
      assign idle_empty_vector[idle_gen] =
        state[idle_gen] == S_LOAD &&
        !a_has_data[idle_gen] && !b_has_data[idle_gen];
    end
  endgenerate
  wire all_idle_empty = &idle_empty_vector;

  integer lane;
  integer tile;
  integer row;
  integer col;
  integer global_index;
  // These temporaries index generated arrays after explicit range selection.
  /* verilator lint_off UNUSED */
  integer selected_tile;
  integer local_row;
  integer local_col;
  /* verilator lint_on UNUSED */
  always @* begin
    global_index = 0;
    selected_tile = 0;
    local_row = 0;
    local_col = 0;
    for (lane = 0; lane < PORT_LANES; lane = lane + 1) begin
      cfg_ready_i[lane] = 0;
      a_ready_i[lane] = 0;
      b_ready_i[lane] = 0;
      start_ready_i[lane] = 0;
      c_valid_i[lane] = 0;
      c_data_i[lane] = 0;
    end

    if (cfg_join) begin
      cfg_ready_i[0] = all_idle_empty &&
        cfg_m_i[0] != 0 && cfg_m_i[0] <= FULL_M &&
        cfg_n_i[0] != 0 && cfg_n_i[0] <= FULL_N &&
        cfg_k_i[0] != 0 && cfg_k_i[0] <= MAX_K;
    end else if (join_mode) begin
      cfg_ready_i[0] = all_idle_empty &&
        cfg_m_i[0] != 0 && cfg_m_i[0] <= TILE_M &&
        cfg_n_i[0] != 0 && cfg_n_i[0] <= TILE_N &&
        cfg_k_i[0] != 0 && cfg_k_i[0] <= MAX_K;
    end else begin
      cfg_ready_i[0] = state[0] == S_LOAD &&
        !a_has_data[0] && !b_has_data[0] &&
        cfg_m_i[0] != 0 && cfg_m_i[0] <= TILE_M &&
        cfg_n_i[0] != 0 && cfg_n_i[0] <= TILE_N &&
        cfg_k_i[0] != 0 && cfg_k_i[0] <= MAX_K;
    end

    for (lane = 1; lane < LANES; lane = lane + 1) begin
      cfg_ready_i[lane] = !join_mode &&
        !(cfg_valid_i[0] && cfg_join) &&
        state[lane] == S_LOAD &&
        !a_has_data[lane] && !b_has_data[lane] &&
        cfg_m_i[lane] != 0 && cfg_m_i[lane] <= TILE_M &&
        cfg_n_i[lane] != 0 && cfg_n_i[lane] <= TILE_N &&
        cfg_k_i[lane] != 0 && cfg_k_i[lane] <= MAX_K;
    end

    for (lane = 0; lane < LANES; lane = lane + 1) begin
      if (lane == 0 || !join_mode) begin
        a_ready_i[lane] = state[lane] == S_LOAD &&
          configured[lane] && !a_done[lane] && !cfg_valid_i[lane];
        b_ready_i[lane] = state[lane] == S_LOAD &&
          configured[lane] && !b_done[lane] && !cfg_valid_i[lane];
        start_ready_i[lane] = state[lane] == S_LOAD &&
          configured[lane] && a_done[lane] && b_done[lane];
        c_valid_i[lane] = state[lane] == S_OUTPUT;
      end
      if (lane != 0 && cfg_valid_i[0] && cfg_join) begin
        a_ready_i[lane] = 0;
        b_ready_i[lane] = 0;
      end
    end

    for (tile = 0; tile < LANES; tile = tile + 1) begin
      array_clear[tile] =
        (join_mode && state[0] == S_CLEAR) ||
        (!join_mode && state[tile] == S_CLEAR);
      for (row = 0; row < TILE_M; row = row + 1) begin
        array_a_left[tile][row] = 0;
        array_a_valid[tile][row] = 0;
      end
      for (col = 0; col < TILE_N; col = col + 1) begin
        array_b_top[tile][col] = 0;
        array_b_valid[tile][col] = 0;
      end
    end

    if (join_mode) begin
      for (tile = 0; tile < LANES; tile = tile + 1) begin
        for (row = 0; row < TILE_M; row = row + 1) begin
          if ((tile % GRID_N) == 0) begin
            global_index = row + (tile / GRID_N) * TILE_M;
            if (state[0] == S_COMPUTE &&
                global_index < active_m[0] &&
                compute_cycle[0] >= global_index &&
                compute_cycle[0] < global_index + active_k[0]) begin
              array_a_left[tile][row] =
                a_memory[tile][row][compute_cycle[0]-global_index];
              array_a_valid[tile][row] = 1;
            end
          end else begin
            array_a_left[tile][row] = array_a_right[tile-1][row];
            array_a_valid[tile][row] =
              array_a_valid_right[tile-1][row];
          end
        end
        for (col = 0; col < TILE_N; col = col + 1) begin
          if ((tile / GRID_N) == 0) begin
            global_index = col + (tile % GRID_N) * TILE_N;
            if (state[0] == S_COMPUTE &&
                global_index < active_n[0] &&
                compute_cycle[0] >= global_index &&
                compute_cycle[0] < global_index + active_k[0]) begin
              array_b_top[tile][col] =
                b_memory[tile][col][compute_cycle[0]-global_index];
              array_b_valid[tile][col] = 1;
            end
          end else begin
            array_b_top[tile][col] =
              array_b_bottom[tile-GRID_N][col];
            array_b_valid[tile][col] =
              array_b_valid_bottom[tile-GRID_N][col];
          end
        end
      end
    end else begin
      for (tile = 0; tile < LANES; tile = tile + 1) begin
        for (row = 0; row < TILE_M; row = row + 1) begin
          if (state[tile] == S_COMPUTE && row < active_m[tile] &&
              compute_cycle[tile] >= row &&
              compute_cycle[tile] < row + active_k[tile]) begin
            array_a_left[tile][row] =
              a_memory[tile][row][compute_cycle[tile]-row];
            array_a_valid[tile][row] = 1;
          end
        end
        for (col = 0; col < TILE_N; col = col + 1) begin
          if (state[tile] == S_COMPUTE && col < active_n[tile] &&
              compute_cycle[tile] >= col &&
              compute_cycle[tile] < col + active_k[tile]) begin
            array_b_top[tile][col] =
              b_memory[tile][col][compute_cycle[tile]-col];
            array_b_valid[tile][col] = 1;
          end
        end
      end
    end

    for (lane = 0; lane < LANES; lane = lane + 1)
      c_data_i[lane] =
        array_result[lane][output_row[lane]][output_col[lane]];
    if (join_mode) begin
      for (tile = 0; tile < LANES; tile = tile + 1) begin
        if (output_row[0] >= (tile / GRID_N) * TILE_M &&
            output_row[0] < ((tile / GRID_N) + 1) * TILE_M &&
            output_col[0] >= (tile % GRID_N) * TILE_N &&
            output_col[0] < ((tile % GRID_N) + 1) * TILE_N) begin
          selected_tile = tile;
          local_row = output_row[0] - (tile / GRID_N) * TILE_M;
          local_col = output_col[0] - (tile % GRID_N) * TILE_N;
        end
      end
      c_data_i[0] =
        array_result[selected_tile][local_row][local_col];
    end
  end

  always @(posedge clk) begin
    if (reset) begin
      join_mode <= 0;
      for (lane = 0; lane < LANES; lane = lane + 1) begin
        state[lane] <= S_LOAD;
        configured[lane] <= 0;
        active_m[lane] <= 0;
        active_n[lane] <= 0;
        active_k[lane] <= 0;
        a_row[lane] <= 0;
        a_depth[lane] <= 0;
        b_depth[lane] <= 0;
        b_col[lane] <= 0;
        a_done[lane] <= 0;
        b_done[lane] <= 0;
        a_has_data[lane] <= 0;
        b_has_data[lane] <= 0;
        compute_cycle[lane] <= 0;
        output_row[lane] <= 0;
        output_col[lane] <= 0;
      end
    end else begin
      if (cfg_valid_i[0] && cfg_ready_i[0]) begin
        join_mode <= cfg_join;
        configured[0] <= 1;
        active_m[0] <= cfg_m_i[0];
        active_n[0] <= cfg_n_i[0];
        active_k[0] <= cfg_k_i[0];
        state[0] <= S_LOAD;
        a_row[0] <= 0;
        a_depth[0] <= 0;
        b_depth[0] <= 0;
        b_col[0] <= 0;
        a_done[0] <= 0;
        b_done[0] <= 0;
        a_has_data[0] <= 0;
        b_has_data[0] <= 0;
        if (cfg_join || join_mode) begin
          for (lane = 1; lane < LANES; lane = lane + 1) begin
            configured[lane] <= 0;
            state[lane] <= S_LOAD;
            a_row[lane] <= 0;
            a_depth[lane] <= 0;
            b_depth[lane] <= 0;
            b_col[lane] <= 0;
            a_done[lane] <= 0;
            b_done[lane] <= 0;
            a_has_data[lane] <= 0;
            b_has_data[lane] <= 0;
          end
        end
      end
      for (lane = 1; lane < LANES; lane = lane + 1) begin
        if (cfg_valid_i[lane] && cfg_ready_i[lane]) begin
          configured[lane] <= 1;
          active_m[lane] <= cfg_m_i[lane];
          active_n[lane] <= cfg_n_i[lane];
          active_k[lane] <= cfg_k_i[lane];
          state[lane] <= S_LOAD;
          a_row[lane] <= 0;
          a_depth[lane] <= 0;
          b_depth[lane] <= 0;
          b_col[lane] <= 0;
          a_done[lane] <= 0;
          b_done[lane] <= 0;
          a_has_data[lane] <= 0;
          b_has_data[lane] <= 0;
        end
      end

      if (a_valid_i[0] && a_ready_i[0]) begin
        if (join_mode) begin
          for (tile = 0; tile < LANES; tile = tile + 1) begin
            if ((tile % GRID_N) == 0 &&
                a_row[0] >= (tile / GRID_N) * TILE_M &&
                a_row[0] < ((tile / GRID_N) + 1) * TILE_M)
              a_memory[tile]
                [a_row[0]-(tile / GRID_N)*TILE_M]
                [a_depth[0]] <= a_data_i[0];
          end
        end else begin
          a_memory[0][a_row[0]][a_depth[0]] <= a_data_i[0];
        end
        a_has_data[0] <= 1;
        if (a_depth[0] == active_k[0] - 1) begin
          a_depth[0] <= 0;
          if (a_row[0] == active_m[0] - 1)
            a_done[0] <= 1;
          else
            a_row[0] <= a_row[0] + 1;
        end else begin
          a_depth[0] <= a_depth[0] + 1;
        end
      end
      if (b_valid_i[0] && b_ready_i[0]) begin
        if (join_mode) begin
          for (tile = 0; tile < GRID_N; tile = tile + 1) begin
            if (b_col[0] >= tile * TILE_N &&
                b_col[0] < (tile + 1) * TILE_N)
              b_memory[tile][b_col[0]-tile*TILE_N][b_depth[0]] <=
                b_data_i[0];
          end
        end else begin
          b_memory[0][b_col[0]][b_depth[0]] <= b_data_i[0];
        end
        b_has_data[0] <= 1;
        if (b_col[0] == active_n[0] - 1) begin
          b_col[0] <= 0;
          if (b_depth[0] == active_k[0] - 1)
            b_done[0] <= 1;
          else
            b_depth[0] <= b_depth[0] + 1;
        end else begin
          b_col[0] <= b_col[0] + 1;
        end
      end
      for (lane = 1; lane < LANES; lane = lane + 1) begin
        if (a_valid_i[lane] && a_ready_i[lane]) begin
          a_memory[lane][a_row[lane]][a_depth[lane]] <= a_data_i[lane];
          a_has_data[lane] <= 1;
          if (a_depth[lane] == active_k[lane] - 1) begin
            a_depth[lane] <= 0;
            if (a_row[lane] == active_m[lane] - 1)
              a_done[lane] <= 1;
            else
              a_row[lane] <= a_row[lane] + 1;
          end else begin
            a_depth[lane] <= a_depth[lane] + 1;
          end
        end
        if (b_valid_i[lane] && b_ready_i[lane]) begin
          b_memory[lane][b_col[lane]][b_depth[lane]] <= b_data_i[lane];
          b_has_data[lane] <= 1;
          if (b_col[lane] == active_n[lane] - 1) begin
            b_col[lane] <= 0;
            if (b_depth[lane] == active_k[lane] - 1)
              b_done[lane] <= 1;
            else
              b_depth[lane] <= b_depth[lane] + 1;
          end else begin
            b_col[lane] <= b_col[lane] + 1;
          end
        end
      end

      for (lane = 0; lane < LANES; lane = lane + 1) begin
        if (!join_mode || lane == 0) begin
          case (state[lane])
            S_LOAD: if (start_valid_i[lane] && start_ready_i[lane]) begin
              state[lane] <= S_CLEAR;
              compute_cycle[lane] <= 0;
              output_row[lane] <= 0;
              output_col[lane] <= 0;
            end
            S_CLEAR: begin
              state[lane] <= S_COMPUTE;
              compute_cycle[lane] <= 0;
            end
            S_COMPUTE: begin
              if (compute_cycle[lane] ==
                  active_k[lane] + active_m[lane] + active_n[lane] - 3) begin
                state[lane] <= S_OUTPUT;
                output_row[lane] <= 0;
                output_col[lane] <= 0;
              end else begin
                compute_cycle[lane] <= compute_cycle[lane] + 1;
              end
            end
            S_OUTPUT: if (c_valid_i[lane] && c_ready_i[lane]) begin
              if (output_col[lane] == active_n[lane] - 1) begin
                output_col[lane] <= 0;
                if (output_row[lane] == active_m[lane] - 1) begin
                  state[lane] <= S_LOAD;
                  a_row[lane] <= 0;
                  a_depth[lane] <= 0;
                  b_depth[lane] <= 0;
                  b_col[lane] <= 0;
                  a_done[lane] <= 0;
                  b_done[lane] <= 0;
                  a_has_data[lane] <= 0;
                  b_has_data[lane] <= 0;
                end else begin
                  output_row[lane] <= output_row[lane] + 1;
                end
              end else begin
                output_col[lane] <= output_col[lane] + 1;
              end
            end
            default: state[lane] <= S_LOAD;
          endcase
        end
      end
    end
  end
endmodule

/* verilator lint_on WIDTH */

`undef TILED_SYSTOLIC_ARRAY_CONNECT_TILE
`undef TILED_SYSTOLIC_ARRAY_TILE_PORT
