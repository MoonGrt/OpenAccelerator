// Descriptor validation guarantees all IDs, offsets and counts fit their
// generated memories; the external ID remains a stable 16-bit interface.
/* verilator lint_off WIDTH */
/* verilator lint_off UNUSED */
// Schema-v2 parameter storage with one implicit stream counter per tensor.
module ParameterStore #(
  parameter integer READ_PORTS = 1,
  parameter integer BANKS = 4,
  parameter integer PARAM_COUNT = 2,
  parameter integer PARAM_SLOTS = PARAM_COUNT > 0 ? PARAM_COUNT : 1,
  parameter integer PARAM_ELEMENTS = 6,
  parameter integer PARAM_BASE [0:PARAM_SLOTS-1] = '{default: 0},
  parameter integer PARAM_SIZE [0:PARAM_SLOTS-1] = '{default: 0},
  parameter integer PARAM_STORAGE_BASE [0:PARAM_SLOTS-1] = '{default: 0},
  parameter integer PARAM_WORD_COUNT [0:PARAM_SLOTS-1] = '{default: 0},
  parameter integer PARAM_WIDTH [0:PARAM_SLOTS-1] = '{default: 1},
  parameter integer PARAM_SIGNED [0:PARAM_SLOTS-1] = '{default: 1},
  parameter integer PARAM_ENCODING [0:PARAM_SLOTS-1] = '{default: 0}
) (
  input  wire               clk,
  input  wire               reset,
  input  wire               accept_enable,
  input  wire               param_valid,
  output wire               param_ready,
  input  wire [15:0]        param_id,
  input  wire signed [31:0] param_data,
  output reg                full,
  input  wire [31:0]        read_address [0:READ_PORTS-1],
  output reg signed [31:0] read_data [0:READ_PORTS-1],
  // Raw storage access accompanies every logical read. Sparse consumers use
  // this word directly as {unused[7:0], pattern[7:0], value1, value0}.
  output reg signed [31:0] read_storage_data [0:READ_PORTS-1],
  output reg [1:0]         read_encoding [0:READ_PORTS-1]
);
  reg [31:0] counts [0:PARAM_SLOTS-1];
  localparam integer BANK_DEPTH = (PARAM_ELEMENTS + BANKS - 1) / BANKS;
  reg signed [31:0] values [0:BANKS-1][0:BANK_DEPTH-1];
  integer tensor;
  integer selected_id;
  genvar read_port;

  initial begin
    if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
      $fatal(1, "ParameterStore BANKS must be a positive power of two");
  end

  generate
    for (read_port = 0; read_port < READ_PORTS; read_port = read_port + 1) begin : gen_read_port
      integer read_tensor;
      integer local_address;
      integer storage_address;
      integer element_position;
      reg signed [31:0] packed_word;
      reg [3:0] nibble;
      reg [7:0] sparse_value0;
      reg [7:0] sparse_value1;
      reg [7:0] sparse_pattern;
      reg [1:0] sparse_position0;
      reg [1:0] sparse_position1;

      always @(*) begin
        read_data[read_port] = 32'sd0;
        read_storage_data[read_port] = 32'sd0;
        read_encoding[read_port] = 2'd0;
        local_address = 0;
        storage_address = 0;
        element_position = 0;
        packed_word = 32'sd0;
        nibble = 4'd0;
        sparse_value0 = 8'd0;
        sparse_value1 = 8'd0;
        sparse_pattern = 8'd0;
        sparse_position0 = 2'd0;
        sparse_position1 = 2'd1;
        for (read_tensor = 0; read_tensor < PARAM_COUNT; read_tensor = read_tensor + 1) begin
          if (read_address[read_port] >= PARAM_BASE[read_tensor] &&
              read_address[read_port] < PARAM_BASE[read_tensor] + PARAM_SIZE[read_tensor]) begin
            local_address = read_address[read_port] - PARAM_BASE[read_tensor];
            case (PARAM_ENCODING[read_tensor])
              2: storage_address = PARAM_STORAGE_BASE[read_tensor] + local_address / 8;
              3: storage_address = PARAM_STORAGE_BASE[read_tensor] + local_address / 4;
              default: storage_address = PARAM_STORAGE_BASE[read_tensor] + local_address;
            endcase
            packed_word = values[storage_address % BANKS][storage_address / BANKS];
            read_storage_data[read_port] = packed_word;
            read_encoding[read_port] = PARAM_ENCODING[read_tensor][1:0];
            case (PARAM_ENCODING[read_tensor])
              2: begin
                nibble = (packed_word >> ((local_address % 8) * 4)) & 4'hf;
                read_data[read_port] = {{28{nibble[3]}}, nibble};
              end
              3: begin
                sparse_value0 = packed_word[7:0];
                sparse_value1 = packed_word[15:8];
                sparse_pattern = packed_word[23:16];
                element_position = local_address % 4;
                case (sparse_pattern)
                  0: begin sparse_position0 = 0; sparse_position1 = 1; end
                  1: begin sparse_position0 = 0; sparse_position1 = 2; end
                  2: begin sparse_position0 = 0; sparse_position1 = 3; end
                  3: begin sparse_position0 = 1; sparse_position1 = 2; end
                  4: begin sparse_position0 = 1; sparse_position1 = 3; end
                  5: begin sparse_position0 = 2; sparse_position1 = 3; end
                  default: begin sparse_position0 = 0; sparse_position1 = 0; end
                endcase
                if (sparse_pattern < 6 && element_position == sparse_position0)
                  read_data[read_port] = {{24{sparse_value0[7]}}, sparse_value0};
                else if (sparse_pattern < 6 && element_position == sparse_position1)
                  read_data[read_port] = {{24{sparse_value1[7]}}, sparse_value1};
                else
                  read_data[read_port] = 32'sd0;
              end
              default: begin
                if (PARAM_WIDTH[read_tensor] == 1)
                  read_data[read_port] = PARAM_SIGNED[read_tensor]
                      ? {{24{packed_word[7]}}, packed_word[7:0]}
                      : {24'd0, packed_word[7:0]};
                else
                  read_data[read_port] = packed_word;
              end
            endcase
          end
        end
      end
    end
  endgenerate

  generate
    if (PARAM_COUNT == 0) begin : gen_empty_parameters
      always @(*) begin
        selected_id = 0;
        full = 1;
      end
      assign param_ready = 1'b0;
    end else begin : gen_parameter_status
      always @(*) begin
        selected_id = param_id < PARAM_COUNT ? param_id : 0;
        full = 1;
        for (tensor = 0; tensor < PARAM_COUNT; tensor = tensor + 1)
          if (counts[tensor] != PARAM_WORD_COUNT[tensor])
            full = 0;
      end
      assign param_ready = accept_enable && param_id < PARAM_COUNT &&
                           counts[selected_id] < PARAM_WORD_COUNT[selected_id];
    end
  endgenerate

  always @(posedge clk) begin
    if (reset) begin
      for (tensor = 0; tensor < PARAM_COUNT; tensor = tensor + 1)
        counts[tensor] <= 0;
    end else if (param_valid && param_ready) begin
      values[(PARAM_STORAGE_BASE[selected_id] + counts[selected_id]) % BANKS]
            [(PARAM_STORAGE_BASE[selected_id] + counts[selected_id]) / BANKS]
          <= param_data;
      counts[selected_id] <= counts[selected_id] + 1;
    end
  end
endmodule
/* verilator lint_on UNUSED */
/* verilator lint_on WIDTH */
