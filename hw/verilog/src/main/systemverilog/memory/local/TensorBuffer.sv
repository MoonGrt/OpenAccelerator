// Transaction-tagged tensor storage with deterministic bank arbitration.
//
// Logical address A maps to bank A % BANKS and row A / BANKS. A bank accepts
// at most one write per cycle; when several ports request the same bank, the
// lowest port wins. Rewriting an address is legal but does not advance the
// unique-element completion count.
module TensorBuffer #(
    parameter integer DATA_WIDTH = 8,
    parameter integer ELEMENTS = 16,
    parameter integer READ_PORTS = 2,
    parameter integer WRITE_PORTS = 4,
    parameter integer BANKS = 4,
    parameter integer ADDRESS_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS)
) (
    input  wire                                      clk,
    input  wire                                      reset,
    input  wire                                      clear,
    input  wire [WRITE_PORTS-1:0]                    write_valid,
    output reg  [WRITE_PORTS-1:0]                    write_ready,
    input  wire [WRITE_PORTS*ADDRESS_WIDTH-1:0]      write_address,
    input  wire signed [WRITE_PORTS*DATA_WIDTH-1:0]  write_data,
    output reg                                       write_conflict,
    input  wire [READ_PORTS*ADDRESS_WIDTH-1:0]       read_address,
    output reg signed [READ_PORTS*DATA_WIDTH-1:0]    read_data,
    output reg                                       transaction_valid
);
  localparam integer BANK_DEPTH = (ELEMENTS + BANKS - 1) / BANKS;
  localparam integer COUNT_WIDTH = $clog2(ELEMENTS + 1);

  reg signed [DATA_WIDTH-1:0] memory [0:BANKS-1][0:BANK_DEPTH-1];
  reg [ELEMENTS-1:0] written;
  reg [COUNT_WIDTH-1:0] unique_writes;
  reg [COUNT_WIDTH-1:0] new_write_count;
  reg [31:0] expanded_write_address [0:WRITE_PORTS-1];
  reg [31:0] expanded_read_address [0:READ_PORTS-1];
  integer port;
  integer earlier_port;

  initial begin
    if (DATA_WIDTH < 1 || ELEMENTS < 1 || READ_PORTS < 1 || WRITE_PORTS < 1)
      $fatal(1, "TensorBuffer dimensions must be positive");
    if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
      $fatal(1, "TensorBuffer BANKS must be a positive power of two");
    if (ADDRESS_WIDTH > 32)
      $fatal(1, "TensorBuffer addresses wider than 32 bits are unsupported");
  end

  always @(*) begin
    for (port = 0; port < WRITE_PORTS; port = port + 1)
      expanded_write_address[port] =
          {{(32-ADDRESS_WIDTH){1'b0}},
           write_address[port*ADDRESS_WIDTH +: ADDRESS_WIDTH]};
    for (port = 0; port < READ_PORTS; port = port + 1)
      expanded_read_address[port] =
          {{(32-ADDRESS_WIDTH){1'b0}},
           read_address[port*ADDRESS_WIDTH +: ADDRESS_WIDTH]};
  end

  always @(*) begin
    write_ready = {WRITE_PORTS{1'b0}};
    write_conflict = 1'b0;
    for (port = 0; port < WRITE_PORTS; port = port + 1) begin
      if (!reset && !clear && !transaction_valid &&
          expanded_write_address[port] < ELEMENTS) begin
        write_ready[port] = 1'b1;
        for (earlier_port = 0; earlier_port < port; earlier_port = earlier_port + 1) begin
          if (write_valid[earlier_port] &&
              expanded_write_address[earlier_port] < ELEMENTS &&
              expanded_write_address[earlier_port] % BANKS ==
                  expanded_write_address[port] % BANKS) begin
            write_ready[port] = 1'b0;
            if (write_valid[port])
              write_conflict = 1'b1;
          end
        end
      end
    end
  end

  always @(*) begin
    read_data = {(READ_PORTS*DATA_WIDTH){1'b0}};
    for (port = 0; port < READ_PORTS; port = port + 1) begin
      if (expanded_read_address[port] < ELEMENTS)
        read_data[port*DATA_WIDTH +: DATA_WIDTH] =
            memory[expanded_read_address[port] % BANKS]
                  [expanded_read_address[port] / BANKS];
    end
  end

  always @(*) begin
    new_write_count = {COUNT_WIDTH{1'b0}};
    for (port = 0; port < WRITE_PORTS; port = port + 1) begin
      if (write_valid[port] && write_ready[port] &&
          !written[expanded_write_address[port]])
        new_write_count = new_write_count + {{(COUNT_WIDTH-1){1'b0}}, 1'b1};
    end
  end

  always @(posedge clk) begin
    if (reset || clear) begin
      written <= {ELEMENTS{1'b0}};
      unique_writes <= {COUNT_WIDTH{1'b0}};
      transaction_valid <= 1'b0;
    end else if (!transaction_valid) begin
      for (port = 0; port < WRITE_PORTS; port = port + 1) begin
        if (write_valid[port] && write_ready[port]) begin
          memory[expanded_write_address[port] % BANKS]
                [expanded_write_address[port] / BANKS] <=
              write_data[port*DATA_WIDTH +: DATA_WIDTH];
          if (!written[expanded_write_address[port]])
            written[expanded_write_address[port]] <= 1'b1;
        end
      end
      if (new_write_count != 0) begin
        if (unique_writes + new_write_count >= COUNT_WIDTH'(ELEMENTS)) begin
          unique_writes <= COUNT_WIDTH'(ELEMENTS);
          transaction_valid <= 1'b1;
        end else begin
          unique_writes <= unique_writes + new_write_count;
        end
      end
    end
  end

  // Synthesizable protocol invariants. These assertions describe guarantees
  // made by this component rather than assumptions about its caller.
  generate
    for (genvar checked_port = 0; checked_port < WRITE_PORTS; checked_port = checked_port + 1) begin : gen_write_protocol_assertions
      always @(posedge clk) begin
        if (!reset && write_ready[checked_port]) begin
          assert (expanded_write_address[checked_port] < ELEMENTS)
            else $error("TensorBuffer accepted an out-of-range write address");
          assert (!clear && !transaction_valid)
            else $error("TensorBuffer accepted a write while unavailable");
        end
      end
      for (genvar other_port = checked_port + 1; other_port < WRITE_PORTS; other_port = other_port + 1) begin : gen_bank_exclusion_assertions
        always @(posedge clk) begin
          if (!reset && write_valid[checked_port] && write_ready[checked_port] &&
              write_valid[other_port] && write_ready[other_port]) begin
            assert (expanded_write_address[checked_port] % BANKS !=
                    expanded_write_address[other_port] % BANKS)
              else $error("TensorBuffer accepted two writes for one bank");
          end
        end
      end
    end
  endgenerate

  always @(posedge clk) begin
    if (!reset) begin
      assert (!(transaction_valid && (|write_ready)))
        else $error("TensorBuffer advertised capacity for a complete transaction");
      assert (!(clear && (|write_ready)))
        else $error("TensorBuffer advertised capacity during clear");
    end
  end
endmodule
