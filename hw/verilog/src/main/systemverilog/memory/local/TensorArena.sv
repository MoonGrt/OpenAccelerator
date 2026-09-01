// Compiler-sized activation storage shared by one network transaction.
//
// Addresses are word indices supplied by the generated scheduler. Reads are
// asynchronous to preserve the executor's established one-cycle operator
// cadence; writes are committed on the rising edge. A later banked
// implementation can keep this contract while changing only this module.
module TensorArena #(
    parameter integer ELEMENTS = 1,
    parameter integer READ_PORTS = 1,
    parameter integer WRITE_PORTS = 1,
    parameter integer BANKS = 4
) (
    input  wire                       clk,
    input  wire [31:0]                read_address [0:READ_PORTS - 1],
    output wire signed [31:0]         read_data [0:READ_PORTS - 1],
    input  wire                       write_valid [0:WRITE_PORTS - 1],
    output reg                        write_ready [0:WRITE_PORTS - 1],
    input  wire [31:0]                write_address [0:WRITE_PORTS - 1],
    input  wire signed [31:0]         write_data [0:WRITE_PORTS - 1],
    output reg                        write_conflict
);
  localparam integer BANK_DEPTH = (ELEMENTS + BANKS - 1) / BANKS;
  reg signed [31:0] storage [0:BANKS - 1][0:BANK_DEPTH - 1];
  integer write_port;
  integer earlier_write_port;

  initial begin
    if (BANKS < 1 || (BANKS & (BANKS - 1)) != 0)
      $fatal(1, "TensorArena BANKS must be a positive power of two");
  end

  genvar port;
  generate
    for (port = 0; port < READ_PORTS; port = port + 1) begin : g_read_port
      assign read_data[port] = read_address[port] < ELEMENTS
          ? storage[read_address[port] % BANKS][read_address[port] / BANKS]
          : 32'sd0;
    end
  endgenerate

  // Each physical bank has one write port. Different banks accept requests in
  // parallel; same-bank requests use deterministic lowest-port priority.
  always @(*) begin
    write_conflict = 1'b0;
    for (write_port = 0; write_port < WRITE_PORTS; write_port = write_port + 1) begin
      write_ready[write_port] = write_address[write_port] < ELEMENTS;
      for (earlier_write_port = 0;
           earlier_write_port < write_port;
           earlier_write_port = earlier_write_port + 1) begin
        if (write_valid[earlier_write_port] &&
            write_address[earlier_write_port] < ELEMENTS &&
            write_address[earlier_write_port] % BANKS ==
                write_address[write_port] % BANKS) begin
          write_ready[write_port] = 1'b0;
          if (write_valid[write_port])
            write_conflict = 1'b1;
        end
      end
    end
  end

  always @(posedge clk) begin
    for (write_port = 0; write_port < WRITE_PORTS; write_port = write_port + 1) begin
      if (write_valid[write_port] && write_ready[write_port])
        storage[write_address[write_port] % BANKS][write_address[write_port] / BANKS]
            <= write_data[write_port];
    end
  end

  generate
    for (genvar checked_port = 0; checked_port < WRITE_PORTS; checked_port = checked_port + 1) begin : gen_write_assertions
      always @(posedge clk) begin
        if (write_valid[checked_port] && write_ready[checked_port])
          assert (write_address[checked_port] < ELEMENTS)
            else $error("TensorArena accepted an out-of-range write");
      end
      for (genvar other_port = checked_port + 1; other_port < WRITE_PORTS; other_port = other_port + 1) begin : gen_bank_assertions
        always @(posedge clk) begin
          if (write_valid[checked_port] && write_ready[checked_port] &&
              write_valid[other_port] && write_ready[other_port])
            assert (write_address[checked_port] % BANKS !=
                    write_address[other_port] % BANKS)
              else $error("TensorArena accepted two writes for one bank");
        end
      end
    end
  endgenerate

endmodule
