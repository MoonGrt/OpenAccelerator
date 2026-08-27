// One combinational signed-int8 2x2 max/average pooling cell.
module Pool2D (
  input  wire signed [7:0] a,
  input  wire signed [7:0] b,
  input  wire signed [7:0] c,
  input  wire signed [7:0] d,
  input  wire              mode,
  output reg  signed [7:0] result
);
  reg signed [7:0] maximum;
  reg signed [31:0] sum;
  reg signed [7:0] average;

  always @(*) begin
    maximum = a;
    if (b > maximum) maximum = b;
    if (c > maximum) maximum = c;
    if (d > maximum) maximum = d;
    sum = {{24{a[7]}}, a} + {{24{b[7]}}, b} +
          {{24{c[7]}}, c} + {{24{d[7]}}, d};
    // A four-int8 sum divided by four is provably representable as int8.
    /* verilator lint_off WIDTH */
    average = sum / 4;
    /* verilator lint_on WIDTH */
    if (mode)
      result = average;
    else
      result = maximum;
  end
endmodule
