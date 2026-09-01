// Fixed-length integer root-mean-square normalization with per-element Q6 scale.
module RMSNorm #(
  parameter integer ELEMENTS = 4,
  parameter integer DATA_WIDTH = 8,
  parameter integer ACC_WIDTH = 32,
  parameter integer OUTPUT_SCALE = 16,
  parameter integer GAMMA_FRACTION_BITS = 6
) (
  input  wire                               clk,
  input  wire                               reset,
  input  wire                               input_valid,
  output wire                               input_ready,
  input  wire signed [DATA_WIDTH-1:0]       input_data,
  input  wire signed [DATA_WIDTH-1:0]       input_gamma,
  output wire                               output_valid,
  input  wire                               output_ready,
  output wire signed [DATA_WIDTH-1:0]       output_data
);
  localparam integer INDEX_WIDTH = ELEMENTS <= 1 ? 1 : $clog2(ELEMENTS);
  localparam integer ROOT_WIDTH = (ACC_WIDTH + 1) / 2;
  localparam integer WIDE_WIDTH = 2 * ACC_WIDTH;
  localparam [INDEX_WIDTH-1:0] LAST_INDEX = INDEX_WIDTH'(ELEMENTS - 1);
  localparam signed [ACC_WIDTH-1:0] OUTPUT_SCALE_VALUE = OUTPUT_SCALE;
  localparam signed [ACC_WIDTH-1:0] ROUND_BIAS = 1 <<< (GAMMA_FRACTION_BITS - 1);
  localparam signed [ACC_WIDTH-1:0] DATA_MAXIMUM = (1 <<< (DATA_WIDTH - 1)) - 1;
  localparam signed [ACC_WIDTH-1:0] DATA_MINIMUM = -(1 <<< (DATA_WIDTH - 1));

  reg loading;
  reg [INDEX_WIDTH-1:0] index;
  reg signed [DATA_WIDTH-1:0] samples [0:ELEMENTS-1];
  reg signed [DATA_WIDTH-1:0] gammas [0:ELEMENTS-1];
  reg [ACC_WIDTH-1:0] square_sum;
  reg [ROOT_WIDTH-1:0] denominator;

  wire signed [2*DATA_WIDTH-1:0] input_square_narrow = input_data * input_data;
  wire [ACC_WIDTH-1:0] input_square =
      {{(ACC_WIDTH-2*DATA_WIDTH){1'b0}}, input_square_narrow};
  wire [ACC_WIDTH-1:0] square_sum_next = square_sum + input_square;
  wire [ACC_WIDTH-1:0] mean_square_next = square_sum_next / ELEMENTS;
  wire [ROOT_WIDTH-1:0] next_root;

  wire signed [ACC_WIDTH-1:0] extended_sample =
      {{(ACC_WIDTH-DATA_WIDTH){samples[index][DATA_WIDTH-1]}}, samples[index]};
  wire signed [ACC_WIDTH-1:0] extended_gamma =
      {{(ACC_WIDTH-DATA_WIDTH){gammas[index][DATA_WIDTH-1]}}, gammas[index]};
  wire signed [WIDE_WIDTH-1:0] wide_denominator =
      $signed({{(WIDE_WIDTH-ROOT_WIDTH){1'b0}}, denominator});
  wire signed [WIDE_WIDTH-1:0] wide_round_bias =
      $signed({{ACC_WIDTH{1'b0}}, ROUND_BIAS});
  wire signed [WIDE_WIDTH-1:0] wide_maximum =
      $signed({{ACC_WIDTH{DATA_MAXIMUM[ACC_WIDTH-1]}}, DATA_MAXIMUM});
  wire signed [WIDE_WIDTH-1:0] wide_minimum =
      $signed({{ACC_WIDTH{DATA_MINIMUM[ACC_WIDTH-1]}}, DATA_MINIMUM});
  wire signed [WIDE_WIDTH-1:0] normalized_product = extended_sample * OUTPUT_SCALE_VALUE;
  wire signed [WIDE_WIDTH-1:0] normalized = normalized_product / wide_denominator;
  wire signed [WIDE_WIDTH-1:0] affine_product = normalized * extended_gamma;
  wire signed [WIDE_WIDTH-1:0] magnitude =
      affine_product < 0 ? -affine_product : affine_product;
  wire signed [WIDE_WIDTH-1:0] rounded_magnitude =
      (magnitude + wide_round_bias) >>> GAMMA_FRACTION_BITS;
  wire signed [WIDE_WIDTH-1:0] scaled =
      affine_product < 0 ? -rounded_magnitude : rounded_magnitude;

  function automatic [ROOT_WIDTH-1:0] integer_sqrt(
    input [ACC_WIDTH-1:0] value
  );
    integer bit_index;
    reg [ROOT_WIDTH-1:0] root;
    reg [ROOT_WIDTH-1:0] trial;
    reg [2*ROOT_WIDTH-1:0] trial_square;
    begin
      root = 0;
      for (bit_index = ROOT_WIDTH - 1; bit_index >= 0; bit_index = bit_index - 1) begin
        trial = root | ({{(ROOT_WIDTH-1){1'b0}}, 1'b1} << bit_index);
        trial_square = trial * trial;
        if (trial_square <= value)
          root = trial;
      end
      integer_sqrt = root;
    end
  endfunction

  assign next_root = integer_sqrt(mean_square_next);
  assign input_ready = loading;
  assign output_valid = !loading;
  assign output_data = scaled > wide_maximum ? DATA_MAXIMUM[DATA_WIDTH-1:0] :
                       scaled < wide_minimum ? DATA_MINIMUM[DATA_WIDTH-1:0] :
                       scaled[DATA_WIDTH-1:0];

  initial begin
    if (ELEMENTS < 1)
      $error("RMSNorm requires ELEMENTS >= 1");
    if (DATA_WIDTH < 4 || DATA_WIDTH > 16)
      $error("RMSNorm requires 4 <= DATA_WIDTH <= 16");
    if (ACC_WIDTH < 2 * DATA_WIDTH || ACC_WIDTH > 64)
      $error("RMSNorm accumulator width is insufficient");
    if (OUTPUT_SCALE < 1 || GAMMA_FRACTION_BITS < 1)
      $error("RMSNorm scale parameters must be positive");
  end

  always @(posedge clk) begin
    if (reset) begin
      loading <= 1'b1;
      index <= 0;
      square_sum <= 0;
      denominator <= 1;
    end else if (loading) begin
      if (input_valid && input_ready) begin
        samples[index] <= input_data;
        gammas[index] <= input_gamma;
        if (index == LAST_INDEX) begin
          denominator <= next_root == 0 ? 1 : next_root;
          square_sum <= 0;
          index <= 0;
          loading <= 1'b0;
        end else begin
          square_sum <= square_sum_next;
          index <= index + 1'b1;
        end
      end
    end else if (output_valid && output_ready) begin
      if (index == LAST_INDEX) begin
        index <= 0;
        loading <= 1'b1;
      end else begin
        index <= index + 1'b1;
      end
    end
  end
endmodule
