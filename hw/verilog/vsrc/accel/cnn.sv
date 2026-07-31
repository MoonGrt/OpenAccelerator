// Modern 28x28 MNIST LeNet-5: 6/16 convolutions and 120/84/10 FC layers.
module LeNet5 (
  input  wire                    clk,
  input  wire                    reset,
  input  wire                    EN,
  input  wire                    kernel_valid,
  output wire                    kernel_ready,
  input  wire signed [7:0]       kernel_data,
  input  wire                    weight_valid,
  output wire                    weight_ready,
  input  wire signed [7:0]       weight_data,
  input  wire                    bias_valid,
  output wire                    bias_ready,
  input  wire signed [31:0]      bias_data,
  input  wire                    shift_valid,
  output wire                    shift_ready,
  input  wire [5:0]              shift_data,
  input  wire                    input_valid,
  output wire                    input_ready,
  input  wire signed [7:0]       input_data,
  output wire                    score_valid,
  input  wire                    score_ready,
  output wire [3:0]              score_index,
  output wire signed [31:0]      score_data,
  output wire                    output_valid,
  input  wire                    output_ready,
  output wire [3:0]              output_payload
);
  localparam S_LOAD = 0, S_CONV1 = 1, S_POOL1 = 2, S_CONV2 = 3;
  localparam S_POOL2 = 4, S_FC1 = 5, S_FC2 = 6, S_FC3 = 7;
  localparam S_SCORE = 8, S_OUTPUT = 9;

  reg [3:0] state;
  reg signed [7:0] image [0:783];
  reg signed [7:0] kernels [0:2549];
  reg signed [7:0] weights [0:41639];
  reg signed [31:0] biases [0:235];
  reg [5:0] shifts [0:3];
  reg signed [7:0] conv1 [0:3455];
  reg signed [7:0] pool1 [0:863];
  reg signed [7:0] conv2 [0:1023];
  reg signed [7:0] pool2 [0:255];
  reg signed [7:0] fc1 [0:119];
  reg signed [7:0] fc2 [0:83];
  reg signed [31:0] scores [0:9];

  integer kernel_count, weight_count, bias_count, shift_count, image_count;
  integer oc, row, col, tap, neuron, score_count;
  integer ic, kr, kc;
  reg signed [31:0] accumulator;
  reg signed [31:0] best_score;
  reg [3:0] best_class;

  wire parameters_loaded = kernel_count == 2550 && weight_count == 41640 &&
                           bias_count == 236 && shift_count == 4;
  assign kernel_ready = state == S_LOAD && image_count == 0 && kernel_count < 2550;
  assign weight_ready = state == S_LOAD && image_count == 0 && weight_count < 41640;
  assign bias_ready = state == S_LOAD && image_count == 0 && bias_count < 236;
  assign shift_ready = state == S_LOAD && image_count == 0 && shift_count < 4;
  assign input_ready = state == S_LOAD && parameters_loaded && EN && image_count < 784;
  assign score_valid = state == S_SCORE;
  assign score_index = score_count[3:0];
  assign score_data = scores[score_count];
  assign output_valid = state == S_OUTPUT;
  assign output_payload = best_class;

  reg signed [7:0] mac_lhs;
  reg signed [7:0] mac_rhs;
  wire signed [15:0] product = mac_lhs * mac_rhs;
  wire signed [31:0] mac_next = accumulator + {{16{product[15]}}, product};

  always @(*) begin
    mac_lhs = 0;
    mac_rhs = 0;
    case (state)
      S_CONV1: begin
        mac_lhs = image[(row + tap / 5) * 28 + col + tap % 5];
        mac_rhs = kernels[oc * 25 + tap];
      end
      S_CONV2: begin
        ic = tap / 25; kr = (tap % 25) / 5; kc = tap % 5;
        mac_lhs = pool1[ic * 144 + (row + kr) * 12 + col + kc];
        mac_rhs = kernels[150 + oc * 150 + tap];
      end
      S_FC1: begin
        mac_lhs = pool2[tap];
        mac_rhs = weights[neuron * 256 + tap];
      end
      S_FC2: begin
        mac_lhs = fc1[tap];
        mac_rhs = weights[30720 + neuron * 120 + tap];
      end
      S_FC3: begin
        mac_lhs = fc2[tap];
        mac_rhs = weights[40800 + neuron * 84 + tap];
      end
      default: begin end
    endcase
  end

  function automatic signed [7:0] activate;
    input signed [31:0] value;
    input [5:0] shift;
    reg signed [63:0] rounded;
    begin
      if (value <= 0) activate = 0;
      else begin
        rounded = {{32{value[31]}}, value};
        if (shift != 0)
          rounded = (rounded + (64'sd1 <<< (shift - 1))) >>> shift;
        if (rounded > 127) activate = 8'sd127;
        else activate = rounded[7:0];
      end
    end
  endfunction

  wire signed [7:0] pool1_value =
    (conv1[oc*576 + row*48 + col*2] > conv1[oc*576 + row*48 + col*2 + 1] ?
      conv1[oc*576 + row*48 + col*2] : conv1[oc*576 + row*48 + col*2 + 1]) >
    (conv1[oc*576 + row*48 + col*2 + 24] > conv1[oc*576 + row*48 + col*2 + 25] ?
      conv1[oc*576 + row*48 + col*2 + 24] : conv1[oc*576 + row*48 + col*2 + 25]) ?
    (conv1[oc*576 + row*48 + col*2] > conv1[oc*576 + row*48 + col*2 + 1] ?
      conv1[oc*576 + row*48 + col*2] : conv1[oc*576 + row*48 + col*2 + 1]) :
    (conv1[oc*576 + row*48 + col*2 + 24] > conv1[oc*576 + row*48 + col*2 + 25] ?
      conv1[oc*576 + row*48 + col*2 + 24] : conv1[oc*576 + row*48 + col*2 + 25]);
  wire signed [7:0] pool2_value =
    (conv2[oc*64 + row*16 + col*2] > conv2[oc*64 + row*16 + col*2 + 1] ?
      conv2[oc*64 + row*16 + col*2] : conv2[oc*64 + row*16 + col*2 + 1]) >
    (conv2[oc*64 + row*16 + col*2 + 8] > conv2[oc*64 + row*16 + col*2 + 9] ?
      conv2[oc*64 + row*16 + col*2 + 8] : conv2[oc*64 + row*16 + col*2 + 9]) ?
    (conv2[oc*64 + row*16 + col*2] > conv2[oc*64 + row*16 + col*2 + 1] ?
      conv2[oc*64 + row*16 + col*2] : conv2[oc*64 + row*16 + col*2 + 1]) :
    (conv2[oc*64 + row*16 + col*2 + 8] > conv2[oc*64 + row*16 + col*2 + 9] ?
      conv2[oc*64 + row*16 + col*2 + 8] : conv2[oc*64 + row*16 + col*2 + 9]);

  always @(posedge clk) begin
    if (reset) begin
      state <= S_LOAD;
      kernel_count <= 0; weight_count <= 0; bias_count <= 0;
      shift_count <= 0; image_count <= 0;
      oc <= 0; row <= 0; col <= 0; tap <= 0; neuron <= 0; score_count <= 0;
      accumulator <= 0; best_score <= 0; best_class <= 0;
    end else begin
      if (kernel_valid && kernel_ready) begin kernels[kernel_count] <= kernel_data; kernel_count <= kernel_count + 1; end
      if (weight_valid && weight_ready) begin weights[weight_count] <= weight_data; weight_count <= weight_count + 1; end
      if (bias_valid && bias_ready) begin biases[bias_count] <= bias_data; bias_count <= bias_count + 1; end
      if (shift_valid && shift_ready) begin shifts[shift_count] <= shift_data; shift_count <= shift_count + 1; end
      if (input_valid && input_ready) begin
        image[image_count] <= input_data;
        image_count <= image_count + 1;
        if (image_count == 783) begin
          state <= S_CONV1; oc <= 0; row <= 0; col <= 0; tap <= 0;
          accumulator <= biases[0];
        end
      end
      case (state)
        S_CONV1: if (tap == 24) begin
          conv1[oc*576 + row*24 + col] <= activate(mac_next, shifts[0]); tap <= 0;
          if (col == 23) begin col <= 0; if (row == 23) begin row <= 0;
            if (oc == 5) begin oc <= 0; state <= S_POOL1; accumulator <= 0; end
            else begin oc <= oc + 1; accumulator <= biases[oc + 1]; end
          end else begin row <= row + 1; accumulator <= biases[oc]; end
          end else begin col <= col + 1; accumulator <= biases[oc]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_POOL1: begin
          pool1[oc*144 + row*12 + col] <= pool1_value;
          if (col == 11) begin col <= 0; if (row == 11) begin row <= 0;
            if (oc == 5) begin oc <= 0; tap <= 0; state <= S_CONV2; accumulator <= biases[6]; end
            else oc <= oc + 1;
          end else row <= row + 1; end else col <= col + 1;
        end
        S_CONV2: if (tap == 149) begin
          conv2[oc*64 + row*8 + col] <= activate(mac_next, shifts[1]); tap <= 0;
          if (col == 7) begin col <= 0; if (row == 7) begin row <= 0;
            if (oc == 15) begin oc <= 0; state <= S_POOL2; accumulator <= 0; end
            else begin oc <= oc + 1; accumulator <= biases[6 + oc + 1]; end
          end else begin row <= row + 1; accumulator <= biases[6 + oc]; end
          end else begin col <= col + 1; accumulator <= biases[6 + oc]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_POOL2: begin
          pool2[oc*16 + row*4 + col] <= pool2_value;
          if (col == 3) begin col <= 0; if (row == 3) begin row <= 0;
            if (oc == 15) begin neuron <= 0; tap <= 0; state <= S_FC1; accumulator <= biases[22]; end
            else oc <= oc + 1;
          end else row <= row + 1; end else col <= col + 1;
        end
        S_FC1: if (tap == 255) begin
          fc1[neuron] <= activate(mac_next, shifts[2]); tap <= 0;
          if (neuron == 119) begin neuron <= 0; state <= S_FC2; accumulator <= biases[142]; end
          else begin neuron <= neuron + 1; accumulator <= biases[22 + neuron + 1]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_FC2: if (tap == 119) begin
          fc2[neuron] <= activate(mac_next, shifts[3]); tap <= 0;
          if (neuron == 83) begin neuron <= 0; state <= S_FC3; accumulator <= biases[226]; end
          else begin neuron <= neuron + 1; accumulator <= biases[142 + neuron + 1]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_FC3: if (tap == 83) begin
          scores[neuron] <= mac_next; tap <= 0;
          if (neuron == 0 || mac_next > best_score) begin best_score <= mac_next; best_class <= neuron[3:0]; end
          if (neuron == 9) begin score_count <= 0; state <= S_SCORE; end
          else begin neuron <= neuron + 1; accumulator <= biases[226 + neuron + 1]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_SCORE: if (score_valid && score_ready) begin
          if (score_count == 9) state <= S_OUTPUT;
          else score_count <= score_count + 1;
        end
        S_OUTPUT: if (output_ready) begin
          state <= S_LOAD; image_count <= 0; oc <= 0; row <= 0; col <= 0;
          tap <= 0; neuron <= 0; best_score <= 0; best_class <= 0;
        end
        default: begin end
      endcase
    end
  end
endmodule
