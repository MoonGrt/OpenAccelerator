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

  wire convolution_active = state == S_CONV1 || state == S_CONV2;
  wire fully_connected_active = state == S_FC1 || state == S_FC2 || state == S_FC3;
  wire second_convolution = state == S_CONV2;

  wire [12:0] window_address;
  LeNet5WindowBuffer window_buffer (
    .second_layer(second_convolution),
    .row(row[4:0]),
    .col(col[4:0]),
    .tap(tap[7:0]),
    .address(window_address)
  );

  wire [11:0] kernel_address;
  LeNet5StreamMap kernel_map (
    .second_layer(second_convolution),
    .output_channel(oc[3:0]),
    .tap(tap[7:0]),
    .address(kernel_address)
  );

  reg signed [7:0] convolution_lhs;
  reg signed [7:0] convolution_rhs;
  wire signed [31:0] convolution_next;
  LeNet5Convolution convolution_mac (
    .acc(accumulator),
    .lhs(convolution_lhs),
    .rhs(convolution_rhs),
    .next(convolution_next)
  );

  reg signed [7:0] fully_connected_value;
  reg signed [7:0] fully_connected_weight;
  wire signed [31:0] fully_connected_next;
  LeNet5FullConnect fully_connected_mac (
    .acc(accumulator),
    .value(fully_connected_value),
    .weight(fully_connected_weight),
    .next(fully_connected_next)
  );

  wire signed [31:0] mac_next = convolution_active ? convolution_next :
                                  fully_connected_active ? fully_connected_next :
                                  accumulator;

  reg [5:0] activation_shift;
  wire signed [7:0] activated_value;
  LeNet5Activation activation (
    .value(mac_next),
    .shift(activation_shift),
    .result(activated_value)
  );

  always @(*) begin
    convolution_lhs = 0;
    convolution_rhs = 0;
    fully_connected_value = 0;
    fully_connected_weight = 0;
    activation_shift = 0;
    case (state)
      S_CONV1: begin
        convolution_lhs = image[window_address[9:0]];
        convolution_rhs = kernels[kernel_address];
        activation_shift = shifts[0];
      end
      S_CONV2: begin
        convolution_lhs = pool1[window_address[9:0]];
        convolution_rhs = kernels[kernel_address];
        activation_shift = shifts[1];
      end
      S_FC1: begin
        fully_connected_value = pool2[tap];
        fully_connected_weight = weights[neuron * 256 + tap];
        activation_shift = shifts[2];
      end
      S_FC2: begin
        fully_connected_value = fc1[tap];
        fully_connected_weight = weights[30720 + neuron * 120 + tap];
        activation_shift = shifts[3];
      end
      S_FC3: begin
        fully_connected_value = fc2[tap];
        fully_connected_weight = weights[40800 + neuron * 84 + tap];
      end
      default: begin end
    endcase
  end

  wire [11:0] pool1_oc = {7'd0, oc[4:0]};
  wire [11:0] pool1_row = {7'd0, row[4:0]};
  wire [11:0] pool1_col = {7'd0, col[4:0]};
  wire [11:0] pool1_base = pool1_oc * 12'd576 +
                           pool1_row * 12'd48 + pool1_col * 12'd2;
  wire signed [7:0] pool1_value;
  LeNet5MaxPool first_pool (
    .a(conv1[pool1_base]),
    .b(conv1[pool1_base + 12'd1]),
    .c(conv1[pool1_base + 12'd24]),
    .d(conv1[pool1_base + 12'd25]),
    .result(pool1_value)
  );

  wire [9:0] pool2_oc = {5'd0, oc[4:0]};
  wire [9:0] pool2_row = {5'd0, row[4:0]};
  wire [9:0] pool2_col = {5'd0, col[4:0]};
  wire [9:0] pool2_base = pool2_oc * 10'd64 +
                          pool2_row * 10'd16 + pool2_col * 10'd2;
  wire signed [7:0] pool2_value;
  LeNet5MaxPool second_pool (
    .a(conv2[pool2_base]),
    .b(conv2[pool2_base + 10'd1]),
    .c(conv2[pool2_base + 10'd8]),
    .d(conv2[pool2_base + 10'd9]),
    .result(pool2_value)
  );

  wire signed [31:0] selected_score;
  wire [3:0] selected_class;
  LeNet5Max class_max (
    .best_score(best_score),
    .candidate_score(mac_next),
    .best_class(best_class),
    .candidate_class(neuron[3:0]),
    .selected_score(selected_score),
    .selected_class(selected_class)
  );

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
          conv1[oc*576 + row*24 + col] <= activated_value; tap <= 0;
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
          conv2[oc*64 + row*8 + col] <= activated_value; tap <= 0;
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
          fc1[neuron] <= activated_value; tap <= 0;
          if (neuron == 119) begin neuron <= 0; state <= S_FC2; accumulator <= biases[142]; end
          else begin neuron <= neuron + 1; accumulator <= biases[22 + neuron + 1]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_FC2: if (tap == 119) begin
          fc2[neuron] <= activated_value; tap <= 0;
          if (neuron == 83) begin neuron <= 0; state <= S_FC3; accumulator <= biases[226]; end
          else begin neuron <= neuron + 1; accumulator <= biases[142 + neuron + 1]; end
        end else begin accumulator <= mac_next; tap <= tap + 1; end
        S_FC3: if (tap == 83) begin
          scores[neuron] <= mac_next; tap <= 0;
          if (neuron == 0) begin best_score <= mac_next; best_class <= 0; end
          else begin best_score <= selected_score; best_class <= selected_class; end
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
