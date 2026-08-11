// Backend-native schema-v1 sequential network executor.
// OpenAccelDescriptorPkg is generated independently for this backend.
module OpenAccelNetwork (
  input wire clk, input wire reset, input wire enable,
  input wire param_valid, output wire param_ready,
  input wire [1:0] param_kind, input wire signed [31:0] param_data,
  input wire input_valid, output wire input_ready,
  input wire signed [7:0] input_data,
  output wire score_valid, input wire score_ready,
  output wire [15:0] score_index, output wire signed [31:0] score_data,
  output wire class_valid, input wire class_ready,
  output wire [15:0] class_data
);
  import OpenAccelDescriptorPkg::*;

  localparam integer KERNEL_DEPTH = OA_KERNEL_COUNT > 0 ? OA_KERNEL_COUNT : 1;
  localparam integer WEIGHT_DEPTH = OA_WEIGHT_COUNT > 0 ? OA_WEIGHT_COUNT : 1;
  localparam integer BIAS_DEPTH = OA_BIAS_COUNT > 0 ? OA_BIAS_COUNT : 1;
  localparam integer SHIFT_DEPTH = OA_SHIFT_COUNT > 0 ? OA_SHIFT_COUNT : 1;
  localparam [3:0] S_INPUT=0, S_LAYER=1, S_MAC=2, S_COPY=3, S_POOL=4,
                   S_GAP=5, S_LN_SUM=6, S_LN_VAR=7, S_LN_OUT=8,
                   S_SCORE=9, S_CLASS=10;
  localparam integer OP_CONV=1, OP_DEPTHWISE=2, OP_POINTWISE=3,
      OP_IDENTITY=4, OP_RELU=5, OP_RELU6=6, OP_LEAKY=7,
      OP_HARDSWISH=8, OP_GELU=9, OP_MAXPOOL=10, OP_AVGPOOL=11,
      OP_GAP=12, OP_FLATTEN=13, OP_LINEAR=14, OP_LAYERNORM=15;

  reg signed [7:0] kernels [0:KERNEL_DEPTH-1];
  reg signed [7:0] weights [0:WEIGHT_DEPTH-1];
  reg signed [31:0] biases [0:BIAS_DEPTH-1];
  reg [5:0] shifts [0:SHIFT_DEPTH-1];
  reg signed [7:0] activation0 [0:OA_MAX_TENSOR-1];
  reg signed [7:0] activation1 [0:OA_MAX_TENSOR-1];
  reg signed [31:0] logits [0:OA_SCORE_COUNT-1];

  integer kernel_count, weight_count, bias_count, shift_count, input_count;
  integer layer_index, output_index, inner_index;
  integer source_index, weight_index, inner_limit;
  integer oc, out_row, out_col, in_channel, kernel_row, kernel_col;
  integer local_channel, group_index, group_in, group_out;
  integer pool_row, pool_col;
  reg source_bank;
  reg [3:0] state;
  reg signed [63:0] accumulator, sum_value, mean_value, variance_value;
  reg [31:0] denominator;
  reg signed [31:0] best_score;
  reg [15:0] best_class;

  wire parameters_full = kernel_count == OA_KERNEL_COUNT &&
                         weight_count == OA_WEIGHT_COUNT &&
                         bias_count == OA_BIAS_COUNT && shift_count == OA_SHIFT_COUNT;
  assign param_ready = state == S_INPUT && input_count == 0 &&
      ((param_kind == 0 && kernel_count < OA_KERNEL_COUNT) ||
       (param_kind == 1 && weight_count < OA_WEIGHT_COUNT) ||
       (param_kind == 2 && bias_count < OA_BIAS_COUNT) ||
       (param_kind == 3 && shift_count < OA_SHIFT_COUNT));
  assign input_ready = state == S_INPUT && parameters_full && enable && !param_valid;
  assign score_valid = state == S_SCORE;
  assign score_index = output_index[15:0];
  assign score_data = logits[output_index];
  assign class_valid = state == S_CLASS;
  assign class_data = best_class;

  function automatic signed [7:0] read_activation(input integer address);
    begin read_activation = source_bank ? activation1[address] : activation0[address]; end
  endfunction

  function automatic signed [63:0] round_div(
      input signed [63:0] value, input signed [63:0] divisor);
    reg signed [63:0] magnitude;
    begin
      if (value < 0) begin
        magnitude = -value;
        round_div = -((magnitude + divisor/2) / divisor);
      end else round_div = (value + divisor/2) / divisor;
    end
  endfunction

  function automatic signed [7:0] saturate8(input signed [63:0] value);
    begin
      if (value > 127) saturate8 = 127;
      else if (value < -128) saturate8 = -128;
      else saturate8 = value[7:0];
    end
  endfunction

  function automatic [31:0] integer_sqrt(input [63:0] value);
    integer bit_index;
    reg [31:0] root, trial;
    reg [63:0] trial_square;
    begin
      root = 0;
      for (bit_index=31; bit_index>=0; bit_index=bit_index-1) begin
        trial = root | (32'd1 << bit_index);
        trial_square = trial * trial;
        if (trial_square <= value) root = trial;
      end
      integer_sqrt = root;
    end
  endfunction

  task automatic write_destination(input integer address, input signed [7:0] value);
    begin
      if (source_bank) activation0[address] <= value;
      else activation1[address] <= value;
    end
  endtask

  task automatic advance_layer;
    begin
      source_bank <= ~source_bank;
      output_index <= 0; inner_index <= 0; accumulator <= 0;
      if (layer_index == OA_LAYER_COUNT-1) begin
        state <= S_SCORE; output_index <= 0;
        best_score <= -32'sh80000000; best_class <= 0;
      end else begin layer_index <= layer_index+1; state <= S_LAYER; end
    end
  endtask

  always @(*) begin
    source_index=0; weight_index=0; inner_limit=1;
    oc=0; out_row=0; out_col=0; in_channel=0;
    kernel_row=0; kernel_col=0; local_channel=0;
    group_index=0; group_in=1; group_out=1; pool_row=0; pool_col=0;
    if (layer_index < OA_LAYER_COUNT) begin
      if (OA_OP[layer_index] == OP_LINEAR) begin
        inner_limit=OA_IN_E[layer_index]; source_index=inner_index;
        weight_index=OA_WEIGHT_OFFSET[layer_index]+output_index*inner_limit+inner_index;
      end else if (OA_OP[layer_index] == OP_CONV ||
                   OA_OP[layer_index] == OP_DEPTHWISE || OA_OP[layer_index] == OP_POINTWISE) begin
        group_in=OA_IN_C[layer_index]/OA_GROUPS[layer_index];
        group_out=OA_OUT_C[layer_index]/OA_GROUPS[layer_index];
        inner_limit=group_in*OA_KH[layer_index]*OA_KW[layer_index];
        oc=output_index/(OA_OUT_H[layer_index]*OA_OUT_W[layer_index]);
        out_row=(output_index/OA_OUT_W[layer_index])%OA_OUT_H[layer_index];
        out_col=output_index%OA_OUT_W[layer_index];
        local_channel=inner_index/(OA_KH[layer_index]*OA_KW[layer_index]);
        kernel_row=(inner_index/OA_KW[layer_index])%OA_KH[layer_index];
        kernel_col=inner_index%OA_KW[layer_index];
        group_index=oc/group_out; in_channel=group_index*group_in+local_channel;
        source_index=in_channel*OA_IN_H[layer_index]*OA_IN_W[layer_index]+
          (out_row*OA_SH[layer_index]+kernel_row)*OA_IN_W[layer_index]+
          out_col*OA_SW[layer_index]+kernel_col;
        weight_index=OA_WEIGHT_OFFSET[layer_index]+oc*inner_limit+inner_index;
      end else if (OA_OP[layer_index] == OP_MAXPOOL || OA_OP[layer_index] == OP_AVGPOOL) begin
        inner_limit=4; oc=output_index/(OA_OUT_H[layer_index]*OA_OUT_W[layer_index]);
        out_row=(output_index/OA_OUT_W[layer_index])%OA_OUT_H[layer_index];
        out_col=output_index%OA_OUT_W[layer_index];
        pool_row=inner_index/2; pool_col=inner_index%2;
        source_index=oc*OA_IN_H[layer_index]*OA_IN_W[layer_index]+
          (out_row*2+pool_row)*OA_IN_W[layer_index]+out_col*2+pool_col;
      end else if (OA_OP[layer_index] == OP_GAP) begin
        inner_limit=OA_IN_H[layer_index]*OA_IN_W[layer_index];
        source_index=output_index*inner_limit+inner_index;
      end else source_index=output_index;
    end
  end

  reg signed [63:0] next_acc, transformed, difference, square, next_variance;
  reg signed [7:0] sample, result8;
  reg [31:0] root_value;
  always @(posedge clk) begin
    if (reset) begin
      state<=S_INPUT; kernel_count<=0; weight_count<=0; bias_count<=0;
      shift_count<=0; input_count<=0; layer_index<=0; output_index<=0;
      inner_index<=0; source_bank<=0; accumulator<=0; sum_value<=0;
      mean_value<=0; variance_value<=0; denominator<=1;
      best_score<=-32'sh80000000; best_class<=0;
    end else begin
      case (state)
        S_INPUT: begin
          if (param_valid && param_ready) begin
            case (param_kind)
              0: begin kernels[kernel_count]<=param_data[7:0]; kernel_count<=kernel_count+1; end
              1: begin weights[weight_count]<=param_data[7:0]; weight_count<=weight_count+1; end
              2: begin biases[bias_count]<=param_data; bias_count<=bias_count+1; end
              3: begin shifts[shift_count]<=param_data[5:0]; shift_count<=shift_count+1; end
            endcase
          end else if (input_valid && input_ready) begin
            activation0[input_count]<=input_data;
            if (input_count == OA_INPUT_COUNT-1) begin
              input_count<=0; layer_index<=0; output_index<=0; inner_index<=0;
              source_bank<=0; state<=S_LAYER;
            end else input_count<=input_count+1;
          end
        end
        S_LAYER: begin
          output_index<=0; inner_index<=0; accumulator<=0;
          sum_value<=0; variance_value<=0;
          case (OA_OP[layer_index])
            OP_CONV,OP_DEPTHWISE,OP_POINTWISE,OP_LINEAR: begin
              accumulator<=biases[OA_BIAS_OFFSET[layer_index]]; state<=S_MAC;
            end
            OP_MAXPOOL,OP_AVGPOOL: state<=S_POOL;
            OP_GAP: state<=S_GAP;
            OP_LAYERNORM: state<=S_LN_SUM;
            default: state<=S_COPY;
          endcase
        end
        S_MAC: begin
          sample=read_activation(source_index);
          if (OA_WEIGHT_KIND[layer_index] == 0)
            next_acc=accumulator+sample*kernels[weight_index];
          else next_acc=accumulator+sample*weights[weight_index];
          if (inner_index == inner_limit-1) begin
            if (OA_SHIFT_OFFSET[layer_index] >= 0)
              transformed=shifts[OA_SHIFT_OFFSET[layer_index]] == 63 ? 0 :
                round_div(next_acc,64'sd1 <<< shifts[OA_SHIFT_OFFSET[layer_index]]);
            else transformed=next_acc;
            if (layer_index == OA_LAYER_COUNT-1) logits[output_index]<=transformed[31:0];
            else begin result8=saturate8(transformed); write_destination(output_index,result8); end
            inner_index<=0;
            if (output_index == OA_OUT_E[layer_index]-1) advance_layer();
            else begin
              output_index<=output_index+1;
              if (OA_OP[layer_index] == OP_LINEAR)
                accumulator<=biases[OA_BIAS_OFFSET[layer_index]+output_index+1];
              else
                accumulator<=biases[OA_BIAS_OFFSET[layer_index]+
                  ((output_index+1)/(OA_OUT_H[layer_index]*OA_OUT_W[layer_index]))];
            end
          end else begin accumulator<=next_acc; inner_index<=inner_index+1; end
        end
        S_COPY: begin
          sample=read_activation(output_index);
          case (OA_OP[layer_index])
            OP_RELU: result8=sample<0 ? 0 : sample;
            OP_RELU6: result8=sample<0 ? 0 :
                (sample>OA_PARAMETER[layer_index] ? OA_PARAMETER[layer_index] : sample);
            OP_LEAKY: result8=sample<0 ? saturate8(round_div(sample*OA_PARAMETER[layer_index],128)) : sample;
            OP_HARDSWISH: begin
              if (sample<=-48) result8=0;
              else if (sample>=48) result8=sample;
              else result8=saturate8(round_div(sample*(sample+48),96));
            end
            OP_GELU: result8=OA_GELU[$unsigned(sample)+128];
            default: result8=sample;
          endcase
          write_destination(output_index,result8);
          if (output_index == OA_OUT_E[layer_index]-1) advance_layer();
          else output_index<=output_index+1;
        end
        S_POOL: begin
          sample=read_activation(source_index);
          if (OA_OP[layer_index] == OP_MAXPOOL)
            next_acc=(inner_index==0 || sample>accumulator) ? sample : accumulator;
          else next_acc=accumulator+sample;
          if (inner_index == 3) begin
            transformed=OA_OP[layer_index]==OP_AVGPOOL ? round_div(next_acc,4) : next_acc;
            result8=saturate8(transformed); write_destination(output_index,result8);
            inner_index<=0; accumulator<=0;
            if (output_index == OA_OUT_E[layer_index]-1) advance_layer();
            else output_index<=output_index+1;
          end else begin accumulator<=next_acc; inner_index<=inner_index+1; end
        end
        S_GAP: begin
          next_acc=accumulator+read_activation(source_index);
          if (inner_index == inner_limit-1) begin
            result8=saturate8(round_div(next_acc,inner_limit));
            write_destination(output_index,result8); inner_index<=0; accumulator<=0;
            if (output_index == OA_OUT_E[layer_index]-1) advance_layer();
            else output_index<=output_index+1;
          end else begin accumulator<=next_acc; inner_index<=inner_index+1; end
        end
        S_LN_SUM: begin
          next_acc=sum_value+read_activation(inner_index);
          if (inner_index == OA_IN_E[layer_index]-1) begin
            mean_value<=next_acc/OA_IN_E[layer_index]; inner_index<=0;
            variance_value<=0; state<=S_LN_VAR;
          end else begin sum_value<=next_acc; inner_index<=inner_index+1; end
        end
        S_LN_VAR: begin
          difference=read_activation(inner_index)-mean_value;
          square=difference*difference; next_variance=variance_value+square;
          if (inner_index == OA_IN_E[layer_index]-1) begin
            root_value=integer_sqrt(next_variance/OA_IN_E[layer_index]);
            denominator<=root_value==0 ? 1 : root_value;
            inner_index<=0; output_index<=0; state<=S_LN_OUT;
          end else begin variance_value<=next_variance; inner_index<=inner_index+1; end
        end
        S_LN_OUT: begin
          difference=read_activation(output_index)-mean_value;
          transformed=difference*OA_PARAMETER[layer_index]/$signed({1'b0,denominator});
          result8=saturate8(transformed); write_destination(output_index,result8);
          if (output_index == OA_OUT_E[layer_index]-1) advance_layer();
          else output_index<=output_index+1;
        end
        S_SCORE: if (score_ready) begin
          if (logits[output_index]>best_score) begin
            best_score<=logits[output_index]; best_class<=output_index[15:0];
          end
          if (output_index == OA_SCORE_COUNT-1) begin
            if (logits[output_index]>best_score) best_class<=output_index[15:0];
            state<=S_CLASS;
          end else output_index<=output_index+1;
        end
        S_CLASS: if (class_ready) begin state<=S_INPUT; input_count<=0; end
        default: state<=S_INPUT;
      endcase
    end
  end
endmodule
