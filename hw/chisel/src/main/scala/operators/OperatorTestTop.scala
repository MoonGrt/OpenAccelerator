package operators

import chisel3._
import compute.primitive.{NNMac, NNRequantize}
import operators.activation.NNActivation
import operators.cnn.NNPool2x2
import operators.cnn.{NNConv2D, NNDepthwiseConv2D, NNFullyConnected, NNPointwiseConv2D}
import operators.cnn.NNGlobalAveragePool
import operators.tensor.{NNConcat, NNElementwise, NNFlatten, NNLayoutConvert}
import memory.local.{NNStreamFIFO, NNTensorWindowBuffer}
import operators.norm.NNLayerNorm

/** Common combinational wrapper used by the cross-backend operator regression. */
class OperatorTestTop extends RawModule {
  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val mac_lhs = IO(Input(SInt(8.W)))
  val mac_rhs = IO(Input(SInt(8.W)))
  val mac_acc = IO(Input(SInt(32.W)))
  val mac_result = IO(Output(SInt(32.W)))

  val quant_value = IO(Input(SInt(32.W)))
  val quant_shift = IO(Input(UInt(6.W)))
  val quant_round_nearest = IO(Input(Bool()))
  val quant_unsigned_output = IO(Input(Bool()))
  val quant_result = IO(Output(UInt(8.W)))

  val activation_value = IO(Input(SInt(8.W)))
  val activation_mode = IO(Input(UInt(3.W)))
  val activation_param = IO(Input(UInt(8.W)))
  val activation_result = IO(Output(SInt(8.W)))

  val pool_a = IO(Input(SInt(8.W)))
  val pool_b = IO(Input(SInt(8.W)))
  val pool_c = IO(Input(SInt(8.W)))
  val pool_d = IO(Input(SInt(8.W)))
  val pool_mode = IO(Input(Bool()))
  val pool_result = IO(Output(SInt(8.W)))

  val element_lhs = IO(Input(SInt(8.W)))
  val element_rhs = IO(Input(SInt(8.W)))
  val element_mode = IO(Input(UInt(2.W)))
  val element_result = IO(Output(SInt(32.W)))

  val window_input_valid = IO(Input(Bool()))
  val window_input_ready = IO(Output(Bool()))
  val window_input_data = IO(Input(SInt(8.W)))
  val window_output_valid = IO(Output(Bool()))
  val window_output_ready = IO(Input(Bool()))
  val window_0 = IO(Output(SInt(8.W)))
  val window_1 = IO(Output(SInt(8.W)))
  val window_2 = IO(Output(SInt(8.W)))
  val window_3 = IO(Output(SInt(8.W)))
  val window_4 = IO(Output(SInt(8.W)))
  val window_5 = IO(Output(SInt(8.W)))
  val window_6 = IO(Output(SInt(8.W)))
  val window_7 = IO(Output(SInt(8.W)))
  val window_8 = IO(Output(SInt(8.W)))

  val conv_input_data = IO(Input(UInt(32.W)))
  val conv_weight_data = IO(Input(UInt(32.W)))
  val conv_bias = IO(Input(SInt(32.W)))
  val conv_result = IO(Output(SInt(32.W)))
  val depthwise_result = IO(Output(SInt(32.W)))
  val pointwise_result = IO(Output(SInt(32.W)))
  val fully_connected_result = IO(Output(SInt(32.W)))
  val gap_input_valid = IO(Input(Bool()))
  val gap_input_ready = IO(Output(Bool()))
  val gap_input_data = IO(Input(SInt(8.W)))
  val gap_output_valid = IO(Output(Bool()))
  val gap_output_ready = IO(Input(Bool()))
  val gap_output_data = IO(Output(SInt(8.W)))
  val fifo_input_valid = IO(Input(Bool()))
  val fifo_input_ready = IO(Output(Bool()))
  val fifo_input_data = IO(Input(SInt(8.W)))
  val fifo_output_valid = IO(Output(Bool()))
  val fifo_output_ready = IO(Input(Bool()))
  val fifo_output_data = IO(Output(SInt(8.W)))
  val concat_a_valid = IO(Input(Bool()))
  val concat_a_ready = IO(Output(Bool()))
  val concat_a_data = IO(Input(SInt(8.W)))
  val concat_b_valid = IO(Input(Bool()))
  val concat_b_ready = IO(Output(Bool()))
  val concat_b_data = IO(Input(SInt(8.W)))
  val concat_output_valid = IO(Output(Bool()))
  val concat_output_ready = IO(Input(Bool()))
  val concat_output_data = IO(Output(SInt(8.W)))
  val flatten_input_valid = IO(Input(Bool()))
  val flatten_input_ready = IO(Output(Bool()))
  val flatten_input_data = IO(Input(SInt(8.W)))
  val flatten_output_valid = IO(Output(Bool()))
  val flatten_output_ready = IO(Input(Bool()))
  val flatten_output_data = IO(Output(SInt(8.W)))
  val layout_input_valid = IO(Input(Bool()))
  val layout_input_ready = IO(Output(Bool()))
  val layout_input_data = IO(Input(SInt(8.W)))
  val layout_output_valid = IO(Output(Bool()))
  val layout_output_ready = IO(Input(Bool()))
  val layout_output_data = IO(Output(SInt(8.W)))
  val layernorm_input_valid = IO(Input(Bool()))
  val layernorm_input_ready = IO(Output(Bool()))
  val layernorm_input_data = IO(Input(SInt(8.W)))
  val layernorm_output_valid = IO(Output(Bool()))
  val layernorm_output_ready = IO(Input(Bool()))
  val layernorm_output_data = IO(Output(SInt(8.W)))

  val mac = Module(new NNMac)
  mac.lhs := mac_lhs; mac.rhs := mac_rhs; mac.acc := mac_acc
  mac_result := mac.result

  val quant = Module(new NNRequantize)
  quant.value := quant_value; quant.shift := quant_shift
  quant.round_nearest := quant_round_nearest
  quant.unsigned_output := quant_unsigned_output
  quant_result := quant.result

  val activation = Module(new NNActivation)
  activation.value := activation_value; activation.mode := activation_mode
  activation.activation_param := activation_param
  activation_result := activation.result

  val pool = Module(new NNPool2x2)
  pool.a := pool_a; pool.b := pool_b; pool.c := pool_c; pool.d := pool_d
  pool.mode := pool_mode; pool_result := pool.result

  val elementwise = Module(new NNElementwise)
  elementwise.lhs := element_lhs; elementwise.rhs := element_rhs
  elementwise.mode := element_mode; element_result := elementwise.result

  val windowBuffer = withClockAndReset(clk, reset) {
    Module(new NNTensorWindowBuffer(5, 4, 3, 1))
  }
  windowBuffer.io.input_valid := window_input_valid
  window_input_ready := windowBuffer.io.input_ready
  windowBuffer.io.input_data := window_input_data
  window_output_valid := windowBuffer.io.output_valid
  windowBuffer.io.output_ready := window_output_ready
  val windowData = windowBuffer.io.output_window
  window_0 := windowData(7, 0).asSInt
  window_1 := windowData(15, 8).asSInt
  window_2 := windowData(23, 16).asSInt
  window_3 := windowData(31, 24).asSInt
  window_4 := windowData(39, 32).asSInt
  window_5 := windowData(47, 40).asSInt
  window_6 := windowData(55, 48).asSInt
  window_7 := windowData(63, 56).asSInt
  window_8 := windowData(71, 64).asSInt

  val standardConv = Module(new NNConv2D(1, 2))
  standardConv.input_data := conv_input_data
  standardConv.weight_data := conv_weight_data
  standardConv.bias := conv_bias
  conv_result := standardConv.result
  val depthwiseConv = Module(new NNDepthwiseConv2D(2))
  depthwiseConv.input_data := conv_input_data
  depthwiseConv.weight_data := conv_weight_data
  depthwiseConv.bias := conv_bias
  depthwise_result := depthwiseConv.result
  val pointwiseConv = Module(new NNPointwiseConv2D(4))
  pointwiseConv.input_data := conv_input_data
  pointwiseConv.weight_data := conv_weight_data
  pointwiseConv.bias := conv_bias
  pointwise_result := pointwiseConv.result
  val fullyConnected = Module(new NNFullyConnected(4))
  fullyConnected.input_data := conv_input_data
  fullyConnected.weight_data := conv_weight_data
  fullyConnected.bias := conv_bias
  fully_connected_result := fullyConnected.result

  val gap = withClockAndReset(clk, reset) { Module(new NNGlobalAveragePool(5)) }
  gap.io.input_valid := gap_input_valid; gap_input_ready := gap.io.input_ready
  gap.io.input_data := gap_input_data; gap_output_valid := gap.io.output_valid
  gap.io.output_ready := gap_output_ready; gap_output_data := gap.io.output_data

  val fifo = withClockAndReset(clk, reset) { Module(new NNStreamFIFO(4)) }
  fifo.io.input_valid := fifo_input_valid; fifo_input_ready := fifo.io.input_ready
  fifo.io.input_data := fifo_input_data; fifo_output_valid := fifo.io.output_valid
  fifo.io.output_ready := fifo_output_ready; fifo_output_data := fifo.io.output_data

  val concat = withClockAndReset(clk, reset) { Module(new NNConcat(2, 3)) }
  concat.io.a_valid := concat_a_valid; concat_a_ready := concat.io.a_ready
  concat.io.a_data := concat_a_data; concat.io.b_valid := concat_b_valid
  concat_b_ready := concat.io.b_ready; concat.io.b_data := concat_b_data
  concat_output_valid := concat.io.output_valid
  concat.io.output_ready := concat_output_ready
  concat_output_data := concat.io.output_data

  val flatten = Module(new NNFlatten)
  flatten.input_valid := flatten_input_valid
  flatten_input_ready := flatten.input_ready
  flatten.input_data := flatten_input_data
  flatten_output_valid := flatten.output_valid
  flatten.output_ready := flatten_output_ready
  flatten_output_data := flatten.output_data

  val layout = withClockAndReset(clk, reset) { Module(new NNLayoutConvert(2, 2, 2, true)) }
  layout.io.input_valid := layout_input_valid
  layout_input_ready := layout.io.input_ready
  layout.io.input_data := layout_input_data
  layout_output_valid := layout.io.output_valid
  layout.io.output_ready := layout_output_ready
  layout_output_data := layout.io.output_data

  val layerNorm = withClockAndReset(clk, reset) { Module(new NNLayerNorm(4, 32)) }
  layerNorm.io.input_valid := layernorm_input_valid
  layernorm_input_ready := layerNorm.io.input_ready
  layerNorm.io.input_data := layernorm_input_data
  layernorm_output_valid := layerNorm.io.output_valid
  layerNorm.io.output_ready := layernorm_output_ready
  layernorm_output_data := layerNorm.io.output_data
}

object OperatorTestTopElaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/chisel/operators"
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new OperatorTestTop,
      Array("--target-dir", target),
      Array("--disable-all-randomization"))
  }
}
