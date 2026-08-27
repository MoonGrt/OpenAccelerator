package operators

import chisel3._
import compute.primitive.{DotProduct, Mac, Requantize}
import operators.activation.{Activation, ActivationLut}
import operators.cnn.Pool2D
import operators.cnn.{Conv2D, DepthwiseConv2D, FullyConnected, PointwiseConv2D}
import operators.cnn.GlobalAveragePool
import operators.tensor.{Concat, Elementwise, Flatten, LayoutConvert}
import memory.local.{StreamFIFO, TensorWindowBuffer}
import operators.norm.LayerNorm

/** Common combinational wrapper used by the cross-backend operator regression. */
class OperatorTestTop extends RawModule {
  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val mac_lhs = IO(Input(SInt(8.W)))
  val mac_rhs = IO(Input(SInt(8.W)))
  val mac_acc = IO(Input(SInt(32.W)))
  val mac_result = IO(Output(SInt(32.W)))
  val dot_lhs = IO(Input(UInt(32.W)))
  val dot_rhs = IO(Input(UInt(32.W)))
  val dot_bias = IO(Input(SInt(32.W)))
  val dot_result = IO(Output(SInt(32.W)))
  val lut_value = IO(Input(SInt(8.W)))
  val lut_mode = IO(Input(UInt(2.W)))
  val lut_result = IO(Output(SInt(8.W)))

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

  val primitive = Module(new PrimitiveTestTop)
  primitive.io.macLhs := mac_lhs; primitive.io.macRhs := mac_rhs
  primitive.io.macAcc := mac_acc; mac_result := primitive.io.macResult
  primitive.io.dotLhs := dot_lhs; primitive.io.dotRhs := dot_rhs
  primitive.io.dotBias := dot_bias; dot_result := primitive.io.dotResult
  primitive.io.lutValue := lut_value; primitive.io.lutMode := lut_mode
  lut_result := primitive.io.lutResult
  primitive.io.quantValue := quant_value; primitive.io.quantShift := quant_shift
  primitive.io.quantRoundNearest := quant_round_nearest
  primitive.io.quantUnsignedOutput := quant_unsigned_output
  quant_result := primitive.io.quantResult
  primitive.io.activationValue := activation_value
  primitive.io.activationMode := activation_mode
  primitive.io.activationParam := activation_param
  activation_result := primitive.io.activationResult

  val cnn = withClockAndReset(clk, reset) { Module(new CnnTestTop) }
  cnn.io.poolA := pool_a; cnn.io.poolB := pool_b; cnn.io.poolC := pool_c
  cnn.io.poolD := pool_d; cnn.io.poolMode := pool_mode; pool_result := cnn.io.poolResult
  cnn.io.inputData := conv_input_data; cnn.io.weightData := conv_weight_data
  cnn.io.bias := conv_bias; conv_result := cnn.io.convResult
  depthwise_result := cnn.io.depthwiseResult; pointwise_result := cnn.io.pointwiseResult
  fully_connected_result := cnn.io.fullyConnectedResult
  cnn.io.gapInputValid := gap_input_valid; gap_input_ready := cnn.io.gapInputReady
  cnn.io.gapInputData := gap_input_data; gap_output_valid := cnn.io.gapOutputValid
  cnn.io.gapOutputReady := gap_output_ready; gap_output_data := cnn.io.gapOutputData

  val tensor = withClockAndReset(clk, reset) { Module(new TensorTestTop) }
  tensor.io.lhs := element_lhs; tensor.io.rhs := element_rhs
  tensor.io.mode := element_mode; element_result := tensor.io.result
  tensor.io.concatAValid := concat_a_valid; concat_a_ready := tensor.io.concatAReady
  tensor.io.concatAData := concat_a_data; tensor.io.concatBValid := concat_b_valid
  concat_b_ready := tensor.io.concatBReady; tensor.io.concatBData := concat_b_data
  concat_output_valid := tensor.io.concatOutputValid
  tensor.io.concatOutputReady := concat_output_ready
  concat_output_data := tensor.io.concatOutputData
  tensor.io.flattenInputValid := flatten_input_valid
  flatten_input_ready := tensor.io.flattenInputReady
  tensor.io.flattenInputData := flatten_input_data
  flatten_output_valid := tensor.io.flattenOutputValid
  tensor.io.flattenOutputReady := flatten_output_ready
  flatten_output_data := tensor.io.flattenOutputData
  tensor.io.layoutInputValid := layout_input_valid
  layout_input_ready := tensor.io.layoutInputReady
  tensor.io.layoutInputData := layout_input_data
  layout_output_valid := tensor.io.layoutOutputValid
  tensor.io.layoutOutputReady := layout_output_ready
  layout_output_data := tensor.io.layoutOutputData

  val memoryStream = withClockAndReset(clk, reset) { Module(new MemoryStreamTestTop) }
  memoryStream.io.windowInputValid := window_input_valid
  window_input_ready := memoryStream.io.windowInputReady
  memoryStream.io.windowInputData := window_input_data
  window_output_valid := memoryStream.io.windowOutputValid
  memoryStream.io.windowOutputReady := window_output_ready
  window_0 := memoryStream.io.windows(0); window_1 := memoryStream.io.windows(1)
  window_2 := memoryStream.io.windows(2); window_3 := memoryStream.io.windows(3)
  window_4 := memoryStream.io.windows(4); window_5 := memoryStream.io.windows(5)
  window_6 := memoryStream.io.windows(6); window_7 := memoryStream.io.windows(7)
  window_8 := memoryStream.io.windows(8)
  memoryStream.io.fifoInputValid := fifo_input_valid
  fifo_input_ready := memoryStream.io.fifoInputReady
  memoryStream.io.fifoInputData := fifo_input_data
  fifo_output_valid := memoryStream.io.fifoOutputValid
  memoryStream.io.fifoOutputReady := fifo_output_ready
  fifo_output_data := memoryStream.io.fifoOutputData

  val normalization = withClockAndReset(clk, reset) { Module(new NormalizationTestTop) }
  normalization.io.inputValid := layernorm_input_valid
  layernorm_input_ready := normalization.io.inputReady
  normalization.io.inputData := layernorm_input_data
  layernorm_output_valid := normalization.io.outputValid
  normalization.io.outputReady := layernorm_output_ready
  layernorm_output_data := normalization.io.outputData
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
