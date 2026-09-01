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
  val int4_lhs = IO(Input(UInt(32.W)))
  val int4_weights = IO(Input(UInt(16.W)))
  val int4_bias = IO(Input(SInt(32.W)))
  val int4_result = IO(Output(SInt(32.W)))
  val mixed_lhs = IO(Input(UInt(32.W)))
  val mixed_dense_weights = IO(Input(UInt(32.W)))
  val mixed_compact_weights = IO(Input(UInt(16.W)))
  val mixed_use_int4 = IO(Input(Bool()))
  val mixed_bias = IO(Input(SInt(32.W)))
  val mixed_result = IO(Output(SInt(32.W)))
  val sparse_lhs = IO(Input(UInt(32.W)))
  val sparse_dense_weights = IO(Input(UInt(32.W)))
  val sparse_compact_weights = IO(Input(UInt(16.W)))
  val sparse_indices = IO(Input(UInt(4.W)))
  val sparse_use_2of4 = IO(Input(Bool()))
  val sparse_bias = IO(Input(SInt(32.W)))
  val sparse_pattern_valid = IO(Output(Bool()))
  val sparse_result = IO(Output(SInt(32.W)))
  val lut_value = IO(Input(SInt(8.W)))
  val lut_mode = IO(Input(UInt(2.W)))
  val lut_result = IO(Output(SInt(8.W)))

  val quant_value = IO(Input(SInt(32.W)))
  val quant_shift = IO(Input(UInt(6.W)))
  val quant_round_nearest = IO(Input(Bool()))
  val quant_unsigned_output = IO(Input(Bool()))
  val quant_result = IO(Output(UInt(8.W)))
  val channel_quant_value = IO(Input(SInt(32.W)))
  val channel_quant_multiplier = IO(Input(SInt(32.W)))
  val channel_quant_shift = IO(Input(UInt(6.W)))
  val channel_quant_result = IO(Output(SInt(8.W)))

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
  val channel_depthwise_input_valid = IO(Input(Bool()))
  val channel_depthwise_input_ready = IO(Output(Bool()))
  val channel_depthwise_input_data = IO(Input(UInt(64.W)))
  val channel_depthwise_weight_data = IO(Input(UInt(64.W)))
  val channel_depthwise_bias_data = IO(Input(UInt(64.W)))
  val channel_depthwise_lane_mask = IO(Input(UInt(2.W)))
  val channel_depthwise_output_valid = IO(Output(Bool()))
  val channel_depthwise_output_ready = IO(Input(Bool()))
  val channel_depthwise_output_data = IO(Output(UInt(64.W)))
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
  val arbiter_input_valid = IO(Input(UInt(3.W)))
  val arbiter_input_ready = IO(Output(UInt(3.W)))
  val arbiter_input_data = IO(Input(UInt(24.W)))
  val arbiter_output_valid = IO(Output(Bool()))
  val arbiter_output_ready = IO(Input(Bool()))
  val arbiter_output_data = IO(Output(UInt(8.W)))
  val arbiter_output_index = IO(Output(UInt(2.W)))
  val tensor_clear = IO(Input(Bool()))
  val tensor_write_valid = IO(Input(UInt(4.W)))
  val tensor_write_ready = IO(Output(UInt(4.W)))
  val tensor_write_address = IO(Input(UInt(16.W)))
  val tensor_write_data = IO(Input(UInt(32.W)))
  val tensor_write_conflict = IO(Output(Bool()))
  val tensor_read_address = IO(Input(UInt(8.W)))
  val tensor_read_data = IO(Output(UInt(16.W)))
  val tensor_transaction_valid = IO(Output(Bool()))
  val reference_write_valid = IO(Input(Bool()))
  val reference_write_ready = IO(Output(Bool()))
  val reference_write_address = IO(Input(UInt(2.W)))
  val reference_write_data = IO(Input(SInt(8.W)))
  val reference_read_address = IO(Input(UInt(6.W)))
  val reference_read_data = IO(Output(UInt(24.W)))
  val reference_consumer_valid = IO(Output(UInt(3.W)))
  val reference_consumer_release = IO(Input(UInt(3.W)))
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
  val split_input_valid = IO(Input(Bool()))
  val split_input_ready = IO(Output(Bool()))
  val split_input_data = IO(Input(UInt(8.W)))
  val split_output_valid = IO(Output(UInt(2.W)))
  val split_output_ready = IO(Input(UInt(2.W)))
  val split_output_data = IO(Output(UInt(16.W)))
  val layernorm_input_valid = IO(Input(Bool()))
  val layernorm_input_ready = IO(Output(Bool()))
  val layernorm_input_data = IO(Input(SInt(8.W)))
  val layernorm_output_valid = IO(Output(Bool()))
  val layernorm_output_ready = IO(Input(Bool()))
  val layernorm_output_data = IO(Output(SInt(8.W)))
  val rmsnorm_input_valid = IO(Input(Bool()))
  val rmsnorm_input_ready = IO(Output(Bool()))
  val rmsnorm_input_data = IO(Input(SInt(8.W)))
  val rmsnorm_input_gamma = IO(Input(SInt(8.W)))
  val rmsnorm_output_valid = IO(Output(Bool()))
  val rmsnorm_output_ready = IO(Input(Bool()))
  val rmsnorm_output_data = IO(Output(SInt(8.W)))
  val masked_softmax_input_valid = IO(Input(Bool()))
  val masked_softmax_input_ready = IO(Output(Bool()))
  val masked_softmax_input_data = IO(Input(SInt(8.W)))
  val masked_softmax_input_mask = IO(Input(Bool()))
  val masked_softmax_output_valid = IO(Output(Bool()))
  val masked_softmax_output_ready = IO(Input(Bool()))
  val masked_softmax_output_data = IO(Output(SInt(8.W)))
  val rope_input_valid = IO(Input(Bool()))
  val rope_input_ready = IO(Output(Bool()))
  val rope_input_even = IO(Input(SInt(8.W)))
  val rope_input_odd = IO(Input(SInt(8.W)))
  val rope_input_cos = IO(Input(SInt(16.W)))
  val rope_input_sin = IO(Input(SInt(16.W)))
  val rope_output_valid = IO(Output(Bool()))
  val rope_output_ready = IO(Input(Bool()))
  val rope_output_even = IO(Output(SInt(8.W)))
  val rope_output_odd = IO(Output(SInt(8.W)))
  val embedding_parameter_valid = IO(Input(Bool()))
  val embedding_parameter_ready = IO(Output(Bool()))
  val embedding_parameter_data = IO(Input(SInt(8.W)))
  val embedding_table_loaded = IO(Output(Bool()))
  val embedding_token_valid = IO(Input(Bool()))
  val embedding_token_ready = IO(Output(Bool()))
  val embedding_token_id = IO(Input(UInt(16.W)))
  val embedding_token_error = IO(Output(Bool()))
  val embedding_output_valid = IO(Output(Bool()))
  val embedding_output_ready = IO(Input(Bool()))
  val embedding_output_data = IO(Output(SInt(8.W)))
  val embedding_output_index = IO(Output(UInt(2.W)))
  val embedding_output_last = IO(Output(Bool()))
  val kv_clear = IO(Input(Bool()))
  val kv_append_valid = IO(Input(Bool()))
  val kv_append_ready = IO(Output(Bool()))
  val kv_append_key = IO(Input(SInt(8.W)))
  val kv_append_value = IO(Input(SInt(8.W)))
  val kv_visible_tokens = IO(Output(UInt(3.W)))
  val kv_full = IO(Output(Bool()))
  val kv_read_valid = IO(Input(Bool()))
  val kv_read_ready = IO(Output(Bool()))
  val kv_read_is_value = IO(Input(Bool()))
  val kv_read_token = IO(Input(UInt(2.W)))
  val kv_read_element = IO(Input(UInt(2.W)))
  val kv_read_error = IO(Output(Bool()))
  val kv_response_valid = IO(Output(Bool()))
  val kv_response_ready = IO(Input(Bool()))
  val kv_response_data = IO(Output(SInt(8.W)))

  val primitive = Module(new PrimitiveTestTop)
  primitive.io.macLhs := mac_lhs; primitive.io.macRhs := mac_rhs
  primitive.io.macAcc := mac_acc; mac_result := primitive.io.macResult
  primitive.io.dotLhs := dot_lhs; primitive.io.dotRhs := dot_rhs
  primitive.io.dotBias := dot_bias; dot_result := primitive.io.dotResult
  primitive.io.int4Lhs := int4_lhs; primitive.io.int4Weights := int4_weights
  primitive.io.int4Bias := int4_bias; int4_result := primitive.io.int4Result
  primitive.io.mixedLhs := mixed_lhs; primitive.io.mixedDenseWeights := mixed_dense_weights
  primitive.io.mixedCompactWeights := mixed_compact_weights
  primitive.io.mixedUseInt4 := mixed_use_int4
  primitive.io.mixedBias := mixed_bias; mixed_result := primitive.io.mixedResult
  primitive.io.sparseLhs := sparse_lhs; primitive.io.sparseDenseWeights := sparse_dense_weights
  primitive.io.sparseCompactWeights := sparse_compact_weights
  primitive.io.sparseIndices := sparse_indices; primitive.io.sparseUse2of4 := sparse_use_2of4
  primitive.io.sparseBias := sparse_bias
  sparse_pattern_valid := primitive.io.sparsePatternValid
  sparse_result := primitive.io.sparseResult
  primitive.io.lutValue := lut_value; primitive.io.lutMode := lut_mode
  lut_result := primitive.io.lutResult
  primitive.io.quantValue := quant_value; primitive.io.quantShift := quant_shift
  primitive.io.quantRoundNearest := quant_round_nearest
  primitive.io.quantUnsignedOutput := quant_unsigned_output
  quant_result := primitive.io.quantResult
  primitive.io.channelQuantValue := channel_quant_value
  primitive.io.channelQuantMultiplier := channel_quant_multiplier
  primitive.io.channelQuantShift := channel_quant_shift
  channel_quant_result := primitive.io.channelQuantResult
  primitive.io.activationValue := activation_value
  primitive.io.activationMode := activation_mode
  primitive.io.activationParam := activation_param
  activation_result := primitive.io.activationResult

  val cnn = withClockAndReset(clk, reset)(Module(new CnnTestTop))
  cnn.io.poolA := pool_a; cnn.io.poolB := pool_b; cnn.io.poolC := pool_c
  cnn.io.poolD := pool_d; cnn.io.poolMode := pool_mode; pool_result := cnn.io.poolResult
  cnn.io.inputData := conv_input_data; cnn.io.weightData := conv_weight_data
  cnn.io.bias := conv_bias; conv_result := cnn.io.convResult
  depthwise_result := cnn.io.depthwiseResult; pointwise_result := cnn.io.pointwiseResult
  fully_connected_result := cnn.io.fullyConnectedResult
  cnn.io.channelDepthwiseInputValid := channel_depthwise_input_valid
  channel_depthwise_input_ready := cnn.io.channelDepthwiseInputReady
  cnn.io.channelDepthwiseInputData := channel_depthwise_input_data
  cnn.io.channelDepthwiseWeightData := channel_depthwise_weight_data
  cnn.io.channelDepthwiseBiasData := channel_depthwise_bias_data
  cnn.io.channelDepthwiseLaneMask := channel_depthwise_lane_mask
  channel_depthwise_output_valid := cnn.io.channelDepthwiseOutputValid
  cnn.io.channelDepthwiseOutputReady := channel_depthwise_output_ready
  channel_depthwise_output_data := cnn.io.channelDepthwiseOutputData
  cnn.io.gapInputValid := gap_input_valid; gap_input_ready := cnn.io.gapInputReady
  cnn.io.gapInputData := gap_input_data; gap_output_valid := cnn.io.gapOutputValid
  cnn.io.gapOutputReady := gap_output_ready; gap_output_data := cnn.io.gapOutputData

  val tensor = withClockAndReset(clk, reset)(Module(new TensorTestTop))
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
  tensor.io.splitInputValid := split_input_valid
  split_input_ready := tensor.io.splitInputReady
  tensor.io.splitInputData := split_input_data
  split_output_valid := tensor.io.splitOutputValid
  tensor.io.splitOutputReady := split_output_ready
  split_output_data := tensor.io.splitOutputData

  val memoryStream = withClockAndReset(clk, reset)(Module(new MemoryStreamTestTop))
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
  memoryStream.io.arbiterInputValid := arbiter_input_valid
  arbiter_input_ready := memoryStream.io.arbiterInputReady
  memoryStream.io.arbiterInputData := arbiter_input_data
  arbiter_output_valid := memoryStream.io.arbiterOutputValid
  memoryStream.io.arbiterOutputReady := arbiter_output_ready
  arbiter_output_data := memoryStream.io.arbiterOutputData
  arbiter_output_index := memoryStream.io.arbiterOutputIndex
  memoryStream.io.tensorClear := tensor_clear
  memoryStream.io.tensorWriteValid := tensor_write_valid
  tensor_write_ready := memoryStream.io.tensorWriteReady
  memoryStream.io.tensorWriteAddress := tensor_write_address
  memoryStream.io.tensorWriteData := tensor_write_data
  tensor_write_conflict := memoryStream.io.tensorWriteConflict
  memoryStream.io.tensorReadAddress := tensor_read_address
  tensor_read_data := memoryStream.io.tensorReadData
  tensor_transaction_valid := memoryStream.io.tensorTransactionValid
  memoryStream.io.referenceWriteValid := reference_write_valid
  reference_write_ready := memoryStream.io.referenceWriteReady
  memoryStream.io.referenceWriteAddress := reference_write_address
  memoryStream.io.referenceWriteData := reference_write_data
  memoryStream.io.referenceReadAddress := reference_read_address
  reference_read_data := memoryStream.io.referenceReadData
  reference_consumer_valid := memoryStream.io.referenceConsumerValid
  memoryStream.io.referenceConsumerRelease := reference_consumer_release
  memoryStream.io.embeddingParameterValid := embedding_parameter_valid
  embedding_parameter_ready := memoryStream.io.embeddingParameterReady
  memoryStream.io.embeddingParameterData := embedding_parameter_data
  embedding_table_loaded := memoryStream.io.embeddingTableLoaded
  memoryStream.io.embeddingTokenValid := embedding_token_valid
  embedding_token_ready := memoryStream.io.embeddingTokenReady
  memoryStream.io.embeddingTokenId := embedding_token_id
  embedding_token_error := memoryStream.io.embeddingTokenError
  embedding_output_valid := memoryStream.io.embeddingOutputValid
  memoryStream.io.embeddingOutputReady := embedding_output_ready
  embedding_output_data := memoryStream.io.embeddingOutputData
  embedding_output_index := memoryStream.io.embeddingOutputIndex
  embedding_output_last := memoryStream.io.embeddingOutputLast
  memoryStream.io.kvClear := kv_clear
  memoryStream.io.kvAppendValid := kv_append_valid
  kv_append_ready := memoryStream.io.kvAppendReady
  memoryStream.io.kvAppendKey := kv_append_key
  memoryStream.io.kvAppendValue := kv_append_value
  kv_visible_tokens := memoryStream.io.kvVisibleTokens
  kv_full := memoryStream.io.kvFull
  memoryStream.io.kvReadValid := kv_read_valid
  kv_read_ready := memoryStream.io.kvReadReady
  memoryStream.io.kvReadIsValue := kv_read_is_value
  memoryStream.io.kvReadToken := kv_read_token
  memoryStream.io.kvReadElement := kv_read_element
  kv_read_error := memoryStream.io.kvReadError
  kv_response_valid := memoryStream.io.kvResponseValid
  memoryStream.io.kvResponseReady := kv_response_ready
  kv_response_data := memoryStream.io.kvResponseData

  val normalization = withClockAndReset(clk, reset)(Module(new NormalizationTestTop))
  normalization.io.inputValid := layernorm_input_valid
  layernorm_input_ready := normalization.io.inputReady
  normalization.io.inputData := layernorm_input_data
  layernorm_output_valid := normalization.io.outputValid
  normalization.io.outputReady := layernorm_output_ready
  layernorm_output_data := normalization.io.outputData
  normalization.io.rmsInputValid := rmsnorm_input_valid
  rmsnorm_input_ready := normalization.io.rmsInputReady
  normalization.io.rmsInputData := rmsnorm_input_data
  normalization.io.rmsInputGamma := rmsnorm_input_gamma
  rmsnorm_output_valid := normalization.io.rmsOutputValid
  normalization.io.rmsOutputReady := rmsnorm_output_ready
  rmsnorm_output_data := normalization.io.rmsOutputData
  normalization.io.maskedInputValid := masked_softmax_input_valid
  masked_softmax_input_ready := normalization.io.maskedInputReady
  normalization.io.maskedInputData := masked_softmax_input_data
  normalization.io.maskedInputMask := masked_softmax_input_mask
  masked_softmax_output_valid := normalization.io.maskedOutputValid
  normalization.io.maskedOutputReady := masked_softmax_output_ready
  masked_softmax_output_data := normalization.io.maskedOutputData
  normalization.io.ropeInputValid := rope_input_valid
  rope_input_ready := normalization.io.ropeInputReady
  normalization.io.ropeInputEven := rope_input_even
  normalization.io.ropeInputOdd := rope_input_odd
  normalization.io.ropeInputCos := rope_input_cos
  normalization.io.ropeInputSin := rope_input_sin
  rope_output_valid := normalization.io.ropeOutputValid
  normalization.io.ropeOutputReady := rope_output_ready
  rope_output_even := normalization.io.ropeOutputEven
  rope_output_odd := normalization.io.ropeOutputOdd
}

object OperatorTestTopElaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/chisel/operators"
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new OperatorTestTop,
      Array("--target-dir", target),
      Array("--disable-all-randomization")
    )
  }
}
