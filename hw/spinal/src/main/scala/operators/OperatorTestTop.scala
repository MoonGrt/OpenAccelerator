package operators

import spinal.core._
import compute.primitive.{DotProduct, Mac, Requantize}
import operators.activation.{Activation, ActivationLut}
import operators.cnn.Pool2D
import operators.cnn.{Conv2D, DepthwiseConv2D, FullyConnected, PointwiseConv2D}
import operators.cnn.GlobalAveragePool
import operators.tensor.{Concat, Elementwise, Flatten, LayoutConvert}
import memory.local.{StreamFIFO, TensorWindowBuffer}
import operators.norm.LayerNorm

/** Common combinational wrapper used by the cross-backend operator regression. */
class OperatorTestTop extends Component {
  val io = new Bundle {
    val macLhs = in SInt (8 bits)
    val macRhs = in SInt (8 bits)
    val macAcc = in SInt (32 bits)
    val macResult = out SInt (32 bits)
    val dotLhs = in Bits (32 bits)
    val dotRhs = in Bits (32 bits)
    val dotBias = in SInt (32 bits)
    val dotResult = out SInt (32 bits)
    val int4Lhs = in Bits (32 bits)
    val int4Weights = in Bits (16 bits)
    val int4Bias = in SInt (32 bits)
    val int4Result = out SInt (32 bits)
    val mixedLhs = in Bits (32 bits)
    val mixedDenseWeights = in Bits (32 bits)
    val mixedCompactWeights = in Bits (16 bits)
    val mixedUseInt4 = in Bool ()
    val mixedBias = in SInt (32 bits)
    val mixedResult = out SInt (32 bits)
    val sparseLhs = in Bits (32 bits)
    val sparseDenseWeights = in Bits (32 bits)
    val sparseCompactWeights = in Bits (16 bits)
    val sparseIndices = in Bits (4 bits)
    val sparseUse2of4 = in Bool ()
    val sparseBias = in SInt (32 bits)
    val sparsePatternValid = out Bool ()
    val sparseResult = out SInt (32 bits)
    val lutValue = in SInt (8 bits)
    val lutMode = in UInt (2 bits)
    val lutResult = out SInt (8 bits)
    val quantValue = in SInt (32 bits)
    val quantShift = in UInt (6 bits)
    val quantRoundNearest = in Bool ()
    val quantUnsignedOutput = in Bool ()
    val quantResult = out Bits (8 bits)
    val channelQuantValue = in SInt (32 bits)
    val channelQuantMultiplier = in SInt (32 bits)
    val channelQuantShift = in UInt (6 bits)
    val channelQuantResult = out SInt (8 bits)
    val activationValue = in SInt (8 bits)
    val activationMode = in UInt (3 bits)
    val activationParam = in UInt (8 bits)
    val activationResult = out SInt (8 bits)
    val poolA = in SInt (8 bits)
    val poolB = in SInt (8 bits)
    val poolC = in SInt (8 bits)
    val poolD = in SInt (8 bits)
    val poolMode = in Bool ()
    val poolResult = out SInt (8 bits)
    val elementLhs = in SInt (8 bits)
    val elementRhs = in SInt (8 bits)
    val elementMode = in UInt (2 bits)
    val elementResult = out SInt (32 bits)
    val windowInputValid = in Bool ()
    val windowInputReady = out Bool ()
    val windowInputData = in SInt (8 bits)
    val windowOutputValid = out Bool ()
    val windowOutputReady = in Bool ()
    val windows = out Vec (SInt(8 bits), 9)
    val convInputData = in Bits (32 bits)
    val convWeightData = in Bits (32 bits)
    val convBias = in SInt (32 bits)
    val convResult = out SInt (32 bits)
    val depthwiseResult = out SInt (32 bits)
    val pointwiseResult = out SInt (32 bits)
    val fullyConnectedResult = out SInt (32 bits)
    val channelDepthwiseInputValid = in Bool ()
    val channelDepthwiseInputReady = out Bool ()
    val channelDepthwiseInputData = in Bits (64 bits)
    val channelDepthwiseWeightData = in Bits (64 bits)
    val channelDepthwiseBiasData = in Bits (64 bits)
    val channelDepthwiseLaneMask = in Bits (2 bits)
    val channelDepthwiseOutputValid = out Bool ()
    val channelDepthwiseOutputReady = in Bool ()
    val channelDepthwiseOutputData = out Bits (64 bits)
    val gapInputValid = in Bool ()
    val gapInputReady = out Bool ()
    val gapInputData = in SInt (8 bits)
    val gapOutputValid = out Bool ()
    val gapOutputReady = in Bool ()
    val gapOutputData = out SInt (8 bits)
    val fifoInputValid = in Bool ()
    val fifoInputReady = out Bool ()
    val fifoInputData = in SInt (8 bits)
    val fifoOutputValid = out Bool ()
    val fifoOutputReady = in Bool ()
    val fifoOutputData = out SInt (8 bits)
    val arbiterInputValid = in Bits (3 bits)
    val arbiterInputReady = out Bits (3 bits)
    val arbiterInputData = in Bits (24 bits)
    val arbiterOutputValid = out Bool ()
    val arbiterOutputReady = in Bool ()
    val arbiterOutputData = out Bits (8 bits)
    val arbiterOutputIndex = out UInt (2 bits)
    val tensorClear = in Bool ()
    val tensorWriteValid = in Bits (4 bits)
    val tensorWriteReady = out Bits (4 bits)
    val tensorWriteAddress = in Bits (16 bits)
    val tensorWriteData = in Bits (32 bits)
    val tensorWriteConflict = out Bool ()
    val tensorReadAddress = in Bits (8 bits)
    val tensorReadData = out Bits (16 bits)
    val tensorTransactionValid = out Bool ()
    val referenceWriteValid = in Bool ()
    val referenceWriteReady = out Bool ()
    val referenceWriteAddress = in UInt (2 bits)
    val referenceWriteData = in SInt (8 bits)
    val referenceReadAddress = in Bits (6 bits)
    val referenceReadData = out Bits (24 bits)
    val referenceConsumerValid = out Bits (3 bits)
    val referenceConsumerRelease = in Bits (3 bits)
    val concatAValid = in Bool ()
    val concatAReady = out Bool ()
    val concatAData = in SInt (8 bits)
    val concatBValid = in Bool ()
    val concatBReady = out Bool ()
    val concatBData = in SInt (8 bits)
    val concatOutputValid = out Bool ()
    val concatOutputReady = in Bool ()
    val concatOutputData = out SInt (8 bits)
    val flattenInputValid = in Bool ()
    val flattenInputReady = out Bool ()
    val flattenInputData = in SInt (8 bits)
    val flattenOutputValid = out Bool ()
    val flattenOutputReady = in Bool ()
    val flattenOutputData = out SInt (8 bits)
    val layoutInputValid = in Bool ()
    val layoutInputReady = out Bool ()
    val layoutInputData = in SInt (8 bits)
    val layoutOutputValid = out Bool ()
    val layoutOutputReady = in Bool ()
    val layoutOutputData = out SInt (8 bits)
    val splitInputValid = in Bool ()
    val splitInputReady = out Bool ()
    val splitInputData = in Bits (8 bits)
    val splitOutputValid = out Bits (2 bits)
    val splitOutputReady = in Bits (2 bits)
    val splitOutputData = out Bits (16 bits)
    val layernormInputValid = in Bool ()
    val layernormInputReady = out Bool ()
    val layernormInputData = in SInt (8 bits)
    val layernormOutputValid = out Bool ()
    val layernormOutputReady = in Bool ()
    val layernormOutputData = out SInt (8 bits)
    val rmsnormInputValid = in Bool ()
    val rmsnormInputReady = out Bool ()
    val rmsnormInputData = in SInt (8 bits)
    val rmsnormInputGamma = in SInt (8 bits)
    val rmsnormOutputValid = out Bool ()
    val rmsnormOutputReady = in Bool ()
    val rmsnormOutputData = out SInt (8 bits)
    val maskedSoftmaxInputValid = in Bool ()
    val maskedSoftmaxInputReady = out Bool ()
    val maskedSoftmaxInputData = in SInt (8 bits)
    val maskedSoftmaxInputMask = in Bool ()
    val maskedSoftmaxOutputValid = out Bool ()
    val maskedSoftmaxOutputReady = in Bool ()
    val maskedSoftmaxOutputData = out SInt (8 bits)
    val ropeInputValid = in Bool ()
    val ropeInputReady = out Bool ()
    val ropeInputEven = in SInt (8 bits)
    val ropeInputOdd = in SInt (8 bits)
    val ropeInputCos = in SInt (16 bits)
    val ropeInputSin = in SInt (16 bits)
    val ropeOutputValid = out Bool ()
    val ropeOutputReady = in Bool ()
    val ropeOutputEven = out SInt (8 bits)
    val ropeOutputOdd = out SInt (8 bits)
    val embeddingParameterValid = in Bool ()
    val embeddingParameterReady = out Bool ()
    val embeddingParameterData = in SInt (8 bits)
    val embeddingTableLoaded = out Bool ()
    val embeddingTokenValid = in Bool ()
    val embeddingTokenReady = out Bool ()
    val embeddingTokenId = in UInt (16 bits)
    val embeddingTokenError = out Bool ()
    val embeddingOutputValid = out Bool ()
    val embeddingOutputReady = in Bool ()
    val embeddingOutputData = out SInt (8 bits)
    val embeddingOutputIndex = out UInt (2 bits)
    val embeddingOutputLast = out Bool ()
    val kvClear = in Bool ()
    val kvAppendValid = in Bool ()
    val kvAppendReady = out Bool ()
    val kvAppendKey = in SInt (8 bits)
    val kvAppendValue = in SInt (8 bits)
    val kvVisibleTokens = out UInt (3 bits)
    val kvFull = out Bool ()
    val kvReadValid = in Bool ()
    val kvReadReady = out Bool ()
    val kvReadIsValue = in Bool ()
    val kvReadToken = in UInt (2 bits)
    val kvReadElement = in UInt (2 bits)
    val kvReadError = out Bool ()
    val kvResponseValid = out Bool ()
    val kvResponseReady = in Bool ()
    val kvResponseData = out SInt (8 bits)
  }
  noIoPrefix()
  io.macLhs.setName("mac_lhs"); io.macRhs.setName("mac_rhs")
  io.macAcc.setName("mac_acc"); io.macResult.setName("mac_result")
  io.dotLhs.setName("dot_lhs"); io.dotRhs.setName("dot_rhs")
  io.dotBias.setName("dot_bias"); io.dotResult.setName("dot_result")
  io.int4Lhs.setName("int4_lhs"); io.int4Weights.setName("int4_weights")
  io.int4Bias.setName("int4_bias"); io.int4Result.setName("int4_result")
  io.mixedLhs.setName("mixed_lhs"); io.mixedDenseWeights.setName("mixed_dense_weights")
  io.mixedCompactWeights.setName("mixed_compact_weights")
  io.mixedUseInt4.setName("mixed_use_int4")
  io.mixedBias.setName("mixed_bias"); io.mixedResult.setName("mixed_result")
  io.sparseLhs.setName("sparse_lhs"); io.sparseDenseWeights.setName("sparse_dense_weights")
  io.sparseCompactWeights.setName("sparse_compact_weights")
  io.sparseIndices.setName("sparse_indices"); io.sparseUse2of4.setName("sparse_use_2of4")
  io.sparseBias.setName("sparse_bias"); io.sparsePatternValid.setName("sparse_pattern_valid")
  io.sparseResult.setName("sparse_result")
  io.lutValue.setName("lut_value"); io.lutMode.setName("lut_mode")
  io.lutResult.setName("lut_result")
  io.quantValue.setName("quant_value"); io.quantShift.setName("quant_shift")
  io.quantRoundNearest.setName("quant_round_nearest")
  io.quantUnsignedOutput.setName("quant_unsigned_output")
  io.quantResult.setName("quant_result")
  io.channelQuantValue.setName("channel_quant_value")
  io.channelQuantMultiplier.setName("channel_quant_multiplier")
  io.channelQuantShift.setName("channel_quant_shift")
  io.channelQuantResult.setName("channel_quant_result")
  io.activationValue.setName("activation_value")
  io.activationMode.setName("activation_mode")
  io.activationParam.setName("activation_param")
  io.activationResult.setName("activation_result")
  io.poolA.setName("pool_a"); io.poolB.setName("pool_b")
  io.poolC.setName("pool_c"); io.poolD.setName("pool_d")
  io.poolMode.setName("pool_mode"); io.poolResult.setName("pool_result")
  io.elementLhs.setName("element_lhs"); io.elementRhs.setName("element_rhs")
  io.elementMode.setName("element_mode"); io.elementResult.setName("element_result")
  io.windowInputValid.setName("window_input_valid")
  io.windowInputReady.setName("window_input_ready")
  io.windowInputData.setName("window_input_data")
  io.windowOutputValid.setName("window_output_valid")
  io.windowOutputReady.setName("window_output_ready")
  for (index <- 0 until 9) io.windows(index).setName(s"window_$index")
  io.convInputData.setName("conv_input_data")
  io.convWeightData.setName("conv_weight_data")
  io.convBias.setName("conv_bias"); io.convResult.setName("conv_result")
  io.depthwiseResult.setName("depthwise_result")
  io.pointwiseResult.setName("pointwise_result")
  io.fullyConnectedResult.setName("fully_connected_result")
  io.channelDepthwiseInputValid.setName("channel_depthwise_input_valid")
  io.channelDepthwiseInputReady.setName("channel_depthwise_input_ready")
  io.channelDepthwiseInputData.setName("channel_depthwise_input_data")
  io.channelDepthwiseWeightData.setName("channel_depthwise_weight_data")
  io.channelDepthwiseBiasData.setName("channel_depthwise_bias_data")
  io.channelDepthwiseLaneMask.setName("channel_depthwise_lane_mask")
  io.channelDepthwiseOutputValid.setName("channel_depthwise_output_valid")
  io.channelDepthwiseOutputReady.setName("channel_depthwise_output_ready")
  io.channelDepthwiseOutputData.setName("channel_depthwise_output_data")
  io.gapInputValid.setName("gap_input_valid"); io.gapInputReady.setName("gap_input_ready")
  io.gapInputData.setName("gap_input_data"); io.gapOutputValid.setName("gap_output_valid")
  io.gapOutputReady.setName("gap_output_ready"); io.gapOutputData.setName("gap_output_data")
  io.fifoInputValid.setName("fifo_input_valid"); io.fifoInputReady.setName("fifo_input_ready")
  io.fifoInputData.setName("fifo_input_data"); io.fifoOutputValid.setName("fifo_output_valid")
  io.fifoOutputReady.setName("fifo_output_ready"); io.fifoOutputData.setName("fifo_output_data")
  io.arbiterInputValid.setName("arbiter_input_valid")
  io.arbiterInputReady.setName("arbiter_input_ready")
  io.arbiterInputData.setName("arbiter_input_data")
  io.arbiterOutputValid.setName("arbiter_output_valid")
  io.arbiterOutputReady.setName("arbiter_output_ready")
  io.arbiterOutputData.setName("arbiter_output_data")
  io.arbiterOutputIndex.setName("arbiter_output_index")
  io.tensorClear.setName("tensor_clear")
  io.tensorWriteValid.setName("tensor_write_valid")
  io.tensorWriteReady.setName("tensor_write_ready")
  io.tensorWriteAddress.setName("tensor_write_address")
  io.tensorWriteData.setName("tensor_write_data")
  io.tensorWriteConflict.setName("tensor_write_conflict")
  io.tensorReadAddress.setName("tensor_read_address")
  io.tensorReadData.setName("tensor_read_data")
  io.tensorTransactionValid.setName("tensor_transaction_valid")
  io.referenceWriteValid.setName("reference_write_valid")
  io.referenceWriteReady.setName("reference_write_ready")
  io.referenceWriteAddress.setName("reference_write_address")
  io.referenceWriteData.setName("reference_write_data")
  io.referenceReadAddress.setName("reference_read_address")
  io.referenceReadData.setName("reference_read_data")
  io.referenceConsumerValid.setName("reference_consumer_valid")
  io.referenceConsumerRelease.setName("reference_consumer_release")
  io.concatAValid.setName("concat_a_valid"); io.concatAReady.setName("concat_a_ready")
  io.concatAData.setName("concat_a_data"); io.concatBValid.setName("concat_b_valid")
  io.concatBReady.setName("concat_b_ready"); io.concatBData.setName("concat_b_data")
  io.concatOutputValid.setName("concat_output_valid")
  io.concatOutputReady.setName("concat_output_ready")
  io.concatOutputData.setName("concat_output_data")
  io.flattenInputValid.setName("flatten_input_valid")
  io.flattenInputReady.setName("flatten_input_ready")
  io.flattenInputData.setName("flatten_input_data")
  io.flattenOutputValid.setName("flatten_output_valid")
  io.flattenOutputReady.setName("flatten_output_ready")
  io.flattenOutputData.setName("flatten_output_data")
  io.layoutInputValid.setName("layout_input_valid")
  io.layoutInputReady.setName("layout_input_ready")
  io.layoutInputData.setName("layout_input_data")
  io.layoutOutputValid.setName("layout_output_valid")
  io.layoutOutputReady.setName("layout_output_ready")
  io.layoutOutputData.setName("layout_output_data")
  io.splitInputValid.setName("split_input_valid")
  io.splitInputReady.setName("split_input_ready")
  io.splitInputData.setName("split_input_data")
  io.splitOutputValid.setName("split_output_valid")
  io.splitOutputReady.setName("split_output_ready")
  io.splitOutputData.setName("split_output_data")
  io.layernormInputValid.setName("layernorm_input_valid")
  io.layernormInputReady.setName("layernorm_input_ready")
  io.layernormInputData.setName("layernorm_input_data")
  io.layernormOutputValid.setName("layernorm_output_valid")
  io.layernormOutputReady.setName("layernorm_output_ready")
  io.layernormOutputData.setName("layernorm_output_data")
  io.rmsnormInputValid.setName("rmsnorm_input_valid")
  io.rmsnormInputReady.setName("rmsnorm_input_ready")
  io.rmsnormInputData.setName("rmsnorm_input_data")
  io.rmsnormInputGamma.setName("rmsnorm_input_gamma")
  io.rmsnormOutputValid.setName("rmsnorm_output_valid")
  io.rmsnormOutputReady.setName("rmsnorm_output_ready")
  io.rmsnormOutputData.setName("rmsnorm_output_data")
  io.maskedSoftmaxInputValid.setName("masked_softmax_input_valid")
  io.maskedSoftmaxInputReady.setName("masked_softmax_input_ready")
  io.maskedSoftmaxInputData.setName("masked_softmax_input_data")
  io.maskedSoftmaxInputMask.setName("masked_softmax_input_mask")
  io.maskedSoftmaxOutputValid.setName("masked_softmax_output_valid")
  io.maskedSoftmaxOutputReady.setName("masked_softmax_output_ready")
  io.maskedSoftmaxOutputData.setName("masked_softmax_output_data")
  io.ropeInputValid.setName("rope_input_valid")
  io.ropeInputReady.setName("rope_input_ready")
  io.ropeInputEven.setName("rope_input_even")
  io.ropeInputOdd.setName("rope_input_odd")
  io.ropeInputCos.setName("rope_input_cos")
  io.ropeInputSin.setName("rope_input_sin")
  io.ropeOutputValid.setName("rope_output_valid")
  io.ropeOutputReady.setName("rope_output_ready")
  io.ropeOutputEven.setName("rope_output_even")
  io.ropeOutputOdd.setName("rope_output_odd")
  io.embeddingParameterValid.setName("embedding_parameter_valid")
  io.embeddingParameterReady.setName("embedding_parameter_ready")
  io.embeddingParameterData.setName("embedding_parameter_data")
  io.embeddingTableLoaded.setName("embedding_table_loaded")
  io.embeddingTokenValid.setName("embedding_token_valid")
  io.embeddingTokenReady.setName("embedding_token_ready")
  io.embeddingTokenId.setName("embedding_token_id")
  io.embeddingTokenError.setName("embedding_token_error")
  io.embeddingOutputValid.setName("embedding_output_valid")
  io.embeddingOutputReady.setName("embedding_output_ready")
  io.embeddingOutputData.setName("embedding_output_data")
  io.embeddingOutputIndex.setName("embedding_output_index")
  io.embeddingOutputLast.setName("embedding_output_last")
  io.kvClear.setName("kv_clear")
  io.kvAppendValid.setName("kv_append_valid")
  io.kvAppendReady.setName("kv_append_ready")
  io.kvAppendKey.setName("kv_append_key")
  io.kvAppendValue.setName("kv_append_value")
  io.kvVisibleTokens.setName("kv_visible_tokens")
  io.kvFull.setName("kv_full")
  io.kvReadValid.setName("kv_read_valid")
  io.kvReadReady.setName("kv_read_ready")
  io.kvReadIsValue.setName("kv_read_is_value")
  io.kvReadToken.setName("kv_read_token")
  io.kvReadElement.setName("kv_read_element")
  io.kvReadError.setName("kv_read_error")
  io.kvResponseValid.setName("kv_response_valid")
  io.kvResponseReady.setName("kv_response_ready")
  io.kvResponseData.setName("kv_response_data")

  val primitive = new PrimitiveTestTop
  primitive.io.macLhs := io.macLhs; primitive.io.macRhs := io.macRhs
  primitive.io.macAcc := io.macAcc; io.macResult := primitive.io.macResult
  primitive.io.dotLhs := io.dotLhs; primitive.io.dotRhs := io.dotRhs
  primitive.io.dotBias := io.dotBias; io.dotResult := primitive.io.dotResult
  primitive.io.int4Lhs := io.int4Lhs; primitive.io.int4Weights := io.int4Weights
  primitive.io.int4Bias := io.int4Bias; io.int4Result := primitive.io.int4Result
  primitive.io.mixedLhs := io.mixedLhs
  primitive.io.mixedDenseWeights := io.mixedDenseWeights
  primitive.io.mixedCompactWeights := io.mixedCompactWeights
  primitive.io.mixedUseInt4 := io.mixedUseInt4
  primitive.io.mixedBias := io.mixedBias; io.mixedResult := primitive.io.mixedResult
  primitive.io.sparseLhs := io.sparseLhs
  primitive.io.sparseDenseWeights := io.sparseDenseWeights
  primitive.io.sparseCompactWeights := io.sparseCompactWeights
  primitive.io.sparseIndices := io.sparseIndices
  primitive.io.sparseUse2of4 := io.sparseUse2of4
  primitive.io.sparseBias := io.sparseBias
  io.sparsePatternValid := primitive.io.sparsePatternValid
  io.sparseResult := primitive.io.sparseResult
  primitive.io.lutValue := io.lutValue; primitive.io.lutMode := io.lutMode
  io.lutResult := primitive.io.lutResult
  primitive.io.quantValue := io.quantValue; primitive.io.quantShift := io.quantShift
  primitive.io.quantRoundNearest := io.quantRoundNearest
  primitive.io.quantUnsignedOutput := io.quantUnsignedOutput
  io.quantResult := primitive.io.quantResult
  primitive.io.channelQuantValue := io.channelQuantValue
  primitive.io.channelQuantMultiplier := io.channelQuantMultiplier
  primitive.io.channelQuantShift := io.channelQuantShift
  io.channelQuantResult := primitive.io.channelQuantResult
  primitive.io.activationValue := io.activationValue
  primitive.io.activationMode := io.activationMode
  primitive.io.activationParam := io.activationParam
  io.activationResult := primitive.io.activationResult

  val cnn = new CnnTestTop
  cnn.io.poolA := io.poolA; cnn.io.poolB := io.poolB; cnn.io.poolC := io.poolC
  cnn.io.poolD := io.poolD; cnn.io.poolMode := io.poolMode; io.poolResult := cnn.io.poolResult
  cnn.io.inputData := io.convInputData; cnn.io.weightData := io.convWeightData
  cnn.io.bias := io.convBias; io.convResult := cnn.io.convResult
  io.depthwiseResult := cnn.io.depthwiseResult; io.pointwiseResult := cnn.io.pointwiseResult
  io.fullyConnectedResult := cnn.io.fullyConnectedResult
  cnn.io.channelDepthwiseInputValid := io.channelDepthwiseInputValid
  io.channelDepthwiseInputReady := cnn.io.channelDepthwiseInputReady
  cnn.io.channelDepthwiseInputData := io.channelDepthwiseInputData
  cnn.io.channelDepthwiseWeightData := io.channelDepthwiseWeightData
  cnn.io.channelDepthwiseBiasData := io.channelDepthwiseBiasData
  cnn.io.channelDepthwiseLaneMask := io.channelDepthwiseLaneMask
  io.channelDepthwiseOutputValid := cnn.io.channelDepthwiseOutputValid
  cnn.io.channelDepthwiseOutputReady := io.channelDepthwiseOutputReady
  io.channelDepthwiseOutputData := cnn.io.channelDepthwiseOutputData
  cnn.io.gapInputValid := io.gapInputValid; io.gapInputReady := cnn.io.gapInputReady
  cnn.io.gapInputData := io.gapInputData; io.gapOutputValid := cnn.io.gapOutputValid
  cnn.io.gapOutputReady := io.gapOutputReady; io.gapOutputData := cnn.io.gapOutputData

  val tensor = new TensorTestTop
  tensor.io.lhs := io.elementLhs; tensor.io.rhs := io.elementRhs
  tensor.io.mode := io.elementMode; io.elementResult := tensor.io.result
  tensor.io.concatAValid := io.concatAValid; io.concatAReady := tensor.io.concatAReady
  tensor.io.concatAData := io.concatAData; tensor.io.concatBValid := io.concatBValid
  io.concatBReady := tensor.io.concatBReady; tensor.io.concatBData := io.concatBData
  io.concatOutputValid := tensor.io.concatOutputValid
  tensor.io.concatOutputReady := io.concatOutputReady
  io.concatOutputData := tensor.io.concatOutputData
  tensor.io.flattenInputValid := io.flattenInputValid
  io.flattenInputReady := tensor.io.flattenInputReady
  tensor.io.flattenInputData := io.flattenInputData
  io.flattenOutputValid := tensor.io.flattenOutputValid
  tensor.io.flattenOutputReady := io.flattenOutputReady
  io.flattenOutputData := tensor.io.flattenOutputData
  tensor.io.layoutInputValid := io.layoutInputValid
  io.layoutInputReady := tensor.io.layoutInputReady
  tensor.io.layoutInputData := io.layoutInputData
  io.layoutOutputValid := tensor.io.layoutOutputValid
  tensor.io.layoutOutputReady := io.layoutOutputReady
  io.layoutOutputData := tensor.io.layoutOutputData
  tensor.io.splitInputValid := io.splitInputValid
  io.splitInputReady := tensor.io.splitInputReady
  tensor.io.splitInputData := io.splitInputData
  io.splitOutputValid := tensor.io.splitOutputValid
  tensor.io.splitOutputReady := io.splitOutputReady
  io.splitOutputData := tensor.io.splitOutputData

  val memoryStream = new MemoryStreamTestTop
  memoryStream.io.windowInputValid := io.windowInputValid
  io.windowInputReady := memoryStream.io.windowInputReady
  memoryStream.io.windowInputData := io.windowInputData
  io.windowOutputValid := memoryStream.io.windowOutputValid
  memoryStream.io.windowOutputReady := io.windowOutputReady
  for (index <- 0 until 9) io.windows(index) := memoryStream.io.windows(index)
  memoryStream.io.fifoInputValid := io.fifoInputValid
  io.fifoInputReady := memoryStream.io.fifoInputReady
  memoryStream.io.fifoInputData := io.fifoInputData
  io.fifoOutputValid := memoryStream.io.fifoOutputValid
  memoryStream.io.fifoOutputReady := io.fifoOutputReady
  io.fifoOutputData := memoryStream.io.fifoOutputData
  memoryStream.io.arbiterInputValid := io.arbiterInputValid
  io.arbiterInputReady := memoryStream.io.arbiterInputReady
  memoryStream.io.arbiterInputData := io.arbiterInputData
  io.arbiterOutputValid := memoryStream.io.arbiterOutputValid
  memoryStream.io.arbiterOutputReady := io.arbiterOutputReady
  io.arbiterOutputData := memoryStream.io.arbiterOutputData
  io.arbiterOutputIndex := memoryStream.io.arbiterOutputIndex
  memoryStream.io.tensorClear := io.tensorClear
  memoryStream.io.tensorWriteValid := io.tensorWriteValid
  io.tensorWriteReady := memoryStream.io.tensorWriteReady
  memoryStream.io.tensorWriteAddress := io.tensorWriteAddress
  memoryStream.io.tensorWriteData := io.tensorWriteData
  io.tensorWriteConflict := memoryStream.io.tensorWriteConflict
  memoryStream.io.tensorReadAddress := io.tensorReadAddress
  io.tensorReadData := memoryStream.io.tensorReadData
  io.tensorTransactionValid := memoryStream.io.tensorTransactionValid
  memoryStream.io.referenceWriteValid := io.referenceWriteValid
  io.referenceWriteReady := memoryStream.io.referenceWriteReady
  memoryStream.io.referenceWriteAddress := io.referenceWriteAddress
  memoryStream.io.referenceWriteData := io.referenceWriteData
  memoryStream.io.referenceReadAddress := io.referenceReadAddress
  io.referenceReadData := memoryStream.io.referenceReadData
  io.referenceConsumerValid := memoryStream.io.referenceConsumerValid
  memoryStream.io.referenceConsumerRelease := io.referenceConsumerRelease
  memoryStream.io.embeddingParameterValid := io.embeddingParameterValid
  io.embeddingParameterReady := memoryStream.io.embeddingParameterReady
  memoryStream.io.embeddingParameterData := io.embeddingParameterData
  io.embeddingTableLoaded := memoryStream.io.embeddingTableLoaded
  memoryStream.io.embeddingTokenValid := io.embeddingTokenValid
  io.embeddingTokenReady := memoryStream.io.embeddingTokenReady
  memoryStream.io.embeddingTokenId := io.embeddingTokenId
  io.embeddingTokenError := memoryStream.io.embeddingTokenError
  io.embeddingOutputValid := memoryStream.io.embeddingOutputValid
  memoryStream.io.embeddingOutputReady := io.embeddingOutputReady
  io.embeddingOutputData := memoryStream.io.embeddingOutputData
  io.embeddingOutputIndex := memoryStream.io.embeddingOutputIndex
  io.embeddingOutputLast := memoryStream.io.embeddingOutputLast
  memoryStream.io.kvClear := io.kvClear
  memoryStream.io.kvAppendValid := io.kvAppendValid
  io.kvAppendReady := memoryStream.io.kvAppendReady
  memoryStream.io.kvAppendKey := io.kvAppendKey
  memoryStream.io.kvAppendValue := io.kvAppendValue
  io.kvVisibleTokens := memoryStream.io.kvVisibleTokens
  io.kvFull := memoryStream.io.kvFull
  memoryStream.io.kvReadValid := io.kvReadValid
  io.kvReadReady := memoryStream.io.kvReadReady
  memoryStream.io.kvReadIsValue := io.kvReadIsValue
  memoryStream.io.kvReadToken := io.kvReadToken
  memoryStream.io.kvReadElement := io.kvReadElement
  io.kvReadError := memoryStream.io.kvReadError
  io.kvResponseValid := memoryStream.io.kvResponseValid
  memoryStream.io.kvResponseReady := io.kvResponseReady
  io.kvResponseData := memoryStream.io.kvResponseData

  val normalization = new NormalizationTestTop
  normalization.io.inputValid := io.layernormInputValid
  io.layernormInputReady := normalization.io.inputReady
  normalization.io.inputData := io.layernormInputData
  io.layernormOutputValid := normalization.io.outputValid
  normalization.io.outputReady := io.layernormOutputReady
  io.layernormOutputData := normalization.io.outputData
  normalization.io.rmsInputValid := io.rmsnormInputValid
  io.rmsnormInputReady := normalization.io.rmsInputReady
  normalization.io.rmsInputData := io.rmsnormInputData
  normalization.io.rmsInputGamma := io.rmsnormInputGamma
  io.rmsnormOutputValid := normalization.io.rmsOutputValid
  normalization.io.rmsOutputReady := io.rmsnormOutputReady
  io.rmsnormOutputData := normalization.io.rmsOutputData
  normalization.io.maskedInputValid := io.maskedSoftmaxInputValid
  io.maskedSoftmaxInputReady := normalization.io.maskedInputReady
  normalization.io.maskedInputData := io.maskedSoftmaxInputData
  normalization.io.maskedInputMask := io.maskedSoftmaxInputMask
  io.maskedSoftmaxOutputValid := normalization.io.maskedOutputValid
  normalization.io.maskedOutputReady := io.maskedSoftmaxOutputReady
  io.maskedSoftmaxOutputData := normalization.io.maskedOutputData
  normalization.io.ropeInputValid := io.ropeInputValid
  io.ropeInputReady := normalization.io.ropeInputReady
  normalization.io.ropeInputEven := io.ropeInputEven
  normalization.io.ropeInputOdd := io.ropeInputOdd
  normalization.io.ropeInputCos := io.ropeInputCos
  normalization.io.ropeInputSin := io.ropeInputSin
  io.ropeOutputValid := normalization.io.ropeOutputValid
  normalization.io.ropeOutputReady := io.ropeOutputReady
  io.ropeOutputEven := normalization.io.ropeOutputEven
  io.ropeOutputOdd := normalization.io.ropeOutputOdd
}

object OperatorTestTopGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/spinal/operators"
    SpinalConfig(targetDirectory = target, oneFilePerComponent = true)
      .generateVerilog(new OperatorTestTop)
  }
}
