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
    val lutValue = in SInt (8 bits)
    val lutMode = in UInt (2 bits)
    val lutResult = out SInt (8 bits)
    val quantValue = in SInt (32 bits)
    val quantShift = in UInt (6 bits)
    val quantRoundNearest = in Bool ()
    val quantUnsignedOutput = in Bool ()
    val quantResult = out Bits (8 bits)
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
    val layernormInputValid = in Bool ()
    val layernormInputReady = out Bool ()
    val layernormInputData = in SInt (8 bits)
    val layernormOutputValid = out Bool ()
    val layernormOutputReady = in Bool ()
    val layernormOutputData = out SInt (8 bits)
  }
  noIoPrefix()
  io.macLhs.setName("mac_lhs"); io.macRhs.setName("mac_rhs")
  io.macAcc.setName("mac_acc"); io.macResult.setName("mac_result")
  io.dotLhs.setName("dot_lhs"); io.dotRhs.setName("dot_rhs")
  io.dotBias.setName("dot_bias"); io.dotResult.setName("dot_result")
  io.lutValue.setName("lut_value"); io.lutMode.setName("lut_mode")
  io.lutResult.setName("lut_result")
  io.quantValue.setName("quant_value"); io.quantShift.setName("quant_shift")
  io.quantRoundNearest.setName("quant_round_nearest")
  io.quantUnsignedOutput.setName("quant_unsigned_output")
  io.quantResult.setName("quant_result")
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
  io.gapInputValid.setName("gap_input_valid"); io.gapInputReady.setName("gap_input_ready")
  io.gapInputData.setName("gap_input_data"); io.gapOutputValid.setName("gap_output_valid")
  io.gapOutputReady.setName("gap_output_ready"); io.gapOutputData.setName("gap_output_data")
  io.fifoInputValid.setName("fifo_input_valid"); io.fifoInputReady.setName("fifo_input_ready")
  io.fifoInputData.setName("fifo_input_data"); io.fifoOutputValid.setName("fifo_output_valid")
  io.fifoOutputReady.setName("fifo_output_ready"); io.fifoOutputData.setName("fifo_output_data")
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
  io.layernormInputValid.setName("layernorm_input_valid")
  io.layernormInputReady.setName("layernorm_input_ready")
  io.layernormInputData.setName("layernorm_input_data")
  io.layernormOutputValid.setName("layernorm_output_valid")
  io.layernormOutputReady.setName("layernorm_output_ready")
  io.layernormOutputData.setName("layernorm_output_data")

  val primitive = new PrimitiveTestTop
  primitive.io.macLhs := io.macLhs; primitive.io.macRhs := io.macRhs
  primitive.io.macAcc := io.macAcc; io.macResult := primitive.io.macResult
  primitive.io.dotLhs := io.dotLhs; primitive.io.dotRhs := io.dotRhs
  primitive.io.dotBias := io.dotBias; io.dotResult := primitive.io.dotResult
  primitive.io.lutValue := io.lutValue; primitive.io.lutMode := io.lutMode
  io.lutResult := primitive.io.lutResult
  primitive.io.quantValue := io.quantValue; primitive.io.quantShift := io.quantShift
  primitive.io.quantRoundNearest := io.quantRoundNearest
  primitive.io.quantUnsignedOutput := io.quantUnsignedOutput
  io.quantResult := primitive.io.quantResult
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

  val normalization = new NormalizationTestTop
  normalization.io.inputValid := io.layernormInputValid
  io.layernormInputReady := normalization.io.inputReady
  normalization.io.inputData := io.layernormInputData
  io.layernormOutputValid := normalization.io.outputValid
  normalization.io.outputReady := io.layernormOutputReady
  io.layernormOutputData := normalization.io.outputData
}

object OperatorTestTopGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/spinal/operators"
    SpinalConfig(targetDirectory = target, oneFilePerComponent = true)
      .generateVerilog(new OperatorTestTop)
  }
}
