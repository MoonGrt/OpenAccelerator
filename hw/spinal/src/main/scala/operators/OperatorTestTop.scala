package operators

import spinal.core._
import compute.primitive.{NNMac, NNRequantize}
import operators.activation.NNActivation
import operators.cnn.NNPool2x2
import operators.cnn.{NNConv2D, NNDepthwiseConv2D, NNFullyConnected, NNPointwiseConv2D}
import operators.cnn.NNGlobalAveragePool
import operators.tensor.{NNConcat, NNElementwise, NNFlatten, NNLayoutConvert}
import memory.local.{NNStreamFIFO, NNTensorWindowBuffer}
import operators.norm.NNLayerNorm

/** Common combinational wrapper used by the cross-backend operator regression. */
class OperatorTestTop extends Component {
  val io = new Bundle {
    val macLhs = in SInt(8 bits)
    val macRhs = in SInt(8 bits)
    val macAcc = in SInt(32 bits)
    val macResult = out SInt(32 bits)
    val quantValue = in SInt(32 bits)
    val quantShift = in UInt(6 bits)
    val quantRoundNearest = in Bool()
    val quantUnsignedOutput = in Bool()
    val quantResult = out Bits(8 bits)
    val activationValue = in SInt(8 bits)
    val activationMode = in UInt(3 bits)
    val activationParam = in UInt(8 bits)
    val activationResult = out SInt(8 bits)
    val poolA = in SInt(8 bits)
    val poolB = in SInt(8 bits)
    val poolC = in SInt(8 bits)
    val poolD = in SInt(8 bits)
    val poolMode = in Bool()
    val poolResult = out SInt(8 bits)
    val elementLhs = in SInt(8 bits)
    val elementRhs = in SInt(8 bits)
    val elementMode = in UInt(2 bits)
    val elementResult = out SInt(32 bits)
    val windowInputValid = in Bool()
    val windowInputReady = out Bool()
    val windowInputData = in SInt(8 bits)
    val windowOutputValid = out Bool()
    val windowOutputReady = in Bool()
    val windows = out Vec(SInt(8 bits), 9)
    val convInputData = in Bits(32 bits)
    val convWeightData = in Bits(32 bits)
    val convBias = in SInt(32 bits)
    val convResult = out SInt(32 bits)
    val depthwiseResult = out SInt(32 bits)
    val pointwiseResult = out SInt(32 bits)
    val fullyConnectedResult = out SInt(32 bits)
    val gapInputValid = in Bool()
    val gapInputReady = out Bool()
    val gapInputData = in SInt(8 bits)
    val gapOutputValid = out Bool()
    val gapOutputReady = in Bool()
    val gapOutputData = out SInt(8 bits)
    val fifoInputValid = in Bool()
    val fifoInputReady = out Bool()
    val fifoInputData = in SInt(8 bits)
    val fifoOutputValid = out Bool()
    val fifoOutputReady = in Bool()
    val fifoOutputData = out SInt(8 bits)
    val concatAValid = in Bool()
    val concatAReady = out Bool()
    val concatAData = in SInt(8 bits)
    val concatBValid = in Bool()
    val concatBReady = out Bool()
    val concatBData = in SInt(8 bits)
    val concatOutputValid = out Bool()
    val concatOutputReady = in Bool()
    val concatOutputData = out SInt(8 bits)
    val flattenInputValid = in Bool()
    val flattenInputReady = out Bool()
    val flattenInputData = in SInt(8 bits)
    val flattenOutputValid = out Bool()
    val flattenOutputReady = in Bool()
    val flattenOutputData = out SInt(8 bits)
    val layoutInputValid = in Bool()
    val layoutInputReady = out Bool()
    val layoutInputData = in SInt(8 bits)
    val layoutOutputValid = out Bool()
    val layoutOutputReady = in Bool()
    val layoutOutputData = out SInt(8 bits)
    val layernormInputValid = in Bool()
    val layernormInputReady = out Bool()
    val layernormInputData = in SInt(8 bits)
    val layernormOutputValid = out Bool()
    val layernormOutputReady = in Bool()
    val layernormOutputData = out SInt(8 bits)
  }
  noIoPrefix()
  io.macLhs.setName("mac_lhs"); io.macRhs.setName("mac_rhs")
  io.macAcc.setName("mac_acc"); io.macResult.setName("mac_result")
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

  val mac = new NNMac
  mac.io.lhs := io.macLhs; mac.io.rhs := io.macRhs; mac.io.acc := io.macAcc
  io.macResult := mac.io.result

  val quant = new NNRequantize
  quant.io.value := io.quantValue; quant.io.shift := io.quantShift
  quant.io.roundNearest := io.quantRoundNearest
  quant.io.unsignedOutput := io.quantUnsignedOutput
  io.quantResult := quant.io.result

  val activation = new NNActivation
  activation.io.value := io.activationValue; activation.io.mode := io.activationMode
  activation.io.activationParam := io.activationParam
  io.activationResult := activation.io.result

  val pool = new NNPool2x2
  pool.io.a := io.poolA; pool.io.b := io.poolB
  pool.io.c := io.poolC; pool.io.d := io.poolD
  pool.io.mode := io.poolMode; io.poolResult := pool.io.result

  val elementwise = new NNElementwise
  elementwise.io.lhs := io.elementLhs; elementwise.io.rhs := io.elementRhs
  elementwise.io.mode := io.elementMode; io.elementResult := elementwise.io.result

  val windowBuffer = new NNTensorWindowBuffer(5, 4, 3, 1)
  windowBuffer.io.inputValid := io.windowInputValid
  io.windowInputReady := windowBuffer.io.inputReady
  windowBuffer.io.inputData := io.windowInputData
  io.windowOutputValid := windowBuffer.io.outputValid
  windowBuffer.io.outputReady := io.windowOutputReady
  for (index <- 0 until 9)
    io.windows(index) := windowBuffer.io.outputWindow(index * 8 + 7 downto index * 8).asSInt

  val standardConv = new NNConv2D(1, 2)
  standardConv.io.inputData := io.convInputData
  standardConv.io.weightData := io.convWeightData
  standardConv.io.bias := io.convBias
  io.convResult := standardConv.io.result
  val depthwiseConv = new NNDepthwiseConv2D(2)
  depthwiseConv.io.inputData := io.convInputData
  depthwiseConv.io.weightData := io.convWeightData
  depthwiseConv.io.bias := io.convBias
  io.depthwiseResult := depthwiseConv.io.result
  val pointwiseConv = new NNPointwiseConv2D(4)
  pointwiseConv.io.inputData := io.convInputData
  pointwiseConv.io.weightData := io.convWeightData
  pointwiseConv.io.bias := io.convBias
  io.pointwiseResult := pointwiseConv.io.result
  val fullyConnected = new NNFullyConnected(4)
  fullyConnected.io.inputData := io.convInputData
  fullyConnected.io.weightData := io.convWeightData
  fullyConnected.io.bias := io.convBias
  io.fullyConnectedResult := fullyConnected.io.result

  val gap = new NNGlobalAveragePool(5)
  gap.io.inputValid := io.gapInputValid; io.gapInputReady := gap.io.inputReady
  gap.io.inputData := io.gapInputData; io.gapOutputValid := gap.io.outputValid
  gap.io.outputReady := io.gapOutputReady; io.gapOutputData := gap.io.outputData

  val fifo = new NNStreamFIFO(4)
  fifo.io.inputValid := io.fifoInputValid; io.fifoInputReady := fifo.io.inputReady
  fifo.io.inputData := io.fifoInputData; io.fifoOutputValid := fifo.io.outputValid
  fifo.io.outputReady := io.fifoOutputReady; io.fifoOutputData := fifo.io.outputData

  val concat = new NNConcat(2, 3)
  concat.io.aValid := io.concatAValid; io.concatAReady := concat.io.aReady
  concat.io.aData := io.concatAData; concat.io.bValid := io.concatBValid
  io.concatBReady := concat.io.bReady; concat.io.bData := io.concatBData
  io.concatOutputValid := concat.io.outputValid
  concat.io.outputReady := io.concatOutputReady
  io.concatOutputData := concat.io.outputData

  val flatten = new NNFlatten
  flatten.io.inputValid := io.flattenInputValid
  io.flattenInputReady := flatten.io.inputReady
  flatten.io.inputData := io.flattenInputData
  io.flattenOutputValid := flatten.io.outputValid
  flatten.io.outputReady := io.flattenOutputReady
  io.flattenOutputData := flatten.io.outputData

  val layout = new NNLayoutConvert(2, 2, 2, true)
  layout.io.inputValid := io.layoutInputValid
  io.layoutInputReady := layout.io.inputReady
  layout.io.inputData := io.layoutInputData
  io.layoutOutputValid := layout.io.outputValid
  layout.io.outputReady := io.layoutOutputReady
  io.layoutOutputData := layout.io.outputData

  val layerNorm = new NNLayerNorm(4, 32)
  layerNorm.io.inputValid := io.layernormInputValid
  io.layernormInputReady := layerNorm.io.inputReady
  layerNorm.io.inputData := io.layernormInputData
  io.layernormOutputValid := layerNorm.io.outputValid
  layerNorm.io.outputReady := io.layernormOutputReady
  io.layernormOutputData := layerNorm.io.outputData
}

object OperatorTestTopGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/spinal/operators"
    SpinalConfig(targetDirectory = target, oneFilePerComponent = true)
      .generateVerilog(new OperatorTestTop)
  }
}
