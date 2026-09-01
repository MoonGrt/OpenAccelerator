package operators

import spinal.core._
import operators.cnn._

/** Convolution, pooling and dense family used by the component regression. */
class CnnTestTop extends Component {
  val io = new Bundle {
    val poolA = in SInt (8 bits); val poolB = in SInt (8 bits)
    val poolC = in SInt (8 bits); val poolD = in SInt (8 bits)
    val poolMode = in Bool (); val poolResult = out SInt (8 bits)
    val inputData = in Bits (32 bits); val weightData = in Bits (32 bits)
    val bias = in SInt (32 bits); val convResult = out SInt (32 bits)
    val depthwiseResult = out SInt (32 bits); val pointwiseResult = out SInt (32 bits)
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
    val gapInputValid = in Bool (); val gapInputReady = out Bool ()
    val gapInputData = in SInt (8 bits); val gapOutputValid = out Bool ()
    val gapOutputReady = in Bool (); val gapOutputData = out SInt (8 bits)
  }
  val pool = new Pool2D
  pool.io.a := io.poolA; pool.io.b := io.poolB; pool.io.c := io.poolC; pool.io.d := io.poolD
  pool.io.mode := io.poolMode; io.poolResult := pool.io.result
  val standard = new Conv2D(1, 2)
  standard.io.inputData := io.inputData; standard.io.weightData := io.weightData
  standard.io.bias := io.bias; io.convResult := standard.io.result
  val depthwise = new DepthwiseConv2D(2)
  depthwise.io.inputData := io.inputData; depthwise.io.weightData := io.weightData
  depthwise.io.bias := io.bias; io.depthwiseResult := depthwise.io.result
  val pointwise = new PointwiseConv2D(4)
  pointwise.io.inputData := io.inputData; pointwise.io.weightData := io.weightData
  pointwise.io.bias := io.bias; io.pointwiseResult := pointwise.io.result
  val dense = new FullyConnected(4)
  dense.io.inputData := io.inputData; dense.io.weightData := io.weightData
  dense.io.bias := io.bias; io.fullyConnectedResult := dense.io.result
  val channelDepthwise = new DepthwiseChannelEngine
  channelDepthwise.io.inputValid := io.channelDepthwiseInputValid
  io.channelDepthwiseInputReady := channelDepthwise.io.inputReady
  for (lane <- 0 until 2) {
    channelDepthwise.io.laneMask(lane) := io.channelDepthwiseLaneMask(lane)
    channelDepthwise.io.biasData(lane) :=
      io.channelDepthwiseBiasData(lane * 32 + 31 downto lane * 32).asSInt
    for (tap <- 0 until 4) {
      val packedIndex = lane * 4 + tap
      channelDepthwise.io.inputData(lane)(tap) :=
        io.channelDepthwiseInputData(packedIndex * 8 + 7 downto packedIndex * 8).asSInt
      channelDepthwise.io.weightData(lane)(tap) :=
        io.channelDepthwiseWeightData(packedIndex * 8 + 7 downto packedIndex * 8).asSInt
    }
  }
  io.channelDepthwiseOutputValid := channelDepthwise.io.outputValid
  channelDepthwise.io.outputReady := io.channelDepthwiseOutputReady
  for (lane <- 0 until 2)
    io.channelDepthwiseOutputData(lane * 32 + 31 downto lane * 32) :=
      channelDepthwise.io.outputData(lane).asBits
  val gap = new GlobalAveragePool(5)
  gap.io.inputValid := io.gapInputValid; io.gapInputReady := gap.io.inputReady
  gap.io.inputData := io.gapInputData; io.gapOutputValid := gap.io.outputValid
  gap.io.outputReady := io.gapOutputReady; io.gapOutputData := gap.io.outputData
}
