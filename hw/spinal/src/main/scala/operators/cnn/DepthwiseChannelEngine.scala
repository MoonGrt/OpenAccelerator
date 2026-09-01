package operators.cnn

import spinal.core._

/** Compute independent depthwise dot products for several channels in parallel.
  *
  * Lane zero occupies the least-significant packed slice. `laneMask` disables
  * unused lanes in the final channel group. The one-entry output stage accepts
  * a replacement in the same cycle that the current result is consumed.
  */
final class DepthwiseChannelEngine(
    channelLanes: Int = 2,
    kernelTaps: Int = 4,
    dataWidth: Int = 8,
    accWidth: Int = 32
) extends Component {
  require(channelLanes > 0 && kernelTaps > 0)

  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in Vec (Vec(SInt(dataWidth bits), kernelTaps), channelLanes)
    val weightData = in Vec (Vec(SInt(dataWidth bits), kernelTaps), channelLanes)
    val biasData = in Vec (SInt(accWidth bits), channelLanes)
    val laneMask = in Bits (channelLanes bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out Vec (SInt(accWidth bits), channelLanes)
  }

  private val outputValid = Reg(Bool()) init False
  private val outputData = Vec.fill(channelLanes)(Reg(SInt(accWidth bits)) init 0)
  private val computed = Vec(SInt(accWidth bits), channelLanes)

  for (lane <- 0 until channelLanes) {
    val products = (0 until kernelTaps).map { tap =>
      (io.inputData(lane)(tap) * io.weightData(lane)(tap)).resize(accWidth)
    }
    val sum = products.foldLeft(io.biasData(lane)) { (accumulator, product) =>
      (accumulator + product).resize(accWidth)
    }
    computed(lane) := Mux(io.laneMask(lane), sum, S(0, accWidth bits))
  }

  io.inputReady := !outputValid || io.outputReady
  io.outputValid := outputValid
  io.outputData := outputData

  when(io.inputReady) {
    outputValid := io.inputValid
    when(io.inputValid) { outputData := computed }
  }
}
