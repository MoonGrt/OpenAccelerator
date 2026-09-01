package operators.cnn

import chisel3._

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
) extends Module {
  require(channelLanes > 0 && kernelTaps > 0)

  val io = IO(new Bundle {
    val inputValid = Input(Bool())
    val inputReady = Output(Bool())
    val inputData = Input(Vec(channelLanes, Vec(kernelTaps, SInt(dataWidth.W))))
    val weightData = Input(Vec(channelLanes, Vec(kernelTaps, SInt(dataWidth.W))))
    val biasData = Input(Vec(channelLanes, SInt(accWidth.W)))
    val laneMask = Input(Vec(channelLanes, Bool()))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(Vec(channelLanes, SInt(accWidth.W)))
  })

  private val outputValid = RegInit(false.B)
  private val outputData = RegInit(VecInit(Seq.fill(channelLanes)(0.S(accWidth.W))))
  private val computed = Wire(Vec(channelLanes, SInt(accWidth.W)))

  for (lane <- 0 until channelLanes) {
    val products = (0 until kernelTaps).map { tap =>
      (io.inputData(lane)(tap) * io.weightData(lane)(tap)).asSInt
    }
    val sum = products.foldLeft(io.biasData(lane)) { (accumulator, product) =>
      (accumulator + product).asSInt
    }
    computed(lane) := Mux(io.laneMask(lane), sum(accWidth - 1, 0).asSInt, 0.S)
  }

  io.inputReady := !outputValid || io.outputReady
  io.outputValid := outputValid
  io.outputData := outputData

  when(io.inputReady) {
    outputValid := io.inputValid
    when(io.inputValid) { outputData := computed }
  }
}
