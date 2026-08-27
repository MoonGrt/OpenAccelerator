package operators.cnn

import chisel3._

/** Iterative random-access max/average pooling core for arbitrary static windows. */
class PoolingEngine(
    channels: Int = 1,
    inputHeight: Int = 4,
    inputWidth: Int = 4,
    kernelHeight: Int = 2,
    kernelWidth: Int = 2,
    strideHeight: Int = 2,
    strideWidth: Int = 2,
    padHeight: Int = 0,
    padWidth: Int = 0,
    average: Boolean = false,
    dataWidth: Int = 8,
    accWidth: Int = 32
) extends Module {
  private val outputHeight = (inputHeight + 2 * padHeight - kernelHeight) / strideHeight + 1
  private val outputWidth = (inputWidth + 2 * padWidth - kernelWidth) / strideWidth + 1
  private val outputElements = channels * outputHeight * outputWidth
  private val taps = kernelHeight * kernelWidth
  val io = IO(new Bundle {
    val start = Input(Bool()); val busy = Output(Bool()); val done = Output(Bool())
    val inputAddress = Output(UInt(32.W)); val inputData = Input(SInt(dataWidth.W))
    val writeValid = Output(Bool()); val writeAddress = Output(UInt(32.W));
    val writeData = Output(SInt(dataWidth.W))
  })
  val running = RegInit(false.B); val done = RegInit(false.B); val writeValid = RegInit(false.B)
  val outputIndex = RegInit(0.U(32.W)); val tapIndex = RegInit(0.U(32.W));
  val accumulator = RegInit(0.S(accWidth.W))
  val channel = outputIndex / (outputHeight * outputWidth).U
  val outputRow = (outputIndex / outputWidth.U) % outputHeight.U
  val outputColumn = outputIndex % outputWidth.U
  val kernelRow = tapIndex / kernelWidth.U; val kernelColumn = tapIndex % kernelWidth.U
  val sourceRow = outputRow.zext * strideHeight.S + kernelRow.zext - padHeight.S
  val sourceColumn = outputColumn.zext * strideWidth.S + kernelColumn.zext - padWidth.S
  val sourceValid =
    sourceRow >= 0.S && sourceRow < inputHeight.S && sourceColumn >= 0.S && sourceColumn < inputWidth.S
  val fill = if (average) 0.S(dataWidth.W) else -(BigInt(1) << (dataWidth - 1)).S(dataWidth.W)
  val sample = Mux(sourceValid, io.inputData, fill).pad(accWidth)
  val combined =
    if (average) accumulator + sample else Mux(accumulator > sample, accumulator, sample)
  val nextAccumulator = Mux(tapIndex === 0.U, sample, combined)
  val magnitude = Mux(nextAccumulator < 0.S, -nextAccumulator, nextAccumulator)
  val rounded = (magnitude + (taps / 2).S) / taps.S
  val averageValue = Mux(nextAccumulator < 0.S, -rounded, rounded)
  io.busy := running; io.done := done; io.writeValid := writeValid
  val sourceAddress = channel * (inputHeight * inputWidth).U +
    sourceRow.asUInt * inputWidth.U + sourceColumn.asUInt
  io.inputAddress := Mux(sourceValid, sourceAddress, 0.U)(31, 0)
  io.writeAddress := outputIndex
  io.writeData := (if (average) averageValue else nextAccumulator) (dataWidth - 1, 0).asSInt
  done := false.B; writeValid := false.B
  when(!running && io.start) {
    running := true.B; outputIndex := 0.U; tapIndex := 0.U; accumulator := 0.S
  }
    .elsewhen(running) {
      accumulator := nextAccumulator
      when(tapIndex === (taps - 1).U) {
        writeValid := true.B; tapIndex := 0.U; accumulator := 0.S
        when(outputIndex === (outputElements - 1).U) {
          outputIndex := 0.U; running := false.B; done := true.B
        }
          .otherwise(outputIndex := outputIndex + 1.U)
      }.otherwise(tapIndex := tapIndex + 1.U)
    }
}
