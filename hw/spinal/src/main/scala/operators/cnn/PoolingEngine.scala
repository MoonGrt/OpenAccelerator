package operators.cnn

import spinal.core._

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
) extends Component {
  private val outputHeight = (inputHeight + 2 * padHeight - kernelHeight) / strideHeight + 1
  private val outputWidth = (inputWidth + 2 * padWidth - kernelWidth) / strideWidth + 1
  private val outputElements = channels * outputHeight * outputWidth
  private val taps = kernelHeight * kernelWidth
  val io = new Bundle {
    val start = in Bool (); val busy = out Bool (); val done = out Bool ()
    val inputAddress = out UInt (32 bits); val inputData = in SInt (dataWidth bits)
    val writeValid = out Bool (); val writeAddress = out UInt (32 bits);
    val writeData = out SInt (dataWidth bits)
  }
  val running = Reg(Bool()) init False; val done = Reg(Bool()) init False;
  val writeValid = Reg(Bool()) init False
  val outputIndex = Reg(UInt(32 bits)) init 0; val tapIndex = Reg(UInt(32 bits)) init 0
  val accumulator = Reg(SInt(accWidth bits)) init 0
  val channel = outputIndex / (outputHeight * outputWidth)
  val outputRow = (outputIndex / outputWidth) % outputHeight
  val outputColumn = outputIndex % outputWidth
  val kernelRow = tapIndex / kernelWidth; val kernelColumn = tapIndex % kernelWidth
  val sourceRow = outputRow.asSInt * strideHeight + kernelRow.asSInt - padHeight
  val sourceColumn = outputColumn.asSInt * strideWidth + kernelColumn.asSInt - padWidth
  val sourceValid =
    sourceRow >= 0 && sourceRow < inputHeight && sourceColumn >= 0 && sourceColumn < inputWidth
  val minimum = -(BigInt(1) << (dataWidth - 1))
  val fill = if (average) S(0, dataWidth bits) else S(minimum, dataWidth bits)
  val sample = Mux(sourceValid, io.inputData, fill).resize(accWidth)
  val combined =
    if (average) (accumulator + sample).resize(accWidth)
    else Mux(accumulator > sample, accumulator, sample)
  val nextAccumulator = Mux(tapIndex === 0, sample, combined)
  val magnitude = Mux(nextAccumulator < 0, -nextAccumulator, nextAccumulator)
  val rounded = ((magnitude + taps / 2) / taps).resize(accWidth)
  val averageValue = Mux(nextAccumulator < 0, -rounded, rounded)
  io.busy := running; io.done := done; io.writeValid := writeValid
  val sourceAddress = channel * (inputHeight * inputWidth) +
    sourceRow.asUInt * inputWidth + sourceColumn.asUInt
  io.inputAddress := Mux(sourceValid, sourceAddress.resize(32), U(0, 32 bits))
  io.writeAddress := outputIndex
  io.writeData := (if (average) averageValue else nextAccumulator).resize(dataWidth)
  done := False; writeValid := False
  when(!running && io.start) { running := True; outputIndex := 0; tapIndex := 0; accumulator := 0 }
    .elsewhen(running) {
      accumulator := nextAccumulator
      when(tapIndex === taps - 1) {
        writeValid := True; tapIndex := 0; accumulator := 0
        when(outputIndex === outputElements - 1) {
          outputIndex := 0; running := False; done := True
        }
          .otherwise(outputIndex := outputIndex + 1)
      } otherwise { tapIndex := tapIndex + 1 }
    }
}
