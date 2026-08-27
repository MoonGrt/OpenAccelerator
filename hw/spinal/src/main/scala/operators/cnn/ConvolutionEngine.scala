package operators.cnn

import spinal.core._

/** Iterative random-access convolution core for standard, group, depthwise, and pointwise modes. */
class ConvolutionEngine(
    inputChannels: Int = 1,
    outputChannels: Int = 1,
    inputHeight: Int = 4,
    inputWidth: Int = 4,
    kernelHeight: Int = 3,
    kernelWidth: Int = 3,
    strideHeight: Int = 1,
    strideWidth: Int = 1,
    padHeight: Int = 0,
    padWidth: Int = 0,
    dilationHeight: Int = 1,
    dilationWidth: Int = 1,
    groups: Int = 1,
    dataWidth: Int = 8,
    accWidth: Int = 32
) extends Component {
  require(inputChannels % groups == 0 && outputChannels % groups == 0)
  private val outputHeight =
    (inputHeight + 2 * padHeight - dilationHeight * (kernelHeight - 1) - 1) / strideHeight + 1
  private val outputWidth =
    (inputWidth + 2 * padWidth - dilationWidth * (kernelWidth - 1) - 1) / strideWidth + 1
  private val outputElements = outputChannels * outputHeight * outputWidth
  private val groupInputs = inputChannels / groups
  private val groupOutputs = outputChannels / groups
  private val taps = groupInputs * kernelHeight * kernelWidth
  val io = new Bundle {
    val start = in Bool (); val busy = out Bool (); val done = out Bool ()
    val inputAddress = out UInt (32 bits); val inputData = in SInt (dataWidth bits)
    val weightAddress = out UInt (32 bits); val weightData = in SInt (dataWidth bits)
    val biasAddress = out UInt (32 bits); val biasData = in SInt (accWidth bits)
    val writeValid = out Bool (); val writeAddress = out UInt (32 bits);
    val writeData = out SInt (accWidth bits)
  }
  val running = Reg(Bool()) init False; val done = Reg(Bool()) init False;
  val writeValid = Reg(Bool()) init False
  val outputIndex = Reg(UInt(32 bits)) init 0; val tapIndex = Reg(UInt(32 bits)) init 0
  val accumulator = Reg(SInt(accWidth bits)) init 0
  val outputChannel = outputIndex / (outputHeight * outputWidth)
  val outputRow = (outputIndex / outputWidth) % outputHeight
  val outputColumn = outputIndex % outputWidth
  val localChannel = tapIndex / (kernelHeight * kernelWidth)
  val kernelRow = (tapIndex / kernelWidth) % kernelHeight
  val kernelColumn = tapIndex % kernelWidth
  val inputChannel = (outputChannel / groupOutputs) * groupInputs + localChannel
  val sourceRow = outputRow.asSInt * strideHeight + kernelRow.asSInt * dilationHeight - padHeight
  val sourceColumn =
    outputColumn.asSInt * strideWidth + kernelColumn.asSInt * dilationWidth - padWidth
  val sourceValid =
    sourceRow >= 0 && sourceRow < inputHeight && sourceColumn >= 0 && sourceColumn < inputWidth
  val product = Mux(sourceValid, io.inputData * io.weightData, S(0, (dataWidth * 2) bits))
  val nextAccumulator =
    (Mux(tapIndex === 0, io.biasData, accumulator) + product.resize(accWidth)).resize(accWidth)
  io.busy := running; io.done := done; io.writeValid := writeValid
  val sourceAddress = inputChannel * (inputHeight * inputWidth) +
    sourceRow.asUInt * inputWidth + sourceColumn.asUInt
  io.inputAddress := Mux(sourceValid, sourceAddress.resize(32), U(0, 32 bits))
  io.weightAddress := (outputChannel * taps + tapIndex).resize(32)
  io.biasAddress := outputChannel.resize(32); io.writeAddress := outputIndex;
  io.writeData := nextAccumulator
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
