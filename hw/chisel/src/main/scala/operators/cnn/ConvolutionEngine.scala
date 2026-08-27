package operators.cnn

import chisel3._
import chisel3.util._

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
) extends Module {
  require(inputChannels % groups == 0 && outputChannels % groups == 0)
  private val outputHeight =
    (inputHeight + 2 * padHeight - dilationHeight * (kernelHeight - 1) - 1) / strideHeight + 1
  private val outputWidth =
    (inputWidth + 2 * padWidth - dilationWidth * (kernelWidth - 1) - 1) / strideWidth + 1
  private val outputElements = outputChannels * outputHeight * outputWidth
  private val groupInputs = inputChannels / groups
  private val groupOutputs = outputChannels / groups
  private val taps = groupInputs * kernelHeight * kernelWidth
  val io = IO(new Bundle {
    val start = Input(Bool()); val busy = Output(Bool()); val done = Output(Bool())
    val inputAddress = Output(UInt(32.W)); val inputData = Input(SInt(dataWidth.W))
    val weightAddress = Output(UInt(32.W)); val weightData = Input(SInt(dataWidth.W))
    val biasAddress = Output(UInt(32.W)); val biasData = Input(SInt(accWidth.W))
    val writeValid = Output(Bool()); val writeAddress = Output(UInt(32.W));
    val writeData = Output(SInt(accWidth.W))
  })
  val running = RegInit(false.B); val done = RegInit(false.B); val writeValid = RegInit(false.B)
  val outputIndex = RegInit(0.U(32.W)); val tapIndex = RegInit(0.U(32.W));
  val accumulator = RegInit(0.S(accWidth.W))
  val outputChannel = outputIndex / (outputHeight * outputWidth).U
  val outputRow = (outputIndex / outputWidth.U) % outputHeight.U
  val outputColumn = outputIndex % outputWidth.U
  val localChannel = tapIndex / (kernelHeight * kernelWidth).U
  val kernelRow = (tapIndex / kernelWidth.U) % kernelHeight.U
  val kernelColumn = tapIndex % kernelWidth.U
  val inputChannel = (outputChannel / groupOutputs.U) * groupInputs.U + localChannel
  val sourceRow = outputRow.zext * strideHeight.S + kernelRow.zext * dilationHeight.S - padHeight.S
  val sourceColumn =
    outputColumn.zext * strideWidth.S + kernelColumn.zext * dilationWidth.S - padWidth.S
  val sourceValid =
    sourceRow >= 0.S && sourceRow < inputHeight.S && sourceColumn >= 0.S && sourceColumn < inputWidth.S
  val product = Mux(sourceValid, io.inputData * io.weightData, 0.S)
  val nextAccumulator = Mux(tapIndex === 0.U, io.biasData, accumulator) + product
  io.busy := running; io.done := done; io.writeValid := writeValid
  val sourceAddress = inputChannel * (inputHeight * inputWidth).U +
    sourceRow.asUInt * inputWidth.U + sourceColumn.asUInt
  io.inputAddress := Mux(sourceValid, sourceAddress, 0.U)(31, 0)
  io.weightAddress := outputChannel * taps.U + tapIndex
  io.biasAddress := outputChannel
  io.writeAddress := outputIndex
  io.writeData := nextAccumulator(accWidth - 1, 0).asSInt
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
