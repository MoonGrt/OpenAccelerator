package operators.tensor

import spinal.core._

/** Buffered CHW stream wrapper for static two-dimensional padding. */
class Pad2D(
    channels: Int = 1,
    inputHeight: Int = 2,
    inputWidth: Int = 2,
    padding: Seq[Int] = Seq(0, 0, 0, 0),
    padValue: Int = 0,
    dataWidth: Int = 8
) extends Component {
  require(Seq(channels, inputHeight, inputWidth).forall(_ > 0) && padding.length == 4)
  require(padding.forall(_ >= 0))
  private val Seq(top, bottom, left, right) = padding
  private val inputElements = channels * inputHeight * inputWidth
  private val outputHeight = inputHeight + top + bottom
  private val outputWidth = inputWidth + left + right
  private val outputElements = channels * outputHeight * outputWidth
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in SInt (dataWidth bits)
    val outputValid = out Bool (); val outputReady = in Bool ();
    val outputData = out SInt (dataWidth bits)
  }
  val memory = Vec(Reg(SInt(dataWidth bits)), inputElements)
  val inputIndex = Reg(UInt(math.max(1, log2Up(inputElements)) bits)) init 0
  val outputIndex = Reg(UInt(math.max(1, log2Up(outputElements)) bits)) init 0
  val loaded = Reg(Bool()) init False
  val row = (outputIndex / outputWidth) % outputHeight
  val column = outputIndex % outputWidth
  val channel = outputIndex / (outputHeight * outputWidth)
  val inside = row >= top && row < top + inputHeight && column >= left && column < left + inputWidth
  val source = channel * (inputHeight * inputWidth) + (row - top) * inputWidth + column - left
  io.inputReady := !loaded; io.outputValid := loaded
  io.outputData := Mux(inside, memory(source.resized), S(padValue, dataWidth bits))
  when(io.inputValid && io.inputReady) {
    memory(inputIndex) := io.inputData
    when(inputIndex === inputElements - 1) { inputIndex := 0; loaded := True }
      .otherwise(inputIndex := inputIndex + 1)
  }
  when(io.outputValid && io.outputReady) {
    when(outputIndex === outputElements - 1) { outputIndex := 0; loaded := False }
      .otherwise(outputIndex := outputIndex + 1)
  }
}
