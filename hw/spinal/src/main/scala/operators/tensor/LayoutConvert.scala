package operators.tensor

import spinal.core._

/** Buffered CHW<->HWC layout conversion for a fixed tensor shape. */
class NNLayoutConvert(
    channels: Int = 2,
    height: Int = 2,
    width: Int = 2,
    chwToHwc: Boolean = true) extends Component {
  require(channels >= 1 && height >= 1 && width >= 1)
  private val elements = channels * height * width
  private val spatial = height * width
  private val indexWidth = math.max(1, log2Up(elements))
  val io = new Bundle {
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val outputValid = out Bool()
    val outputReady = in Bool()
    val outputData = out SInt(8 bits)
  }

  val outputState = Reg(Bool()) init(False)
  val inputIndex = Reg(UInt(indexWidth bits)) init(0)
  val outputIndex = Reg(UInt(indexWidth bits)) init(0)
  val memory = Vec(Reg(SInt(8 bits)), elements)
  val sourceAddress = UInt(indexWidth bits)
  if (chwToHwc) {
    val channel = outputIndex % channels
    val spatialIndex = outputIndex / channels
    sourceAddress := (channel * spatial + spatialIndex).resized
  } else {
    val channel = outputIndex / spatial
    val spatialIndex = outputIndex % spatial
    sourceAddress := (spatialIndex * channels + channel).resized
  }
  io.inputReady := !outputState
  io.outputValid := outputState
  io.outputData := memory(sourceAddress)

  when(!outputState && io.inputValid && io.inputReady) {
    memory(inputIndex) := io.inputData
    when(inputIndex === elements - 1) {
      inputIndex := 0; outputIndex := 0; outputState := True
    } otherwise { inputIndex := inputIndex + 1 }
  }
  when(outputState && io.outputValid && io.outputReady) {
    when(outputIndex === elements - 1) {
      outputIndex := 0; outputState := False
    } otherwise { outputIndex := outputIndex + 1 }
  }
}
