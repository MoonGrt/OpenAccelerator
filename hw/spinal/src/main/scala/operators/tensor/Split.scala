package operators.tensor

import spinal.core._

/** Row-major static-axis tensor split with independent ready/valid outputs. */
final class Split(
    elements: Int = 6,
    axisDimension: Int = 3,
    innerSize: Int = 1,
    splitSizes: Seq[Int] = Seq(1, 2),
    dataWidth: Int = 8
) extends Component {
  require(elements > 0 && axisDimension > 0 && innerSize > 0)
  require(splitSizes.nonEmpty && splitSizes.length <= 4 && splitSizes.forall(_ > 0))
  require(splitSizes.sum == axisDimension)

  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in Bits (dataWidth bits)
    val outputValid = out Bits (splitSizes.length bits)
    val outputReady = in Bits (splitSizes.length bits)
    val outputData = out Vec (Bits(dataWidth bits), splitSizes.length)
  }

  private val inputIndex = Reg(UInt(math.max(1, log2Up(elements)) bits)) init 0
  private val axisCoordinate = (inputIndex / innerSize) % axisDimension
  private val selectedOutput = UInt(math.max(1, log2Up(splitSizes.length)) bits)
  selectedOutput := 0
  private var boundary = splitSizes.head
  for (port <- 1 until splitSizes.length) {
    when(axisCoordinate >= boundary) { selectedOutput := port }
    boundary += splitSizes(port)
  }
  io.outputValid := 0
  for (port <- splitSizes.indices) {
    io.outputValid(port) := io.inputValid && selectedOutput === port
    io.outputData(port) := io.inputData
  }
  io.inputReady := io.outputReady(selectedOutput)
  when(io.inputValid && io.inputReady) {
    inputIndex := Mux(inputIndex === elements - 1, U(0), inputIndex + 1)
  }
}
