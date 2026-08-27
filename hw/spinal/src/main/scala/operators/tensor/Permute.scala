package operators.tensor

import spinal.core._

/** Buffered rank-1..4 row-major static axis permutation. */
class Permute(dimensions: Seq[Int], order: Seq[Int], dataWidth: Int = 8) extends Component {
  require(dimensions.nonEmpty && dimensions.length <= 4 && dimensions.forall(_ > 0))
  require(order.sorted == dimensions.indices)
  private val elements = dimensions.product
  private val outputDimensions = order.map(dimensions)
  private val inputStrides = dimensions.indices.map(i => dimensions.drop(i + 1).product)
  private val outputStrides =
    outputDimensions.indices.map(i => outputDimensions.drop(i + 1).product)
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in SInt (dataWidth bits)
    val outputValid = out Bool (); val outputReady = in Bool ();
    val outputData = out SInt (dataWidth bits)
  }
  val memory = Vec(Reg(SInt(dataWidth bits)), elements)
  val inputIndex = Reg(UInt(math.max(1, log2Up(elements)) bits)) init 0
  val outputIndex = Reg(UInt(math.max(1, log2Up(elements)) bits)) init 0
  val loaded = Reg(Bool()) init False
  val sourceTerms = order.indices.map { outputAxis =>
    val coordinate = (outputIndex / outputStrides(outputAxis)) % outputDimensions(outputAxis)
    coordinate * inputStrides(order(outputAxis))
  }
  val source = sourceTerms.reduce(_ + _)
  io.inputReady := !loaded; io.outputValid := loaded; io.outputData := memory(source.resized)
  when(io.inputValid && io.inputReady) {
    memory(inputIndex) := io.inputData
    when(inputIndex === elements - 1) { inputIndex := 0; loaded := True }
      .otherwise(inputIndex := inputIndex + 1)
  }
  when(io.outputValid && io.outputReady) {
    when(outputIndex === elements - 1) { outputIndex := 0; loaded := False }
      .otherwise(outputIndex := outputIndex + 1)
  }
}
