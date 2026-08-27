package operators.tensor

import spinal.core._

/** Buffered rank-1..4 row-major static slice. */
class Slice(
    dimensions: Seq[Int],
    starts: Seq[Int],
    ends: Seq[Int],
    steps: Seq[Int],
    dataWidth: Int = 8
) extends Component {
  require(dimensions.nonEmpty && dimensions.length <= 4)
  require(Seq(starts, ends, steps).forall(_.length == dimensions.length))
  require(
    dimensions.indices.forall(i =>
      dimensions(i) > 0 && starts(i) >= 0 &&
        starts(i) < ends(i) && ends(i) <= dimensions(i) && steps(i) > 0
    )
  )
  private val inputElements = dimensions.product
  private val outputDimensions =
    dimensions.indices.map(i => (ends(i) - starts(i) + steps(i) - 1) / steps(i))
  private val outputElements = outputDimensions.product
  private val inputStrides = dimensions.indices.map(i => dimensions.drop(i + 1).product)
  private val outputStrides =
    outputDimensions.indices.map(i => outputDimensions.drop(i + 1).product)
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
  val sourceTerms = dimensions.indices.map { axis =>
    val coordinate = (outputIndex / outputStrides(axis)) % outputDimensions(axis)
    (starts(axis) + coordinate * steps(axis)) * inputStrides(axis)
  }
  val source = sourceTerms.reduce(_ + _)
  io.inputReady := !loaded; io.outputValid := loaded; io.outputData := memory(source.resized)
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
