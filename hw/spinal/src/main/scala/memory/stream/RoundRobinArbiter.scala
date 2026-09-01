package memory.stream

import spinal.core._

/** Fair ready/valid arbiter that rotates priority after each output transfer. */
class RoundRobinArbiter(dataWidth: Int = 8, inputs: Int = 3) extends Component {
  require(dataWidth >= 1 && inputs >= 2)
  private val indexWidth = math.max(1, log2Up(inputs))

  val io = new Bundle {
    val inputValid = in Bits (inputs bits)
    val inputReady = out Bits (inputs bits)
    val inputData = in Vec (Bits(dataWidth bits), inputs)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out Bits (dataWidth bits)
    val outputIndex = out UInt (indexWidth bits)
  }

  private val priority = Reg(UInt(indexWidth bits)) init 0
  io.inputReady := 0
  var found: Bool = False
  var chosen: UInt = U(0, indexWidth bits)
  for (offset <- 0 until inputs) {
    val sum = priority.resize(indexWidth + 1) + offset
    val candidate = UInt(indexWidth bits)
    candidate := Mux(sum >= inputs, sum - inputs, sum).resize(indexWidth)
    val take = !found && io.inputValid(candidate)
    chosen = Mux(take, candidate, chosen)
    found = found || io.inputValid(candidate)
  }

  io.outputValid := found
  io.outputData := Mux(found, io.inputData(chosen), B(0, dataWidth bits))
  io.outputIndex := chosen
  when(found) {
    io.inputReady(chosen) := io.outputReady
  }
  when(io.outputValid && io.outputReady) {
    priority := Mux(chosen === inputs - 1, U(0, indexWidth bits), chosen + 1)
  }
}
