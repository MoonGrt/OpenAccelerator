package operators.tensor

import spinal.core._

/** Flatten is a shape-only operation; payload and backpressure pass through. */
class Flatten extends Component {
  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in SInt (8 bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (8 bits)
  }
  io.inputReady := io.outputReady
  io.outputValid := io.inputValid
  io.outputData := io.inputData
}
