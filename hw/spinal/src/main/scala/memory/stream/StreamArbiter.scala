package memory.stream

import spinal.core._

class StreamArbiter(dataWidth: Int = 8, inputs: Int = 2) extends Component {
  val io = new Bundle {
    val inputValid = in Bits (inputs bits); val inputReady = out Bits (inputs bits);
    val inputData = in Vec (Bits(dataWidth bits), inputs); val outputValid = out Bool ();
    val outputReady = in Bool (); val outputData = out Bits (dataWidth bits)
  }
  io.inputReady := 0; io.outputValid := io.inputValid.orR; io.outputData := 0
  for (port <- (inputs - 1) to 0 by -1) {
    val lowerValid = if (port == 0) False else io.inputValid(port - 1 downto 0).orR
    when(io.inputValid(port) && !lowerValid) {
      io.outputData := io.inputData(port); io.inputReady(port) := io.outputReady
    }
  }
}
