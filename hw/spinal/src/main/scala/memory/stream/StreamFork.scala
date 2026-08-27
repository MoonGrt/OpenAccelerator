package memory.stream

import spinal.core._

class StreamFork(dataWidth: Int = 8, outputs: Int = 2) extends Component {
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in Bits (dataWidth bits); val outputValid = out Bits (outputs bits);
    val outputReady = in Bits (outputs bits);
    val outputData = out Vec (Bits(dataWidth bits), outputs)
  }
  val pending = Reg(Bits(outputs bits)) init 0; val data = Reg(Bits(dataWidth bits));
  io.inputReady := !pending.orR; io.outputValid := pending;
  for (port <- 0 until outputs) io.outputData(port) := data
  pending := pending & ~io.outputReady;
  when(io.inputValid && io.inputReady) {
    data := io.inputData; pending := B((BigInt(1) << outputs) - 1, outputs bits)
  }
}
