package memory.stream

import spinal.core._

class SkidBuffer(dataWidth: Int = 8) extends Component {
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in Bits (dataWidth bits); val outputValid = out Bool ();
    val outputReady = in Bool (); val outputData = out Bits (dataWidth bits)
  }
  val full = Reg(Bool()) init False; val data = Reg(Bits(dataWidth bits));
  io.inputReady := !full || io.outputReady; io.outputValid := full; io.outputData := data
  when(io.inputReady) { full := io.inputValid; when(io.inputValid)(data := io.inputData) }
}
