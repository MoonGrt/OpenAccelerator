package memory.local

import spinal.core._

class TensorBuffer(dataWidth: Int = 8, elements: Int = 16, readPorts: Int = 1) extends Component {
  private val addressWidth = math.max(1, log2Up(elements));
  val io = new Bundle {
    val clear = in Bool (); val writeValid = in Bool ();
    val writeAddress = in UInt (addressWidth bits); val writeData = in SInt (dataWidth bits)
    val readAddress = in Vec (UInt(addressWidth bits), readPorts);
    val readData = out Vec (SInt(dataWidth bits), readPorts); val transactionValid = out Bool ()
  }
  val memory = Vec(Reg(SInt(dataWidth bits)), elements);
  val writes = Reg(UInt(addressWidth bits)) init 0; val valid = Reg(Bool()) init False
  for (port <- 0 until readPorts) io.readData(port) := memory(io.readAddress(port));
  io.transactionValid := valid
  when(io.clear) { writes := 0; valid := False }.elsewhen(io.writeValid && !valid) {
    memory(io.writeAddress) := io.writeData;
    when(writes === elements - 1)(valid := True).otherwise(writes := writes + 1)
  }
}
