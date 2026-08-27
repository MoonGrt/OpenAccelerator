package operators.reduction

import spinal.core._

class ArgMax(dataWidth: Int = 32, elements: Int = 10, indexWidth: Int = 16) extends Component {
  private val counterWidth = math.max(1, log2Up(elements));
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in SInt (dataWidth bits)
    val outputValid = out Bool (); val outputReady = in Bool ();
    val outputIndex = out UInt (indexWidth bits)
  }
  val index = Reg(UInt(counterWidth bits)) init 0; val full = Reg(Bool()) init False;
  val bestValue = Reg(SInt(dataWidth bits)); val bestIndex = Reg(UInt(indexWidth bits)) init 0
  io.inputReady := !full; io.outputValid := full; io.outputIndex := bestIndex
  when(full && io.outputReady) { full := False; index := 0 }
    .elsewhen(io.inputValid && io.inputReady) {
      when(index === 0 || io.inputData > bestValue) {
        bestValue := io.inputData; bestIndex := index.resized
      }
      when(index === elements - 1)(full := True).otherwise(index := index + 1)
    }
}
