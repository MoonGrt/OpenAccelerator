package operators.reduction

import spinal.core._

class ReduceEngine(dataWidth: Int = 8, accWidth: Int = 32, elements: Int = 4) extends Component {
  private val indexWidth = math.max(1, log2Up(elements));
  val io = new Bundle {
    val mode = in UInt (2 bits); val inputValid = in Bool (); val inputReady = out Bool ();
    val inputData = in SInt (dataWidth bits)
    val outputValid = out Bool (); val outputReady = in Bool ();
    val outputData = out SInt (accWidth bits)
  }
  val count = Reg(UInt(indexWidth bits)) init 0; val full = Reg(Bool()) init False;
  val accumulator = Reg(SInt(accWidth bits)) init 0
  io.inputReady := !full; io.outputValid := full;
  io.outputData := Mux(io.mode === 1, (accumulator / elements).resize(accWidth), accumulator)
  when(full && io.outputReady) { full := False; count := 0; accumulator := 0 }
    .elsewhen(io.inputValid && io.inputReady) {
      when(count === 0)(accumulator := io.inputData.resize(accWidth))
        .elsewhen(io.mode === 2) {
          when(io.inputData > accumulator)(accumulator := io.inputData.resize(accWidth))
        }
        .otherwise(accumulator := (accumulator + io.inputData).resize(accWidth))
      when(count === elements - 1)(full := True).otherwise(count := count + 1)
    }
}
