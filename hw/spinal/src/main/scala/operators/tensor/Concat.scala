package operators.tensor

import spinal.core._

/** Concatenate fixed-length A and B streams without storing their payloads. */
class Concat(aElements: Int = 2, bElements: Int = 3) extends Component {
  require(aElements >= 1 && bElements >= 1)
  private val countWidth = math.max(1, log2Up(math.max(aElements, bElements)))
  val io = new Bundle {
    val aValid = in Bool ()
    val aReady = out Bool ()
    val aData = in SInt (8 bits)
    val bValid = in Bool ()
    val bReady = out Bool ()
    val bData = in SInt (8 bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (8 bits)
  }

  val selectB = Reg(Bool()) init False
  val count = Reg(UInt(countWidth bits)) init 0
  io.aReady := !selectB && io.outputReady
  io.bReady := selectB && io.outputReady
  io.outputValid := Mux(selectB, io.bValid, io.aValid)
  io.outputData := Mux(selectB, io.bData, io.aData)

  when(io.outputValid && io.outputReady) {
    when(!selectB) {
      when(count === aElements - 1) { selectB := True; count := 0 } otherwise { count := count + 1 }
    } otherwise {
      when(count === bElements - 1) { selectB := False; count := 0 } otherwise {
        count := count + 1
      }
    }
  }
}
