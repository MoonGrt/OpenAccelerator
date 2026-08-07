package memory.local

import spinal.core._

/** Small ready/valid signed-int8 FIFO for composing operator pipelines. */
class NNStreamFIFO(depth: Int = 4) extends Component {
  require(depth >= 1)
  private val pointerWidth = math.max(1, log2Up(depth))
  private val countWidth = math.max(1, log2Up(depth + 1))
  val io = new Bundle {
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val outputValid = out Bool()
    val outputReady = in Bool()
    val outputData = out SInt(8 bits)
  }

  val memory = Vec(Reg(SInt(8 bits)), depth)
  val readPointer = Reg(UInt(pointerWidth bits)) init(0)
  val writePointer = Reg(UInt(pointerWidth bits)) init(0)
  val count = Reg(UInt(countWidth bits)) init(0)
  val push = io.inputValid && io.inputReady
  val pop = io.outputValid && io.outputReady
  io.inputReady := count < depth
  io.outputValid := count =/= 0
  io.outputData := memory(readPointer)

  when(push) {
    memory(writePointer) := io.inputData
    writePointer := Mux(writePointer === depth - 1, U(0, pointerWidth bits), writePointer + 1)
  }
  when(pop) {
    readPointer := Mux(readPointer === depth - 1, U(0, pointerWidth bits), readPointer + 1)
  }
  when(push =/= pop) { count := Mux(push, count + 1, count - 1) }
}
