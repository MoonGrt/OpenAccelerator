package memory.local

import chisel3._
import chisel3.util._

/** Single-writer, multi-reader tensor storage with transaction validity. */
class TensorBuffer(dataWidth: Int = 8, elements: Int = 16, readPorts: Int = 1) extends Module {
  private val addressWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val clear = Input(Bool()); val write_valid = Input(Bool());
    val write_address = Input(UInt(addressWidth.W))
    val write_data = Input(SInt(dataWidth.W));
    val read_address = Input(Vec(readPorts, UInt(addressWidth.W)))
    val read_data = Output(Vec(readPorts, SInt(dataWidth.W)));
    val transaction_valid = Output(Bool())
  })
  val memory = Reg(Vec(elements, SInt(dataWidth.W))); val writes = RegInit(0.U(addressWidth.W));
  val valid = RegInit(false.B)
  io.read_data := VecInit(io.read_address.map(memory(_))); io.transaction_valid := valid
  when(io.clear) { writes := 0.U; valid := false.B }
    .elsewhen(io.write_valid && !valid) {
      memory(io.write_address) := io.write_data
      when(writes === (elements - 1).U)(valid := true.B).otherwise(writes := writes + 1.U)
    }
}
