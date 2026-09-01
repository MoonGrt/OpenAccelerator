package memory.local

import chisel3._
import chisel3.util._

/** Parameterized ready/valid FIFO for composing operator pipelines. */
class StreamFIFO(depth: Int = 4, dataWidth: Int = 8) extends Module {
  require(depth >= 1 && dataWidth >= 1)
  private val pointerWidth = math.max(1, log2Ceil(depth))
  private val countWidth = math.max(1, log2Ceil(depth + 1))
  val io = IO(new Bundle {
    val input_valid = Input(Bool())
    val input_ready = Output(Bool())
    val input_data = Input(SInt(dataWidth.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_data = Output(SInt(dataWidth.W))
  })

  val memory = Reg(Vec(depth, SInt(dataWidth.W)))
  val readPointer = RegInit(0.U(pointerWidth.W))
  val writePointer = RegInit(0.U(pointerWidth.W))
  val count = RegInit(0.U(countWidth.W))
  val push = io.input_valid && io.input_ready
  val pop = io.output_valid && io.output_ready
  io.input_ready := count < depth.U
  io.output_valid := count =/= 0.U
  io.output_data := memory(readPointer)

  when(push) {
    memory(writePointer) := io.input_data
    writePointer := Mux(writePointer === (depth - 1).U, 0.U, writePointer + 1.U)
  }
  when(pop) {
    readPointer := Mux(readPointer === (depth - 1).U, 0.U, readPointer + 1.U)
  }
  when(push =/= pop)(count := Mux(push, count + 1.U, count - 1.U))
}
