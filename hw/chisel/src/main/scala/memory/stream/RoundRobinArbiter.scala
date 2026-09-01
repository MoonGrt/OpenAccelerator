package memory.stream

import chisel3._
import chisel3.util._

/** Fair ready/valid arbiter that rotates priority after each output transfer. */
class RoundRobinArbiter(dataWidth: Int = 8, inputs: Int = 3) extends Module {
  require(dataWidth >= 1 && inputs >= 2)
  private val indexWidth = math.max(1, log2Ceil(inputs))

  val io = IO(new Bundle {
    val inputValid = Input(Vec(inputs, Bool()))
    val inputReady = Output(Vec(inputs, Bool()))
    val inputData = Input(Vec(inputs, UInt(dataWidth.W)))
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(UInt(dataWidth.W))
    val outputIndex = Output(UInt(indexWidth.W))
  })

  private val priority = RegInit(0.U(indexWidth.W))
  io.inputReady.foreach(_ := false.B)
  var found = false.B
  var chosen = 0.U(indexWidth.W)
  for (offset <- 0 until inputs) {
    val sum = priority +& offset.U
    val candidate = Mux(sum >= inputs.U, sum - inputs.U, sum)(indexWidth - 1, 0)
    val take = !found && io.inputValid(candidate)
    chosen = Mux(take, candidate, chosen)
    found = found || io.inputValid(candidate)
  }

  io.outputValid := found
  io.outputData := Mux(found, io.inputData(chosen), 0.U)
  io.outputIndex := chosen
  when(found) {
    io.inputReady(chosen) := io.outputReady
  }
  when(io.outputValid && io.outputReady) {
    priority := Mux(chosen === (inputs - 1).U, 0.U, chosen + 1.U)
  }
}
