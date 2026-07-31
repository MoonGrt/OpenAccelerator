package misc

import chisel3._

class LeNet5Max extends Module {
  val io = IO(new Bundle {
    val bestScore = Input(SInt(32.W))
    val candidateScore = Input(SInt(32.W))
    val bestClass = Input(UInt(4.W))
    val candidateClass = Input(UInt(4.W))
    val selectedScore = Output(SInt(32.W))
    val selectedClass = Output(UInt(4.W))
  })

  val take = io.candidateScore > io.bestScore
  io.selectedScore := Mux(take, io.candidateScore, io.bestScore)
  io.selectedClass := Mux(take, io.candidateClass, io.bestClass)
}
