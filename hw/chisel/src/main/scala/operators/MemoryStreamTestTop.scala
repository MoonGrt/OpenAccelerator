package operators

import chisel3._
import memory.local.{StreamFIFO, TensorWindowBuffer}

/** Local-memory and stream-control family used by the component regression. */
class MemoryStreamTestTop extends Module {
  val io = IO(new Bundle {
    val windowInputValid = Input(Bool()); val windowInputReady = Output(Bool())
    val windowInputData = Input(SInt(8.W)); val windowOutputValid = Output(Bool())
    val windowOutputReady = Input(Bool()); val windows = Output(Vec(9, SInt(8.W)))
    val fifoInputValid = Input(Bool()); val fifoInputReady = Output(Bool())
    val fifoInputData = Input(SInt(8.W)); val fifoOutputValid = Output(Bool())
    val fifoOutputReady = Input(Bool()); val fifoOutputData = Output(SInt(8.W))
  })
  val window = Module(new TensorWindowBuffer(5, 4, 3, 1))
  window.io.input_valid := io.windowInputValid; io.windowInputReady := window.io.input_ready
  window.io.input_data := io.windowInputData; io.windowOutputValid := window.io.output_valid
  window.io.output_ready := io.windowOutputReady
  for (index <- 0 until 9)
    io.windows(index) := window.io.output_window(index * 8 + 7, index * 8).asSInt
  val fifo = Module(new StreamFIFO(4))
  fifo.io.input_valid := io.fifoInputValid; io.fifoInputReady := fifo.io.input_ready
  fifo.io.input_data := io.fifoInputData; io.fifoOutputValid := fifo.io.output_valid
  fifo.io.output_ready := io.fifoOutputReady; io.fifoOutputData := fifo.io.output_data
}
