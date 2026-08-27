package operators

import spinal.core._
import memory.local.{StreamFIFO, TensorWindowBuffer}

/** Local-memory and stream-control family used by the component regression. */
class MemoryStreamTestTop extends Component {
  val io = new Bundle {
    val windowInputValid = in Bool (); val windowInputReady = out Bool ()
    val windowInputData = in SInt (8 bits); val windowOutputValid = out Bool ()
    val windowOutputReady = in Bool (); val windows = out Vec (SInt(8 bits), 9)
    val fifoInputValid = in Bool (); val fifoInputReady = out Bool ()
    val fifoInputData = in SInt (8 bits); val fifoOutputValid = out Bool ()
    val fifoOutputReady = in Bool (); val fifoOutputData = out SInt (8 bits)
  }
  val window = new TensorWindowBuffer(5, 4, 3, 1)
  window.io.inputValid := io.windowInputValid; io.windowInputReady := window.io.inputReady
  window.io.inputData := io.windowInputData; io.windowOutputValid := window.io.outputValid
  window.io.outputReady := io.windowOutputReady
  for (index <- 0 until 9)
    io.windows(index) := window.io.outputWindow(index * 8 + 7 downto index * 8).asSInt
  val fifo = new StreamFIFO(4)
  fifo.io.inputValid := io.fifoInputValid; io.fifoInputReady := fifo.io.inputReady
  fifo.io.inputData := io.fifoInputData; io.fifoOutputValid := fifo.io.outputValid
  fifo.io.outputReady := io.fifoOutputReady; io.fifoOutputData := fifo.io.outputData
}
