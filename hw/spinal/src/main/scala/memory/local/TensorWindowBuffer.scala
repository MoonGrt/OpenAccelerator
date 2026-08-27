package memory.local

import spinal.core._

/** Buffered row-major image-to-window adapter with ready/valid backpressure. */
class TensorWindowBuffer(
    imageWidth: Int = 5,
    imageHeight: Int = 4,
    kernelSize: Int = 3,
    stride: Int = 1
) extends Component {
  require(imageWidth >= kernelSize && imageHeight >= kernelSize)
  require(kernelSize >= 1 && stride >= 1)

  private val pixels = imageWidth * imageHeight
  private val inputCountWidth = math.max(1, log2Up(pixels))
  private val rowWidth = math.max(1, log2Up(imageHeight))
  private val colWidth = math.max(1, log2Up(imageWidth))
  private val lastRow = imageHeight - kernelSize
  private val lastCol = imageWidth - kernelSize

  val io = new Bundle {
    val inputValid = in Bool ()
    val inputReady = out Bool ()
    val inputData = in SInt (8 bits)
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputWindow = out Bits (kernelSize * kernelSize * 8 bits)
  }

  val outputState = Reg(Bool()) init False
  val pixelMemory = Vec(Reg(SInt(8 bits)), pixels)
  val inputCount = Reg(UInt(inputCountWidth bits)) init 0
  val outputRow = Reg(UInt(rowWidth bits)) init 0
  val outputCol = Reg(UInt(colWidth bits)) init 0

  io.inputReady := !outputState
  io.outputValid := outputState
  io.outputWindow := 0
  for (row <- 0 until kernelSize; col <- 0 until kernelSize) {
    val tap = row * kernelSize + col
    val address = ((outputRow + row) * imageWidth + outputCol + col).resized
    io.outputWindow(tap * 8 + 7 downto tap * 8) := pixelMemory(address).asBits
  }

  when(!outputState && io.inputValid && io.inputReady) {
    pixelMemory(inputCount) := io.inputData
    when(inputCount === pixels - 1) {
      inputCount := 0
      outputRow := 0
      outputCol := 0
      outputState := True
    } otherwise {
      inputCount := inputCount + 1
    }
  }

  when(outputState && io.outputValid && io.outputReady) {
    when(outputCol + stride > lastCol) {
      outputCol := 0
      when(outputRow + stride > lastRow) {
        outputRow := 0
        outputState := False
      } otherwise {
        outputRow := outputRow + stride
      }
    } otherwise {
      outputCol := outputCol + stride
    }
  }
}
