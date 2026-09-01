package operators.transformer

import chisel3._

/** Combinational row-major address and bounds core for one Gather output element.
  *
  * The network scheduler reads the index tensor first, uses `sourceOffset` for the data tensor
  * lookup, and then supplies `sourceValue`. A negative or out-of-range index produces zero.
  */
class GatherNode extends Module {
  val io = IO(new Bundle {
    val outputIndex = Input(UInt(32.W))
    val indexCount = Input(UInt(32.W))
    val axisDimension = Input(UInt(32.W))
    val innerSize = Input(UInt(32.W))
    val indexValue = Input(SInt(32.W))
    val sourceValue = Input(SInt(32.W))
    val indexOffset = Output(UInt(32.W))
    val sourceOffset = Output(UInt(32.W))
    val indexError = Output(Bool())
    val result = Output(SInt(64.W))
  })

  private val safeInner = Mux(io.innerSize === 0.U, 1.U, io.innerSize)
  private val safeIndexCount = Mux(io.indexCount === 0.U, 1.U, io.indexCount)
  private val groupSize = safeIndexCount * safeInner
  private val outerIndex = io.outputIndex / groupSize
  private val innerIndex = io.outputIndex % safeInner
  private val sourceOffset =
    outerIndex * io.axisDimension * safeInner + io.indexValue.asUInt * safeInner + innerIndex

  io.indexOffset := (io.outputIndex / safeInner) % safeIndexCount
  io.indexError := io.indexValue < 0.S || io.indexValue.asUInt >= io.axisDimension
  io.sourceOffset := Mux(io.indexError, 0.U, sourceOffset)
  io.result := Mux(io.indexError, 0.S, io.sourceValue.pad(64))
}
