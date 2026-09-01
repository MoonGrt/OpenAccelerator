package operators.transformer

import spinal.core._

/** Combinational row-major address and bounds core for one Gather output element. */
class GatherNode extends Component {
  val io = new Bundle {
    val outputIndex = in UInt (32 bits)
    val indexCount = in UInt (32 bits)
    val axisDimension = in UInt (32 bits)
    val innerSize = in UInt (32 bits)
    val indexValue = in SInt (32 bits)
    val sourceValue = in SInt (32 bits)
    val indexOffset = out UInt (32 bits)
    val sourceOffset = out UInt (32 bits)
    val indexError = out Bool ()
    val result = out SInt (64 bits)
  }

  val safeInner = Mux(io.innerSize === 0, U(1, 32 bits), io.innerSize)
  val safeIndexCount = Mux(io.indexCount === 0, U(1, 32 bits), io.indexCount)
  val groupSize = (safeIndexCount * safeInner).resize(64)
  val outerIndex = io.outputIndex.resize(64) / groupSize
  val innerIndex = io.outputIndex.resize(64) % safeInner.resize(64)
  val sourceOffset = outerIndex * io.axisDimension.resize(64) * safeInner.resize(64) +
    io.indexValue.asUInt.resize(64) * safeInner.resize(64) + innerIndex

  io.indexOffset := ((io.outputIndex.resize(64) / safeInner.resize(64)) %
    safeIndexCount.resize(64)).resize(32)
  io.indexError := io.indexValue < 0 || io.indexValue.asUInt >= io.axisDimension
  io.sourceOffset := Mux(io.indexError, U(0, 32 bits), sourceOffset.resize(32))
  io.result := Mux(io.indexError, S(0, 64 bits), io.sourceValue.resize(64))
}
