package memory.local

import spinal.core._

/** Tensor buffer retained until every consumer releases the transaction. */
class ReferenceCountBuffer(dataWidth: Int = 8, elements: Int = 4, consumers: Int = 3)
    extends Component {
  require(dataWidth >= 1 && elements >= 1 && consumers >= 1)
  private val addressWidth = math.max(1, log2Up(elements))
  private val countWidth = math.max(1, log2Up(elements + 1))

  val io = new Bundle {
    val writeValid = in Bool ()
    val writeReady = out Bool ()
    val writeAddress = in UInt (addressWidth bits)
    val writeData = in SInt (dataWidth bits)
    val readAddress = in Vec (UInt(addressWidth bits), consumers)
    val readData = out Vec (SInt(dataWidth bits), consumers)
    val consumerValid = out Bits (consumers bits)
    val consumerRelease = in Bits (consumers bits)
  }

  private val memory = Vec(Reg(SInt(dataWidth bits)), elements)
  private val writeCount = Reg(UInt(countWidth bits)) init 0
  private val pending = Reg(Bits(consumers bits)) init 0
  private val occupied = pending.orR

  io.writeReady := !occupied
  for (consumer <- 0 until consumers)
    io.readData(consumer) := memory(io.readAddress(consumer))
  io.consumerValid := pending

  when(occupied) {
    pending := pending & ~io.consumerRelease
  }.elsewhen(io.writeValid && io.writeReady) {
    memory(io.writeAddress) := io.writeData
    when(writeCount === elements - 1) {
      writeCount := 0
      pending := B((BigInt(1) << consumers) - 1, consumers bits)
    }.otherwise {
      writeCount := writeCount + 1
    }
  }
}
