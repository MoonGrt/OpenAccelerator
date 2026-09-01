package memory.local

import chisel3._
import chisel3.util._

/** Tensor buffer retained until every consumer releases the transaction.
  *
  * The producer supplies exactly `elements` accepted writes. Once complete,
  * every consumer receives a valid reference and may read independently. The
  * storage becomes writable again only after all consumer release pulses.
  */
class ReferenceCountBuffer(dataWidth: Int = 8, elements: Int = 4, consumers: Int = 3)
    extends Module {
  require(dataWidth >= 1 && elements >= 1 && consumers >= 1)
  private val addressWidth = math.max(1, log2Ceil(elements))
  private val countWidth = math.max(1, log2Ceil(elements + 1))

  val io = IO(new Bundle {
    val writeValid = Input(Bool())
    val writeReady = Output(Bool())
    val writeAddress = Input(UInt(addressWidth.W))
    val writeData = Input(SInt(dataWidth.W))
    val readAddress = Input(Vec(consumers, UInt(addressWidth.W)))
    val readData = Output(Vec(consumers, SInt(dataWidth.W)))
    val consumerValid = Output(Vec(consumers, Bool()))
    val consumerRelease = Input(Vec(consumers, Bool()))
  })

  private val memory = Reg(Vec(elements, SInt(dataWidth.W)))
  private val writeCount = RegInit(0.U(countWidth.W))
  private val pending = RegInit(VecInit(Seq.fill(consumers)(false.B)))
  private val occupied = pending.asUInt.orR

  io.writeReady := !occupied
  io.readData := VecInit(io.readAddress.map(memory(_)))
  io.consumerValid := pending

  when(occupied) {
    for (consumer <- 0 until consumers) {
      when(io.consumerRelease(consumer)) {
        pending(consumer) := false.B
      }
    }
  }.elsewhen(io.writeValid && io.writeReady) {
    memory(io.writeAddress) := io.writeData
    when(writeCount === (elements - 1).U) {
      writeCount := 0.U
      pending.foreach(_ := true.B)
    }.otherwise {
      writeCount := writeCount + 1.U
    }
  }
}
