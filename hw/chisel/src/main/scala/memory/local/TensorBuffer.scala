package memory.local

import chisel3._
import chisel3.util.{log2Ceil, Mux1H, PopCount}

/** Transaction-tagged tensor storage with deterministic bank arbitration.
  *
  * Logical address A maps to bank A % banks and row A / banks. Each bank accepts at most one
  * write per cycle; the lowest requesting port wins. Rewriting an address is legal but does not
  * advance the unique-element completion count.
  */
final class TensorBuffer(
    dataWidth: Int = 8,
    elements: Int = 16,
    readPorts: Int = 2,
    writePorts: Int = 4,
    banks: Int = 4
) extends Module {
  require(dataWidth > 0, "TensorBuffer data width must be positive")
  require(elements > 0, "TensorBuffer requires at least one element")
  require(readPorts > 0 && writePorts > 0, "TensorBuffer requires read and write ports")
  require(banks > 0 && (banks & (banks - 1)) == 0, "TensorBuffer banks must be a power of two")

  private val addressWidth = math.max(1, log2Ceil(elements))
  private val bankDepth = (elements + banks - 1) / banks
  private val bankWidth = math.max(1, log2Ceil(banks))
  private val bankShift = log2Ceil(banks)
  private val rowWidth = math.max(1, log2Ceil(bankDepth))
  private val countWidth = math.max(1, log2Ceil(elements + 1))

  val io = IO(new Bundle {
    val clear = Input(Bool())
    val writeValid = Input(Vec(writePorts, Bool()))
    val writeReady = Output(Vec(writePorts, Bool()))
    val writeAddress = Input(Vec(writePorts, UInt(addressWidth.W)))
    val writeData = Input(Vec(writePorts, SInt(dataWidth.W)))
    val writeConflict = Output(Bool())
    val readAddress = Input(Vec(readPorts, UInt(addressWidth.W)))
    val readData = Output(Vec(readPorts, SInt(dataWidth.W)))
    val transactionValid = Output(Bool())
  })

  private val storage = Seq.fill(banks)(Mem(bankDepth, SInt(dataWidth.W)))
  private val written = RegInit(VecInit(Seq.fill(elements)(false.B)))
  private val uniqueWrites = RegInit(0.U(countWidth.W))
  private val valid = RegInit(false.B)

  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.pad(math.max(address.getWidth, bankShift + rowWidth))
    val bank = if (banks == 1) 0.U(bankWidth.W) else widened(bankWidth - 1, 0)
    val row = if (banks == 1) widened(rowWidth - 1, 0)
    else (widened >> bankShift)(rowWidth - 1, 0)
    (bank, row)
  }

  val inRange = VecInit(io.writeAddress.map(_ < elements.U))
  val blocked = Wire(Vec(writePorts, Bool()))
  for (port <- 0 until writePorts) {
    val (bank, _) = decode(io.writeAddress(port))
    val earlierRequests = (0 until port).map { earlier =>
      val (earlierBank, _) = decode(io.writeAddress(earlier))
      io.writeValid(earlier) && inRange(earlier) && earlierBank === bank
    }
    blocked(port) := earlierRequests.foldLeft(false.B)(_ || _)
    io.writeReady(port) :=
      !reset.asBool && !io.clear && !valid && inRange(port) && !blocked(port)
  }
  io.writeConflict := (0 until writePorts)
    .map(port => io.writeValid(port) && inRange(port) && blocked(port))
    .foldLeft(false.B)(_ || _)

  for (port <- 0 until readPorts) {
    val (bank, row) = decode(io.readAddress(port))
    val selected = storage.map(_.read(row))
    val stored = if (banks == 1) selected.head
    else Mux1H((0 until banks).map(index => (bank === index.U) -> selected(index)))
    io.readData(port) := Mux(io.readAddress(port) < elements.U, stored, 0.S)
  }

  val accepted = VecInit((0 until writePorts).map(port => io.writeValid(port) && io.writeReady(port)))
  val firstWrite = VecInit(
    (0 until writePorts).map(port => accepted(port) && !written(io.writeAddress(port)))
  )
  val newWrites = PopCount(firstWrite)
  val nextCount = uniqueWrites +& newWrites

  for (port <- 0 until writePorts) {
    val (bank, row) = decode(io.writeAddress(port))
    for (index <- 0 until banks) {
      when(accepted(port) && bank === index.U) {
        storage(index).write(row, io.writeData(port))
      }
    }
  }

  when(io.clear) {
    written.foreach(_ := false.B)
    uniqueWrites := 0.U
    valid := false.B
  }.elsewhen(!valid && newWrites =/= 0.U) {
    for (port <- 0 until writePorts) {
      when(firstWrite(port)) {
        written(io.writeAddress(port)) := true.B
      }
    }
    when(nextCount >= elements.U) {
      uniqueWrites := elements.U
      valid := true.B
    }.otherwise {
      uniqueWrites := nextCount
    }
  }

  io.transactionValid := valid

  // These assertions describe guarantees made by the buffer. Stability of a
  // caller's valid/address/data while stalled is checked by the shared driver.
  when(!reset.asBool) {
    assert(!(valid && io.writeReady.asUInt.orR), "complete TensorBuffer advertised write capacity")
    assert(!(io.clear && io.writeReady.asUInt.orR), "TensorBuffer was ready during clear")
    for (port <- 0 until writePorts) {
      when(io.writeReady(port)) {
        assert(inRange(port), "TensorBuffer accepted an out-of-range write address")
        assert(!io.clear && !valid, "TensorBuffer accepted a write while unavailable")
      }
      for (other <- port + 1 until writePorts) {
        val (bank, _) = decode(io.writeAddress(port))
        val (otherBank, _) = decode(io.writeAddress(other))
        when(accepted(port) && accepted(other)) {
          assert(bank =/= otherBank, "TensorBuffer accepted two writes for one bank")
        }
      }
    }
  }
}
