package memory.local

import chisel3._
import chisel3.util.{log2Ceil, Mux1H}

/** Compiler-sized activation memory for a complete network transaction.
  *
  * Reads are asynchronous to preserve the existing descriptor-controller timing. Every generated
  * read and write port is explicit, so later banking work can replace this implementation without
  * changing the scheduler-facing contract.
  */
final class TensorArena(elements: Int, readPorts: Int, writePorts: Int, banks: Int = 4)
    extends Module {
  require(elements > 0, "TensorArena requires at least one physical word")
  require(readPorts > 0, "TensorArena requires at least one read port")
  require(writePorts > 0, "TensorArena requires at least one write port")
  require(banks > 0, "TensorArena requires at least one bank")
  require((banks & (banks - 1)) == 0, "TensorArena banks must be a power of two")

  private val addressWidth = math.max(1, log2Ceil(elements))
  private val bankDepth = (elements + banks - 1) / banks
  private val bankWidth = math.max(1, log2Ceil(banks))
  private val bankShift = log2Ceil(banks)
  private val rowWidth = math.max(1, log2Ceil(bankDepth))
  val io = IO(new Bundle {
    val readAddress = Input(Vec(readPorts, UInt(addressWidth.W)))
    val readData = Output(Vec(readPorts, SInt(32.W)))
    val writeValid = Input(Vec(writePorts, Bool()))
    val writeReady = Output(Vec(writePorts, Bool()))
    val writeAddress = Input(Vec(writePorts, UInt(addressWidth.W)))
    val writeData = Input(Vec(writePorts, SInt(32.W)))
    val writeConflict = Output(Bool())
  })

  // Chisel Mem has an asynchronous read port, so it preserves the controller's combinational-read
  // contract without expanding every arena word into a separately named register in emitted RTL.
  // The explicit pending request and forwarding below keep read-after-write behavior deterministic.
  private val storage = Seq.fill(banks)(Mem(bankDepth, SInt(32.W)))
  private val pendingValid = RegInit(VecInit(Seq.fill(writePorts)(false.B)))
  private val pendingAddress = Reg(Vec(writePorts, UInt(addressWidth.W)))
  private val pendingData = Reg(Vec(writePorts, SInt(32.W)))

  // Capture the complete request before decoding it. Besides making the bank boundary explicit,
  // this prevents a parent counter update from changing the address observed by the generated
  // child module on the same Verilator edge.
  val writeInRange = VecInit(io.writeAddress.map(_ < elements.U))
  val blocked = Wire(Vec(writePorts, Bool()))
  for (port <- 0 until writePorts) {
    val (bank, _) = decode(io.writeAddress(port))
    val earlierRequests = (0 until port).map { earlier =>
      val (earlierBank, _) = decode(io.writeAddress(earlier))
      io.writeValid(earlier) && writeInRange(earlier) && earlierBank === bank
    }
    blocked(port) := earlierRequests.foldLeft(false.B)(_ || _)
    io.writeReady(port) := writeInRange(port) && !blocked(port)
  }
  io.writeConflict := (0 until writePorts)
    .map(port => io.writeValid(port) && writeInRange(port) && blocked(port))
    .foldLeft(false.B)(_ || _)

  val accepted = VecInit(
    (0 until writePorts).map(port => io.writeValid(port) && io.writeReady(port))
  )
  pendingValid := accepted
  pendingAddress := io.writeAddress
  pendingData := io.writeData

  // A physical bank accepts at most one write per cycle. The lowest valid port
  // wins and every losing producer must retain its request until ready.
  for {
    left <- 0 until writePorts
    right <- left + 1 until writePorts
  } {
    val (leftBank, _) = decode(io.writeAddress(left))
    val (rightBank, _) = decode(io.writeAddress(right))
    when(accepted(left) && accepted(right)) {
      assert(leftBank =/= rightBank, "TensorArena accepted two writes for one bank")
    }
  }

  /** Low address bits select a bank; the remaining bits select a row.
    *
    * Restricting the bank count to a power of two keeps this mapping identical in all three HDL
    * backends and avoids synthesizing a divider in the generated memory path.
    */
  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.pad(math.max(address.getWidth, bankShift + rowWidth))
    val bank = if (banks == 1) 0.U(bankWidth.W) else widened(bankWidth - 1, 0)
    val row = if (banks == 1) widened(rowWidth - 1, 0)
    else (widened >> bankShift)(rowWidth - 1, 0)
    (bank, row)
  }

  for (port <- 0 until readPorts) {
    val (bank, row) = decode(io.readAddress(port))
    val bankData = storage.map(_.read(row))
    val stored = if (banks == 1) bankData.head
    else Mux1H((0 until banks).map(index => (bank === index.U) -> bankData(index)))
    val forwarded = WireDefault(stored)
    for (writePort <- 0 until writePorts) {
      when(pendingValid(writePort) && pendingAddress(writePort) === io.readAddress(port)) {
        forwarded := pendingData(writePort)
      }
    }
    io.readData(port) := forwarded
  }
  for (port <- 0 until writePorts) {
    val (bank, row) = decode(pendingAddress(port))
    for (index <- 0 until banks) {
      when(pendingValid(port) && bank === index.U) {
        storage(index).write(row, pendingData(port))
      }
    }
  }
}
