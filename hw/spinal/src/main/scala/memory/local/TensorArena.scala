package memory.local

import spinal.core._

/** Compiler-sized activation memory for a complete network transaction.
  *
  * Spinal keeps this abstraction as an [[Area]] so its asynchronous multi-port memory remains in
  * the consuming component. This preserves memory inference and the established cycle semantics;
  * using a child component here changes Verilator's read-after-write scheduling.
  */
final class TensorArena(elements: Int, writePorts: Int, banks: Int = 4) extends Area {
  require(elements > 0, "TensorArena requires at least one physical word")
  require(writePorts > 0, "TensorArena requires at least one write port")
  require(banks > 0, "TensorArena requires at least one bank")
  require((banks & (banks - 1)) == 0, "TensorArena banks must be a power of two")

  private val bankDepth = (elements + banks - 1) / banks
  private val bankWidth = math.max(1, log2Up(banks))
  private val bankShift = log2Up(banks)
  private val rowWidth = math.max(1, log2Up(bankDepth))
  // readAsync preserves the arena's combinational-read contract and emits compact memory arrays.
  // A synchronous SRAM implementation still needs a request/response interface and scheduler
  // latency handling, so it remains a separate future implementation choice.
  private val storage = Array.fill(banks)(Mem(SInt(32 bits), bankDepth))
  private val addressWidth = math.max(1, log2Up(elements))
  private val writeValid = Vec(Bool(), writePorts)
  private val writeReady = Vec(Bool(), writePorts)
  private val writeAddress = Vec(UInt(addressWidth bits), writePorts)
  private val writeData = Vec(SInt(32 bits), writePorts)
  private val pendingValid = Vec(Reg(Bool()) init False, writePorts)
  private val pendingAddress = Vec(Reg(UInt(addressWidth bits)), writePorts)
  private val pendingData = Vec(Reg(SInt(32 bits)), writePorts)
  private var nextWritePort = 0

  for (port <- 0 until writePorts) {
    writeValid(port).allowOverride
    writeAddress(port).allowOverride
    writeData(port).allowOverride
    writeValid(port) := False
    writeAddress(port) := 0
    writeData(port) := 0
    pendingValid(port) := writeValid(port) && writeReady(port)
    pendingAddress(port) := writeAddress(port)
    pendingData(port) := writeData(port)
  }

  private def addressInRange(address: UInt): Bool =
    if ((BigInt(1) << addressWidth) == elements) True
    else address < U(elements, addressWidth bits)

  val writeConflict = Bool()
  writeConflict := False
  val writeInRange = Vec(Bool(), writePorts)
  val blocked = Vec(Bool(), writePorts)
  for (port <- 0 until writePorts) {
    writeInRange(port) := addressInRange(writeAddress(port))
    val (bank, _) = decode(writeAddress(port))
    blocked(port) := False
    for (earlier <- 0 until port) {
      val (earlierBank, _) = decode(writeAddress(earlier))
      when(writeValid(earlier) && writeInRange(earlier) && earlierBank === bank) {
        blocked(port) := True
      }
    }
    writeReady(port) := writeInRange(port) && !blocked(port)
    when(writeValid(port) && writeInRange(port) && blocked(port)) {
      writeConflict := True
    }
  }

  // Multiple banks accept writes concurrently; one bank uses lowest-port
  // priority and requires a losing producer to retry.
  for {
    left <- 0 until writePorts
    right <- left + 1 until writePorts
  } {
    val (leftBank, _) = decode(writeAddress(left))
    val (rightBank, _) = decode(writeAddress(right))
    when(writeValid(left) && writeReady(left) && writeValid(right) && writeReady(right)) {
      assert(leftBank =/= rightBank, "TensorArena accepted two writes for one bank")
    }
  }

  /** Low address bits select a bank; the remaining bits select a row. */
  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.resize(math.max(address.getWidth, bankShift + rowWidth))
    val bank = if (banks == 1) U(0, bankWidth bits) else widened(bankWidth - 1 downto 0)
    val row = if (banks == 1) widened(rowWidth - 1 downto 0)
    else (widened >> bankShift).resize(rowWidth)
    (bank, row)
  }

  def read(address: UInt): SInt = {
    val (bank, row) = decode(address)
    val result = S(0, 32 bits)
    for (index <- 0 until banks) {
      when(bank === index) {
        result := storage(index).readAsync(row, writeFirst)
      }
    }
    for (port <- 0 until writePorts) {
      when(pendingValid(port) && pendingAddress(port) === address.resized) {
        result := pendingData(port)
      }
    }
    result
  }

  def write(address: UInt, data: SInt, valid: Bool = True): Bool = {
    require(nextWritePort < writePorts, "TensorArena write-port budget exceeded")
    val port = nextWritePort
    nextWritePort += 1
    writeValid(port) := valid
    writeAddress(port) := address.resized
    writeData(port) := data.resize(32)
    writeReady(port)
  }

  for (port <- 0 until writePorts) {
    val (bank, row) = decode(pendingAddress(port))
    for (index <- 0 until banks) {
      when(pendingValid(port) && bank === index) {
        storage(index).write(row, pendingData(port))
      }
    }
  }
}
