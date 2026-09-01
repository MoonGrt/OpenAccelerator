package memory.local

import spinal.core._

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
) extends Component {
  require(dataWidth > 0, "TensorBuffer data width must be positive")
  require(elements > 0, "TensorBuffer requires at least one element")
  require(readPorts > 0 && writePorts > 0, "TensorBuffer requires read and write ports")
  require(banks > 0 && (banks & (banks - 1)) == 0, "TensorBuffer banks must be a power of two")

  private val addressWidth = math.max(1, log2Up(elements))
  private val bankDepth = (elements + banks - 1) / banks
  private val bankWidth = math.max(1, log2Up(banks))
  private val bankShift = log2Up(banks)
  private val rowWidth = math.max(1, log2Up(bankDepth))
  private val countWidth = math.max(1, log2Up(elements + 1))

  val io = new Bundle {
    val clear = in Bool ()
    val writeValid = in Vec (Bool(), writePorts)
    val writeReady = out Vec (Bool(), writePorts)
    val writeAddress = in Vec (UInt(addressWidth bits), writePorts)
    val writeData = in Vec (SInt(dataWidth bits), writePorts)
    val writeConflict = out Bool ()
    val readAddress = in Vec (UInt(addressWidth bits), readPorts)
    val readData = out Vec (SInt(dataWidth bits), readPorts)
    val transactionValid = out Bool ()
  }

  private val storage = Array.fill(banks)(Mem(SInt(dataWidth bits), bankDepth))
  private val written = Vec(Reg(Bool()) init False, elements)
  private val uniqueWrites = Reg(UInt(countWidth bits)) init 0
  private val valid = Reg(Bool()) init False

  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.resize(math.max(address.getWidth, bankShift + rowWidth))
    val bank = if (banks == 1) U(0, bankWidth bits) else widened(bankWidth - 1 downto 0)
    val row = if (banks == 1) widened(rowWidth - 1 downto 0)
    else (widened >> bankShift).resize(rowWidth)
    (bank, row)
  }

  private def addressInRange(address: UInt): Bool =
    if ((BigInt(1) << addressWidth) == elements) True
    else address < U(elements, addressWidth bits)

  val inRange = Vec(Bool(), writePorts)
  val blocked = Vec(Bool(), writePorts)
  for (port <- 0 until writePorts) {
    inRange(port) := addressInRange(io.writeAddress(port))
    val (bank, _) = decode(io.writeAddress(port))
    blocked(port) := False
    for (earlier <- 0 until port) {
      val (earlierBank, _) = decode(io.writeAddress(earlier))
      when(io.writeValid(earlier) && inRange(earlier) && earlierBank === bank) {
        blocked(port) := True
      }
    }
    io.writeReady(port) :=
      !ClockDomain.current.isResetActive && !io.clear && !valid && inRange(port) && !blocked(port)
  }
  io.writeConflict := False
  for (port <- 0 until writePorts) {
    when(io.writeValid(port) && inRange(port) && blocked(port)) {
      io.writeConflict := True
    }
  }

  for (port <- 0 until readPorts) {
    val (bank, row) = decode(io.readAddress(port))
    io.readData(port) := 0
    when(addressInRange(io.readAddress(port))) {
      for (index <- 0 until banks) {
        when(bank === index) {
          io.readData(port) := storage(index).readAsync(row)
        }
      }
    }
  }

  val accepted = Vec(Bool(), writePorts)
  val firstWrite = Vec(Bool(), writePorts)
  for (port <- 0 until writePorts) {
    accepted(port) := io.writeValid(port) && io.writeReady(port)
    firstWrite(port) := accepted(port) && !written(io.writeAddress(port))
    val (bank, row) = decode(io.writeAddress(port))
    for (index <- 0 until banks) {
      when(accepted(port) && bank === index) {
        storage(index).write(row, io.writeData(port))
      }
    }
  }
  val newWrites = firstWrite
    .map(_.asUInt.resize(countWidth))
    .foldLeft(U(0, countWidth bits))(_ + _)
  val nextCount = (uniqueWrites + newWrites).resize(countWidth)

  when(io.clear) {
    written.foreach(_ := False)
    uniqueWrites := 0
    valid := False
  }.elsewhen(!valid && newWrites =/= 0) {
    for (port <- 0 until writePorts) {
      when(firstWrite(port)) {
        written(io.writeAddress(port)) := True
      }
    }
    when(nextCount >= elements) {
      uniqueWrites := elements
      valid := True
    }.otherwise {
      uniqueWrites := nextCount
    }
  }

  io.transactionValid := valid

  // These assertions describe guarantees made by the buffer. Stability of a
  // caller's valid/address/data while stalled is checked by the shared driver.
  when(!ClockDomain.current.isResetActive) {
    assert(!(valid && io.writeReady.asBits.orR), "complete TensorBuffer advertised write capacity")
    assert(!(io.clear && io.writeReady.asBits.orR), "TensorBuffer was ready during clear")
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
