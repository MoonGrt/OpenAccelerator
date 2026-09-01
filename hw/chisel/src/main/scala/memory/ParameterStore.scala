package memory

import chisel3._
import chisel3.util._

/** Parameter storage with one implicit loading counter per schema tensor ID. */
class ParameterStore(
    counts: Seq[Int],
    widths: Seq[Int],
    signed: Seq[Boolean],
    readPorts: Int = 1,
    banks: Int = 4,
    encodings: Seq[Int] = Seq.empty
) extends Module {
  require(counts.forall(_ > 0))
  require(widths.length == counts.length && signed.length == counts.length)
  require(widths.forall(width => width == 1 || width == 4))
  require(encodings.isEmpty || encodings.length == counts.length)
  require(encodings.forall(encoding => encoding >= 0 && encoding <= 3))
  require(readPorts > 0)
  require(banks > 0)
  require((banks & (banks - 1)) == 0, "ParameterStore banks must be a power of two")
  private val logicalTensorCount = counts.length
  private val physicalCounts = if (counts.nonEmpty) counts else Seq(1)
  private val physicalWidths = if (widths.nonEmpty) widths else Seq(4)
  private val physicalSigned = if (signed.nonEmpty) signed else Seq(true)
  private val physicalEncodings =
    if (encodings.nonEmpty) encodings
    else physicalWidths.map(width => if (width == 4) 1 else 0)
  private val tensorCount = physicalCounts.length
  private val logicalBases = physicalCounts.scanLeft(0)(_ + _).dropRight(1)
  private val storageCounts = physicalCounts.zip(physicalEncodings).map {
    case (count, 2) => (count + 7) / 8
    case (count, 3) => count / 4
    case (count, _) => count
  }
  private val storageBases = storageCounts.scanLeft(0)(_ + _).dropRight(1)
  private val totalStorageWords = storageCounts.sum
  private val bankDepth = (totalStorageWords + banks - 1) / banks
  private val bankWidth = math.max(1, log2Ceil(banks))
  private val bankShift = log2Ceil(banks)
  private val bankRowWidth = math.max(1, log2Ceil(bankDepth))
  private val idWidth = math.max(1, log2Ceil(tensorCount))
  private val countWidth = math.max(1, log2Ceil(storageCounts.max + 1))
  val io = IO(new Bundle {
    val acceptEnable = Input(Bool())
    val paramValid = Input(Bool())
    val paramReady = Output(Bool())
    val paramId = Input(UInt(16.W))
    val paramData = Input(SInt(32.W))
    val full = Output(Bool())
    val readAddress = Input(Vec(readPorts, UInt(32.W)))
    val readData = Output(Vec(readPorts, SInt(32.W)))
    val readStorageData = Output(Vec(readPorts, SInt(32.W)))
    val readEncoding = Output(Vec(readPorts, UInt(2.W)))
  })
  val loadedCounts = RegInit(VecInit(Seq.fill(tensorCount)(0.U(countWidth.W))))
  // Mem keeps the public read path asynchronous while emitting compact memory arrays instead of
  // one named register per parameter element.
  val storage = Seq.fill(banks)(Mem(bankDepth, SInt(32.W)))
  val validId =
    if (logicalTensorCount == 0) false.B else io.paramId < logicalTensorCount.U
  val selected = Mux(validId, io.paramId(idWidth - 1, 0), 0.U(idWidth.W))
  val limits = VecInit(storageCounts.map(_.U(countWidth.W)))
  val baseTable =
    VecInit(storageBases.map(_.U(math.max(1, log2Ceil(totalStorageWords)).W)))
  io.paramReady := io.acceptEnable && validId && loadedCounts(selected) < limits(selected)
  io.full := (if (logicalTensorCount == 0) true.B
              else
                (0 until logicalTensorCount)
                  .map(index => loadedCounts(index) === storageCounts(index).U)
                  .reduce(_ && _))

  /** Interleave consecutive logical addresses across power-of-two banks. */
  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.pad(math.max(address.getWidth, bankShift + bankRowWidth))
    val bank = if (banks == 1) 0.U(bankWidth.W) else widened(bankWidth - 1, 0)
    val row = if (banks == 1) widened(bankRowWidth - 1, 0)
    else (widened >> bankShift)(bankRowWidth - 1, 0)
    (bank, row)
  }

  for (port <- 0 until readPorts) {
    val logicalAddress = io.readAddress(port)
    val localAddress = WireDefault(0.U(32.W))
    val storageAddress = WireDefault(0.U(32.W))
    val selectedEncoding = WireDefault(0.U(2.W))
    val selectedWidth = WireDefault(1.U(3.W))
    val selectedSigned = WireDefault(true.B)
    val addressValid = WireDefault(false.B)
    for (index <- 0 until logicalTensorCount) {
      val inRange = if (logicalBases(index) == 0)
        logicalAddress < physicalCounts(index).U
      else
        logicalAddress >= logicalBases(index).U &&
          logicalAddress < (logicalBases(index) + physicalCounts(index)).U
      when(inRange) {
        val local = logicalAddress - logicalBases(index).U
        localAddress := local
        selectedEncoding := physicalEncodings(index).U
        selectedWidth := physicalWidths(index).U
        selectedSigned := physicalSigned(index).B
        addressValid := true.B
        storageAddress := storageBases(index).U + (physicalEncodings(index) match {
          case 2 => local >> 3
          case 3 => local >> 2
          case _ => local
        })
      }
    }
    val (bank, row) = decode(storageAddress)
    val bankData = storage.map(_.read(row))
    val packedWord = if (banks == 1) bankData.head
    else Mux1H((0 until banks).map(index => (bank === index.U) -> bankData(index)))
    val byteValue =
      Mux(selectedSigned, packedWord.asUInt(7, 0).asSInt.pad(32), packedWord.asUInt(7, 0).zext)
    val normalValue = Mux(selectedWidth === 1.U, byteValue, packedWord)
    val nibble = (packedWord.asUInt >> (localAddress(2, 0) << 2))(3, 0)
    val int4Value = nibble.asSInt.pad(32)
    val sparsePattern = packedWord.asUInt(23, 16)
    val sparsePosition = localAddress(1, 0)
    val sparsePosition0 = WireDefault(0.U(2.W))
    val sparsePosition1 = WireDefault(0.U(2.W))
    switch(sparsePattern) {
      is(0.U) { sparsePosition0 := 0.U; sparsePosition1 := 1.U }
      is(1.U) { sparsePosition0 := 0.U; sparsePosition1 := 2.U }
      is(2.U) { sparsePosition0 := 0.U; sparsePosition1 := 3.U }
      is(3.U) { sparsePosition0 := 1.U; sparsePosition1 := 2.U }
      is(4.U) { sparsePosition0 := 1.U; sparsePosition1 := 3.U }
      is(5.U) { sparsePosition0 := 2.U; sparsePosition1 := 3.U }
    }
    val sparseValue0 = packedWord.asUInt(7, 0).asSInt.pad(32)
    val sparseValue1 = packedWord.asUInt(15, 8).asSInt.pad(32)
    val sparseValue = Mux(
      sparsePattern < 6.U && sparsePosition === sparsePosition0,
      sparseValue0,
      Mux(
        sparsePattern < 6.U && sparsePosition === sparsePosition1,
        sparseValue1,
        0.S(32.W)
      )
    )
    io.readData(port) := Mux(
      !addressValid,
      0.S,
      MuxLookup(
        selectedEncoding,
        normalValue
      )(Seq(2.U -> int4Value, 3.U -> sparseValue))
    )
    io.readStorageData(port) := Mux(addressValid, packedWord, 0.S)
    io.readEncoding(port) := Mux(addressValid, selectedEncoding, 0.U)
  }
  when(io.paramValid && io.paramReady) {
    val address = baseTable(selected) + loadedCounts(selected)
    val (bank, row) = decode(address)
    for (index <- 0 until banks) {
      when(bank === index.U) {
        storage(index).write(row, io.paramData)
      }
    }
    loadedCounts(selected) := loadedCounts(selected) + 1.U
  }
}
