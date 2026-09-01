package memory

import spinal.core._

/** Parameter storage with one implicit loading counter per schema tensor ID. */
class ParameterStore(
    counts: Seq[Int],
    widths: Seq[Int],
    signed: Seq[Boolean],
    readPorts: Int = 1,
    banks: Int = 4,
    encodings: Seq[Int] = Seq.empty
) extends Component {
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
  private val bankWidth = math.max(1, log2Up(banks))
  private val bankShift = log2Up(banks)
  private val bankRowWidth = math.max(1, log2Up(bankDepth))
  private val idWidth = math.max(1, log2Up(tensorCount))
  private val countWidth = math.max(1, log2Up(storageCounts.max + 1))
  val io = new Bundle {
    val acceptEnable = in Bool (); val paramValid = in Bool (); val paramReady = out Bool ()
    val paramId = in UInt (16 bits); val paramData = in SInt (32 bits); val full = out Bool ()
    val readAddress = in Vec (UInt(32 bits), readPorts)
    val readData = out Vec (SInt(32 bits), readPorts)
    val readStorageData = out Vec (SInt(32 bits), readPorts)
    val readEncoding = out Vec (UInt(2 bits), readPorts)
  }
  val loadedCounts = Vec(Reg(UInt(countWidth bits)) init 0, tensorCount)
  // One asynchronous Mem per bank preserves combinational reads without expanding every
  // parameter element into a separately named register in generated RTL.
  val storage = Array.fill(banks)(Mem(SInt(32 bits), bankDepth))
  val limits = Vec(storageCounts.map(value => U(value, countWidth bits)))
  val baseTable =
    Vec(storageBases.map(value => U(value, math.max(1, log2Up(totalStorageWords)) bits)))
  val validId = if (logicalTensorCount == 0) False else io.paramId < logicalTensorCount
  val selected = Mux(validId, io.paramId(idWidth - 1 downto 0), U(0, idWidth bits))
  io.paramReady := io.acceptEnable && validId && loadedCounts(selected) < limits(selected)
  io.full := (if (logicalTensorCount == 0) True
              else
                loadedCounts.take(logicalTensorCount).zip(storageCounts).map {
                  case (count, limit) => count === limit
                }.reduce(_ && _))

  /** Interleave consecutive logical addresses across power-of-two banks. */
  private def decode(address: UInt): (UInt, UInt) = {
    val widened = address.resize(math.max(address.getWidth, bankShift + bankRowWidth))
    val bank = if (banks == 1) U(0, bankWidth bits) else widened(bankWidth - 1 downto 0)
    val row = if (banks == 1) widened(bankRowWidth - 1 downto 0)
    else (widened >> bankShift).resize(bankRowWidth)
    (bank, row)
  }

  for (port <- 0 until readPorts) {
    val logicalAddress = io.readAddress(port)
    val localAddress = UInt(32 bits)
    val storageAddress = UInt(32 bits)
    val selectedEncoding = UInt(2 bits)
    val selectedWidth = UInt(3 bits)
    val selectedSigned = Bool()
    val addressValid = Bool()
    localAddress := 0
    storageAddress := 0
    selectedEncoding := 0
    selectedWidth := 1
    selectedSigned := True
    addressValid := False
    for (index <- 0 until logicalTensorCount) {
      val inRange = if (logicalBases(index) == 0)
        logicalAddress < physicalCounts(index)
      else
        logicalAddress >= logicalBases(index) &&
          logicalAddress < logicalBases(index) + physicalCounts(index)
      when(inRange) {
        val local = logicalAddress - logicalBases(index)
        localAddress := local
        selectedEncoding := physicalEncodings(index)
        selectedWidth := physicalWidths(index)
        selectedSigned := Bool(physicalSigned(index))
        addressValid := True
        val storageLocal = (physicalEncodings(index) match {
          case 2 => local >> 3
          case 3 => local >> 2
          case _ => local
        }).resize(32)
        storageAddress := (U(storageBases(index), 32 bits) + storageLocal).resized
      }
    }
    val (bank, row) = decode(storageAddress)
    val packedWord = SInt(32 bits)
    packedWord := 0
    for (index <- 0 until banks) {
      when(bank === index) {
        packedWord := storage(index).readAsync(row, writeFirst)
      }
    }
    val byteValue = Mux(
      selectedSigned,
      packedWord(7 downto 0).resize(32),
      packedWord(7 downto 0).asUInt.resize(32).asSInt
    )
    val normalValue = Mux(selectedWidth === 1, byteValue, packedWord)
    val int4Values = Vec(
      (0 until 8).map(index => packedWord(index * 4 + 3 downto index * 4).resize(32))
    )
    val int4Value = int4Values(localAddress(2 downto 0))
    val sparsePattern = packedWord(23 downto 16).asUInt
    val sparsePosition = localAddress(1 downto 0)
    val sparsePositions0 = Vec(Seq(0, 0, 0, 1, 1, 2, 0, 0).map(U(_, 2 bits)))
    val sparsePositions1 = Vec(Seq(1, 2, 3, 2, 3, 3, 0, 0).map(U(_, 2 bits)))
    val sparsePosition0 = sparsePositions0(sparsePattern(2 downto 0))
    val sparsePosition1 = sparsePositions1(sparsePattern(2 downto 0))
    val sparseValue = Mux(
      sparsePattern < 6 && sparsePosition === sparsePosition0,
      packedWord(7 downto 0).resize(32),
      Mux(
        sparsePattern < 6 && sparsePosition === sparsePosition1,
        packedWord(15 downto 8).resize(32),
        S(0, 32 bits)
      )
    )
    io.readData(port) := Mux(
      !addressValid,
      S(0, 32 bits),
      Mux(
        selectedEncoding === 2,
        int4Value,
        Mux(selectedEncoding === 3, sparseValue, normalValue)
      )
    )
    io.readStorageData(port) := Mux(addressValid, packedWord, S(0, 32 bits))
    io.readEncoding(port) := Mux(addressValid, selectedEncoding, U(0, 2 bits))
  }
  when(io.paramValid && io.paramReady) {
    val address = (baseTable(selected) + loadedCounts(selected)).resized
    val (bank, row) = decode(address)
    for (index <- 0 until banks) {
      when(bank === index) {
        storage(index).write(row, io.paramData)
      }
    }
    loadedCounts(selected) := loadedCounts(selected) + 1
  }
}
