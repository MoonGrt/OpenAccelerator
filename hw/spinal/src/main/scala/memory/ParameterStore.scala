package memory

import spinal.core._

/** Parameter storage with one implicit loading counter per schema tensor ID. */
class ParameterStore(counts: Seq[Int], widths: Seq[Int], signed: Seq[Boolean]) extends Component {
  require(counts.nonEmpty && counts.forall(_ > 0))
  require(widths.length == counts.length && signed.length == counts.length)
  require(widths.forall(width => width == 1 || width == 4))
  private val tensorCount = counts.length
  private val totalElements = counts.sum
  private val bases = counts.scanLeft(0)(_ + _).dropRight(1)
  private val idWidth = math.max(1, log2Up(tensorCount))
  private val countWidth = math.max(1, log2Up(counts.max + 1))
  val io = new Bundle {
    val acceptEnable = in Bool (); val paramValid = in Bool (); val paramReady = out Bool ()
    val paramId = in UInt (16 bits); val paramData = in SInt (32 bits); val full = out Bool ()
    val values = out Vec (SInt(32 bits), totalElements)
  }
  val loadedCounts = Vec(Reg(UInt(countWidth bits)) init 0, tensorCount)
  val storage = Vec(Reg(SInt(32 bits)), totalElements)
  val limits = Vec(counts.map(value => U(value, countWidth bits)))
  val baseTable = Vec(bases.map(value => U(value, math.max(1, log2Up(totalElements)) bits)))
  val byteWidths = Vec(widths.map(value => U(value, 3 bits)))
  val signs = Vec(signed.map(Bool(_)))
  val validId = io.paramId < tensorCount
  val selected = Mux(validId, io.paramId(idWidth - 1 downto 0), U(0, idWidth bits))
  io.paramReady := io.acceptEnable && validId && loadedCounts(selected) < limits(selected)
  io.full := loadedCounts.zip(counts).map { case (count, limit) => count === limit }.reduce(_ && _)
  io.values := storage
  when(io.paramValid && io.paramReady) {
    val byteValue = Mux(
      signs(selected),
      io.paramData(7 downto 0).resize(32),
      io.paramData(7 downto 0).asUInt.resize(32).asSInt
    )
    storage((baseTable(selected) + loadedCounts(selected)).resized) := Mux(
      byteWidths(selected) === 1,
      byteValue,
      io.paramData
    )
    loadedCounts(selected) := loadedCounts(selected) + 1
  }
}
