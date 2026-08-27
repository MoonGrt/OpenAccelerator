package memory

import chisel3._
import chisel3.util._

/** Parameter storage with one implicit loading counter per schema tensor ID. */
class ParameterStore(counts: Seq[Int], widths: Seq[Int], signed: Seq[Boolean]) extends Module {
  require(counts.nonEmpty && counts.forall(_ > 0))
  require(widths.length == counts.length && signed.length == counts.length)
  require(widths.forall(width => width == 1 || width == 4))
  private val tensorCount = counts.length
  private val totalElements = counts.sum
  private val bases = counts.scanLeft(0)(_ + _).dropRight(1)
  private val idWidth = math.max(1, log2Ceil(tensorCount))
  private val countWidth = math.max(1, log2Ceil(counts.max + 1))
  val io = IO(new Bundle {
    val acceptEnable = Input(Bool())
    val paramValid = Input(Bool())
    val paramReady = Output(Bool())
    val paramId = Input(UInt(16.W))
    val paramData = Input(SInt(32.W))
    val full = Output(Bool())
    val values = Output(Vec(totalElements, SInt(32.W)))
  })
  val loadedCounts = RegInit(VecInit(Seq.fill(tensorCount)(0.U(countWidth.W))))
  val storage = Reg(Vec(totalElements, SInt(32.W)))
  val validId = io.paramId < tensorCount.U
  val selected = Mux(validId, io.paramId(idWidth - 1, 0), 0.U(idWidth.W))
  val limits = VecInit(counts.map(_.U(countWidth.W)))
  val baseTable = VecInit(bases.map(_.U(math.max(1, log2Ceil(totalElements)).W)))
  val byteWidths = VecInit(widths.map(_.U(3.W)))
  val signs = VecInit(signed.map(_.B))
  io.paramReady := io.acceptEnable && validId && loadedCounts(selected) < limits(selected)
  io.full := (0 until tensorCount)
    .map(index => loadedCounts(index) === counts(index).U)
    .reduce(_ && _)
  io.values := storage
  when(io.paramValid && io.paramReady) {
    val byteValue = Mux(signs(selected), io.paramData(7, 0).asSInt.pad(32), io.paramData(7, 0).zext)
    val value = Mux(byteWidths(selected) === 1.U, byteValue, io.paramData)
    storage(baseTable(selected) + loadedCounts(selected)) := value
    loadedCounts(selected) := loadedCounts(selected) + 1.U
  }
}
