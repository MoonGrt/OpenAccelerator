package compute.array

import chisel3._
import chisel3.util._

private class MatrixConfig extends Bundle {
  val m = UInt(4.W)
  val n = UInt(4.W)
  val k = UInt(7.W)
}

/** Runtime-sized blocked matrix engine backed by this backend's systolic array. */
private class MatMulEngineCore(rows: Int, cols: Int, maxK: Int) extends Module {
  val io = IO(new Bundle {
    val cfg = Flipped(Decoupled(new MatrixConfig))
    val a = Flipped(Decoupled(SInt(8.W)))
    val b = Flipped(Decoupled(SInt(8.W)))
    val start = Flipped(Decoupled(Bool()))
    val c = Decoupled(SInt(32.W))
  })

  val array = Module(new SystolicArray(
    SystolicConfig(rows, cols, maxK, exportBoundary = false)))
  val sLoad :: sClear :: sRun :: sOutput :: Nil = Enum(4)
  val state = RegInit(sLoad)
  val activeM = RegInit(0.U(4.W))
  val activeN = RegInit(0.U(4.W))
  val activeK = RegInit(0.U(7.W))
  val aCount = RegInit(0.U(16.W))
  val bCount = RegInit(0.U(16.W))
  val cycle = RegInit(0.U(16.W))
  val outputCount = RegInit(0.U(16.W))
  val aMemory = Mem(rows * maxK, SInt(8.W))
  val bMemory = Mem(maxK * cols, SInt(8.W))
  private val rowIndexWidth = math.max(1, log2Ceil(rows))
  private val colIndexWidth = math.max(1, log2Ceil(cols))

  val legalConfig = io.cfg.bits.m > 0.U && io.cfg.bits.m <= rows.U &&
    io.cfg.bits.n > 0.U && io.cfg.bits.n <= cols.U &&
    io.cfg.bits.k > 0.U && io.cfg.bits.k <= maxK.U
  io.cfg.ready := state === sLoad && aCount === 0.U && bCount === 0.U && legalConfig
  io.a.ready := state === sLoad && activeK =/= 0.U &&
    aCount < activeM * activeK && !io.cfg.valid
  io.b.ready := state === sLoad && activeK =/= 0.U &&
    bCount < activeK * activeN && !io.cfg.valid
  io.start.ready := state === sLoad && aCount === activeM * activeK &&
    bCount === activeK * activeN
  io.c.valid := state === sOutput
  val outputRow = (outputCount / activeN)(rowIndexWidth - 1, 0)
  val outputColumn = (outputCount % activeN)(colIndexWidth - 1, 0)
  io.c.bits := array.io.result(outputRow)(outputColumn)
  array.io.clear := state === sClear
  // Boundary export is disabled for this internal array, but retaining the
  // tied-off connections prevents an ambiguous empty-pin RTL representation.
  dontTouch(array.io.aRight)
  dontTouch(array.io.aValidRight)
  dontTouch(array.io.bBottom)
  dontTouch(array.io.bValidBottom)

  for (row <- 0 until rows) {
    val valid = state === sRun && row.U < activeM && cycle >= row.U &&
      cycle - row.U < activeK
    array.io.aValid(row) := valid
    array.io.aLeft(row) := Mux(valid,
      aMemory.read(row.U * maxK.U + cycle - row.U), 0.S)
  }
  for (col <- 0 until cols) {
    val valid = state === sRun && col.U < activeN && cycle >= col.U &&
      cycle - col.U < activeK
    array.io.bValid(col) := valid
    array.io.bTop(col) := Mux(valid,
      bMemory.read((cycle - col.U) * cols.U + col.U), 0.S)
  }

  when(io.cfg.fire) {
    activeM := io.cfg.bits.m
    activeN := io.cfg.bits.n
    activeK := io.cfg.bits.k
  }
  when(io.a.fire) {
    aMemory.write((aCount / activeK) * maxK.U + aCount % activeK, io.a.bits)
    aCount := aCount + 1.U
  }
  when(io.b.fire) {
    bMemory.write((bCount / activeN) * cols.U + bCount % activeN, io.b.bits)
    bCount := bCount + 1.U
  }

  when(state === sLoad && io.start.fire) {
    state := sClear
  }.elsewhen(state === sClear) {
    cycle := 0.U
    state := sRun
  }.elsewhen(state === sRun) {
    when(cycle === activeK + activeM + activeN - 3.U) {
      outputCount := 0.U
      state := sOutput
    }.otherwise {
      cycle := cycle + 1.U
    }
  }.elsewhen(state === sOutput && io.c.fire) {
    when(outputCount === activeM * activeN - 1.U) {
      state := sLoad
      aCount := 0.U
      bCount := 0.U
    }.otherwise {
      outputCount := outputCount + 1.U
    }
  }
}

/** Flat-port wrapper used by the network scheduler ABI. */
class MatMulEngine(rows: Int = 4, cols: Int = 4, maxK: Int = 32) extends RawModule {
  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val cfg_valid = IO(Input(Bool()))
  val cfg_ready = IO(Output(Bool()))
  val cfg_m = IO(Input(UInt(4.W)))
  val cfg_n = IO(Input(UInt(4.W)))
  val cfg_k = IO(Input(UInt(7.W)))
  val a_valid = IO(Input(Bool()))
  val a_ready = IO(Output(Bool()))
  val a_data = IO(Input(SInt(8.W)))
  val b_valid = IO(Input(Bool()))
  val b_ready = IO(Output(Bool()))
  val b_data = IO(Input(SInt(8.W)))
  val start_valid = IO(Input(Bool()))
  val start_ready = IO(Output(Bool()))
  val c_valid = IO(Output(Bool()))
  val c_ready = IO(Input(Bool()))
  val c_data = IO(Output(SInt(32.W)))

  withClockAndReset(clk, reset) {
    val core = Module(new MatMulEngineCore(rows, cols, maxK))
    core.io.cfg.valid := cfg_valid
    core.io.cfg.bits.m := cfg_m
    core.io.cfg.bits.n := cfg_n
    core.io.cfg.bits.k := cfg_k
    cfg_ready := core.io.cfg.ready
    core.io.a.valid := a_valid
    core.io.a.bits := a_data
    a_ready := core.io.a.ready
    core.io.b.valid := b_valid
    core.io.b.bits := b_data
    b_ready := core.io.b.ready
    core.io.start.valid := start_valid
    core.io.start.bits := false.B
    start_ready := core.io.start.ready
    c_valid := core.io.c.valid
    core.io.c.ready := c_ready
    c_data := core.io.c.bits
  }
}

object MatMulEngineElaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "rtl"
    val rows = if (args.length > 1) args(1).toInt else 4
    val cols = if (args.length > 2) args(2).toInt else 4
    val maxK = if (args.length > 3) args(3).toInt else 32
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new MatMulEngine(rows, cols, maxK),
      Array("--target-dir", target),
      Array("--disable-all-randomization")
    )
  }
}
