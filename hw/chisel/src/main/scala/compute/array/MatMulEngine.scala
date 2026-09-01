package compute.array

import chisel3._
import chisel3.util._

private class MatrixConfig extends Bundle {
  val m = UInt(4.W)
  val n = UInt(4.W)
  val k = UInt(7.W)
}

/** Runtime-sized blocked matrix engine backed by this backend's systolic array. */
private class MatMulEngineCore(
    rows: Int,
    cols: Int,
    maxK: Int,
    weightWidth: Int,
    sparse2of4: Boolean
) extends Module {
  val io = IO(new Bundle {
    val cfg = Flipped(Decoupled(new MatrixConfig))
    val a = Flipped(Decoupled(SInt(8.W)))
    val b = Flipped(Decoupled(SInt(weightWidth.W)))
    val bStorageData = Input(SInt(32.W))
    val start = Flipped(Decoupled(Bool()))
    val c = Decoupled(SInt(32.W))
  })

  val array = if (sparse2of4) None
  else
    Some(
      Module(
        new SystolicArray(
          SystolicConfig(rows, cols, maxK, weightWidth = weightWidth, exportBoundary = false)
        )
      )
    )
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
  val bMemory = Mem(maxK * cols, SInt(weightWidth.W))
  val sparseBMemory = if (sparse2of4) Some(Mem((maxK / 4) * cols, UInt(32.W))) else None
  val sparseResult = RegInit(VecInit(Seq.fill(rows)(VecInit(Seq.fill(cols)(0.S(32.W))))))
  private val rowIndexWidth = math.max(1, log2Ceil(rows))
  private val colIndexWidth = math.max(1, log2Ceil(cols))

  val legalConfig = io.cfg.bits.m > 0.U && io.cfg.bits.m <= rows.U &&
    io.cfg.bits.n > 0.U && io.cfg.bits.n <= cols.U &&
    io.cfg.bits.k > 0.U && io.cfg.bits.k <= maxK.U &&
    (!sparse2of4).B || io.cfg.bits.k(1, 0) === 0.U
  io.cfg.ready := state === sLoad && aCount === 0.U && bCount === 0.U && legalConfig
  io.a.ready := state === sLoad && activeK =/= 0.U &&
    aCount < activeM * activeK && !io.cfg.valid
  io.b.ready := state === sLoad && activeK =/= 0.U &&
    bCount < (if (sparse2of4) (activeK >> 2) * activeN else activeK * activeN) && !io.cfg.valid
  io.start.ready := state === sLoad && aCount === activeM * activeK &&
    bCount === (if (sparse2of4) (activeK >> 2) * activeN else activeK * activeN)
  io.c.valid := state === sOutput
  val outputRow = (outputCount / activeN)(rowIndexWidth - 1, 0)
  val outputColumn = (outputCount % activeN)(colIndexWidth - 1, 0)
  io.c.bits := (if (sparse2of4) sparseResult(outputRow)(outputColumn)
                else array.get.io.result(outputRow)(outputColumn))
  array.foreach { denseArray =>
    denseArray.io.clear := state === sClear
    dontTouch(denseArray.io.aRight)
    dontTouch(denseArray.io.aValidRight)
    dontTouch(denseArray.io.bBottom)
    dontTouch(denseArray.io.bValidBottom)
  }

  for (row <- 0 until rows) {
    val valid = state === sRun && row.U < activeM && cycle >= row.U &&
      cycle - row.U < activeK
    array.foreach { denseArray =>
      denseArray.io.aValid(row) := valid
      denseArray.io.aLeft(row) := Mux(valid, aMemory.read(row.U * maxK.U + cycle - row.U), 0.S)
    }
  }
  for (col <- 0 until cols) {
    val valid = state === sRun && col.U < activeN && cycle >= col.U &&
      cycle - col.U < activeK
    array.foreach { denseArray =>
      denseArray.io.bValid(col) := valid
      denseArray.io.bTop(col) := Mux(valid, bMemory.read((cycle - col.U) * cols.U + col.U), 0.S)
    }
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
    if (sparse2of4)
      sparseBMemory.get.write(
        (bCount / activeN) * cols.U + bCount % activeN,
        io.bStorageData.asUInt
      )
    else bMemory.write((bCount / activeN) * cols.U + bCount % activeN, io.b.bits)
    bCount := bCount + 1.U
  }

  when(state === sLoad && io.start.fire) {
    state := sClear
  }.elsewhen(state === sClear) {
    cycle := 0.U
    if (sparse2of4)
      for (row <- 0 until rows; col <- 0 until cols) sparseResult(row)(col) := 0.S
    state := sRun
  }.elsewhen(state === sRun) {
    if (sparse2of4) {
      def position0(pattern: UInt): UInt = MuxLookup(pattern, 0.U)(Seq(
        3.U -> 1.U, 4.U -> 1.U, 5.U -> 2.U
      ))
      def position1(pattern: UInt): UInt = MuxLookup(pattern, 0.U)(Seq(
        0.U -> 1.U, 1.U -> 2.U, 2.U -> 3.U, 3.U -> 2.U, 4.U -> 3.U, 5.U -> 3.U
      ))
      for (row <- 0 until rows; col <- 0 until cols) {
        val packed = sparseBMemory.get.read(cycle * cols.U + col.U)
        val pattern = packed(23, 16)
        val a0 = aMemory.read(row.U * maxK.U + (cycle << 2) + position0(pattern))
        val a1 = aMemory.read(row.U * maxK.U + (cycle << 2) + position1(pattern))
        val w0 = packed(7, 0).asSInt
        val w1 = packed(15, 8).asSInt
        val product0 = (a0 * w0).pad(32)
        val product1 = (a1 * w1).pad(32)
        when(row.U < activeM && col.U < activeN) {
          sparseResult(row)(col) := sparseResult(row)(col) + product0 + product1
        }
      }
    }
    val lastCycle = if (sparse2of4) (activeK >> 2) - 1.U
                    else activeK + activeM + activeN - 3.U
    when(cycle === lastCycle) {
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
class MatMulEngine(
    rows: Int = 4,
    cols: Int = 4,
    maxK: Int = 32,
    weightWidth: Int = 8,
    sparse2of4: Boolean = false
)
    extends RawModule {
  require(weightWidth == 4 || weightWidth == 8, "weight width must be 4 or 8")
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
  val b_data = IO(Input(SInt(weightWidth.W)))
  val b_storage_data = IO(Input(SInt(32.W)))
  val start_valid = IO(Input(Bool()))
  val start_ready = IO(Output(Bool()))
  val c_valid = IO(Output(Bool()))
  val c_ready = IO(Input(Bool()))
  val c_data = IO(Output(SInt(32.W)))

  withClockAndReset(clk, reset) {
    val core = Module(new MatMulEngineCore(rows, cols, maxK, weightWidth, sparse2of4))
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
    core.io.bStorageData := b_storage_data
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
    val weightWidth = if (args.length > 4) args(4).toInt else 8
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new MatMulEngine(rows, cols, maxK, weightWidth),
      Array("--target-dir", target),
      Array("--disable-all-randomization")
    )
  }
}
