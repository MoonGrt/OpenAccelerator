package compute.array

import spinal.core._
import spinal.lib._

private case class MatrixConfig() extends Bundle {
  val m = UInt(4 bits)
  val n = UInt(4 bits)
  val k = UInt(7 bits)
}

/** Runtime-sized blocked matrix engine backed by this backend's systolic array. */
private class MatMulEngineCore(
    rows: Int,
    cols: Int,
    maxK: Int,
    weightWidth: Int,
    sparse2of4: Boolean
) extends Component {
  val io = new Bundle {
    val cfg = slave Stream (MatrixConfig())
    val a = slave Stream (SInt(8 bits))
    val b = slave Stream (SInt(weightWidth bits))
    val bStorageData = in SInt (32 bits)
    val start = slave Stream (Bool())
    val c = master Stream (SInt(32 bits))
  }
  val array = if (sparse2of4) None
  else Some(new SystolicArray(
    SystolicConfig(rows, cols, maxK, weightWidth = weightWidth, exportBoundary = false)
  ))
  object State extends SpinalEnum {
    val load, clear, run, output = newElement()
  }
  val state = Reg(State()) init State.load
  val activeM = Reg(UInt(4 bits)) init 0
  val activeN = Reg(UInt(4 bits)) init 0
  val activeK = Reg(UInt(7 bits)) init 0
  val aCount = Reg(UInt(16 bits)) init 0
  val bCount = Reg(UInt(16 bits)) init 0
  val cycle = Reg(UInt(16 bits)) init 0
  val outputCount = Reg(UInt(16 bits)) init 0
  val aMemory = Mem(SInt(8 bits), rows * maxK)
  val bMemory = Mem(SInt(weightWidth bits), maxK * cols)
  val sparseBMemory = if (sparse2of4) Some(Mem(UInt(32 bits), (maxK / 4) * cols)) else None
  val sparseResult = Vec(Vec(Reg(SInt(32 bits)) init 0, cols), rows)

  val sparseKValid = if (sparse2of4) io.cfg.k(1 downto 0) === 0 else True
  val legalConfig = io.cfg.m > 0 && io.cfg.m <= rows &&
    io.cfg.n > 0 && io.cfg.n <= cols && io.cfg.k > 0 && io.cfg.k <= maxK &&
    sparseKValid
  io.cfg.ready := state === State.load && aCount === 0 && bCount === 0 && legalConfig
  io.a.ready := state === State.load && activeK =/= 0 &&
    aCount < activeM * activeK && !io.cfg.valid
  io.b.ready := state === State.load && activeK =/= 0 &&
    bCount < (if (sparse2of4) (activeK >> 2) * activeN else activeK * activeN) && !io.cfg.valid
  io.start.ready := state === State.load && aCount === activeM * activeK &&
    bCount === (if (sparse2of4) (activeK >> 2) * activeN else activeK * activeN)
  io.c.valid := state === State.output
  io.c.payload := (if (sparse2of4)
    sparseResult((outputCount / activeN).resized)((outputCount % activeN).resized)
  else array.get.io.result((outputCount / activeN).resized)((outputCount % activeN).resized))
  array.foreach(_.io.clear := state === State.clear)

  for (row <- 0 until rows) {
    val reached = if (row == 0) True else cycle >= row
    val valid = state === State.run && row < activeM && reached && cycle - row < activeK
    array.foreach { denseArray =>
      denseArray.io.aValid(row) := valid
      denseArray.io
        .aLeft(row) := Mux(valid, aMemory.readAsync((row * maxK + cycle - row).resized), S(0, 8 bits))
    }
  }
  for (col <- 0 until cols) {
    val reached = if (col == 0) True else cycle >= col
    val valid = state === State.run && col < activeN && reached && cycle - col < activeK
    array.foreach { denseArray =>
      denseArray.io.bValid(col) := valid
      denseArray.io.bTop(col) := Mux(
        valid,
        bMemory.readAsync(((cycle - col) * cols + col).resized),
        S(0, weightWidth bits)
      )
    }
  }

  when(io.cfg.fire) {
    activeM := io.cfg.m
    activeN := io.cfg.n
    activeK := io.cfg.k
  }
  when(io.a.fire) {
    aMemory.write(((aCount / activeK) * maxK + aCount % activeK).resized, io.a.payload)
    aCount := aCount + 1
  }
  when(io.b.fire) {
    if (sparse2of4)
      sparseBMemory.get.write(
        ((bCount / activeN) * cols + bCount % activeN).resized,
        io.bStorageData.asUInt
      )
    else bMemory.write(((bCount / activeN) * cols + bCount % activeN).resized, io.b.payload)
    bCount := bCount + 1
  }

  when(state === State.load && io.start.fire) {
    state := State.clear
  } elsewhen (state === State.clear) {
    cycle := 0
    if (sparse2of4)
      for (row <- 0 until rows; col <- 0 until cols) sparseResult(row)(col) := 0
    state := State.run
  } elsewhen (state === State.run) {
    if (sparse2of4) {
      val positions0 = Vec(Seq(0, 0, 0, 1, 1, 2, 0, 0).map(U(_, 2 bits)))
      val positions1 = Vec(Seq(1, 2, 3, 2, 3, 3, 0, 0).map(U(_, 2 bits)))
      for (row <- 0 until rows; col <- 0 until cols) {
        val packed = sparseBMemory.get.readAsync((cycle * cols + col).resized)
        val pattern = packed(23 downto 16)
        val a0 = aMemory.readAsync((row * maxK + (cycle << 2) + positions0(pattern(2 downto 0))).resized)
        val a1 = aMemory.readAsync((row * maxK + (cycle << 2) + positions1(pattern(2 downto 0))).resized)
        val product0 = (a0 * packed(7 downto 0).asSInt).resize(32)
        val product1 = (a1 * packed(15 downto 8).asSInt).resize(32)
        when(row < activeM && col < activeN) {
          sparseResult(row)(col) := (sparseResult(row)(col) + product0 + product1).resize(32)
        }
      }
    }
    val lastCycle = if (sparse2of4) (activeK >> 2) - 1
                    else activeK + activeM + activeN - 3
    when(cycle === lastCycle) {
      outputCount := 0
      state := State.output
    } otherwise {
      cycle := cycle + 1
    }
  } elsewhen (state === State.output && io.c.fire) {
    when(outputCount === activeM * activeN - 1) {
      state := State.load
      aCount := 0
      bCount := 0
    } otherwise {
      outputCount := outputCount + 1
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
    extends Component {
  require(weightWidth == 4 || weightWidth == 8, "weight width must be 4 or 8")
  val io = new Bundle {
    val cfgValid = in Bool ()
    val cfgReady = out Bool ()
    val cfgM = in UInt (4 bits)
    val cfgN = in UInt (4 bits)
    val cfgK = in UInt (7 bits)
    val aValid = in Bool ()
    val aReady = out Bool ()
    val aData = in SInt (8 bits)
    val bValid = in Bool ()
    val bReady = out Bool ()
    val bData = in SInt (weightWidth bits)
    val bStorageData = in SInt (32 bits)
    val startValid = in Bool ()
    val startReady = out Bool ()
    val cValid = out Bool ()
    val cReady = in Bool ()
    val cData = out SInt (32 bits)
  }
  noIoPrefix()
  io.cfgValid.setName("cfg_valid")
  io.cfgReady.setName("cfg_ready")
  io.cfgM.setName("cfg_m")
  io.cfgN.setName("cfg_n")
  io.cfgK.setName("cfg_k")
  io.aValid.setName("a_valid")
  io.aReady.setName("a_ready")
  io.aData.setName("a_data")
  io.bValid.setName("b_valid")
  io.bReady.setName("b_ready")
  io.bData.setName("b_data")
  io.bStorageData.setName("b_storage_data")
  io.startValid.setName("start_valid")
  io.startReady.setName("start_ready")
  io.cValid.setName("c_valid")
  io.cReady.setName("c_ready")
  io.cData.setName("c_data")

  private val core = new MatMulEngineCore(rows, cols, maxK, weightWidth, sparse2of4)
  core.io.cfg.valid := io.cfgValid
  core.io.cfg.m := io.cfgM
  core.io.cfg.n := io.cfgN
  core.io.cfg.k := io.cfgK
  io.cfgReady := core.io.cfg.ready
  core.io.a.valid := io.aValid
  core.io.a.payload := io.aData
  io.aReady := core.io.a.ready
  core.io.b.valid := io.bValid
  core.io.b.payload := io.bData
  core.io.bStorageData := io.bStorageData
  io.bReady := core.io.b.ready
  core.io.start.valid := io.startValid
  core.io.start.payload := False
  io.startReady := core.io.start.ready
  io.cValid := core.io.c.valid
  core.io.c.ready := io.cReady
  io.cData := core.io.c.payload
}

object MatMulEngineGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "rtl"
    val rows = if (args.length > 1) args(1).toInt else 4
    val cols = if (args.length > 2) args(2).toInt else 4
    val maxK = if (args.length > 3) args(3).toInt else 32
    val weightWidth = if (args.length > 4) args(4).toInt else 8
    SpinalConfig(
      targetDirectory = target,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(new MatMulEngine(rows, cols, maxK, weightWidth))
  }
}
