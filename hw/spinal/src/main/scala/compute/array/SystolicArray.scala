package compute.array

import spinal.core._

case class SystolicConfig(
    rows: Int = 4,
    cols: Int = 4,
    depth: Int = 4,
    dataWidth: Int = 8,
    weightWidth: Int = 8,
    accumulatorWidth: Int = 32,
    exportBoundary: Boolean = false
)

/** Output-stationary processing element.
  *
  * A travels to the right, B travels downward, and the partial sum remains local. Separate valid
  * pipelines preserve the row/column skew.
  */
class SystolicPE(config: SystolicConfig) extends Component {
  val io = new Bundle {
    val clear = in Bool ()
    val aIn = in SInt (config.dataWidth bits)
    val aValidIn = in Bool ()
    val bIn = in SInt (config.weightWidth bits)
    val bValidIn = in Bool ()
    val aOut = out SInt (config.dataWidth bits)
    val aValidOut = out Bool ()
    val bOut = out SInt (config.weightWidth bits)
    val bValidOut = out Bool ()
    val accumulator = out SInt (config.accumulatorWidth bits)
  }

  val aPipe = Reg(SInt(config.dataWidth bits)) init 0
  val bPipe = Reg(SInt(config.weightWidth bits)) init 0
  val aValidPipe = Reg(Bool()) init False
  val bValidPipe = Reg(Bool()) init False
  val sum = Reg(SInt(config.accumulatorWidth bits)) init 0
  val product = (io.aIn * io.bIn).resize(config.accumulatorWidth bits)

  when(io.clear) {
    aPipe := 0
    bPipe := 0
    aValidPipe := False
    bValidPipe := False
    sum := 0
  } otherwise {
    aPipe := io.aIn
    bPipe := io.bIn
    aValidPipe := io.aValidIn
    bValidPipe := io.bValidIn
    when(io.aValidIn && io.bValidIn) {
      sum := (sum + product).resize(config.accumulatorWidth bits)
    }
  }

  io.aOut := aPipe
  io.aValidOut := aValidPipe
  io.bOut := bPipe
  io.bValidOut := bValidPipe
  io.accumulator := sum
}

/** Parameterized two-dimensional output-stationary systolic array. */
class SystolicArray(config: SystolicConfig) extends Component {
  val io = new Bundle {
    val clear = in Bool ()
    val aLeft = in Vec (SInt(config.dataWidth bits), config.rows)
    val aValid = in Vec (Bool(), config.rows)
    val bTop = in Vec (SInt(config.weightWidth bits), config.cols)
    val bValid = in Vec (Bool(), config.cols)
    val aRight = out Vec (SInt(config.dataWidth bits), config.rows)
    val aValidRight = out Vec (Bool(), config.rows)
    val bBottom = out Vec (SInt(config.weightWidth bits), config.cols)
    val bValidBottom = out Vec (Bool(), config.cols)
    val result = out Vec (
      Vec(SInt(config.accumulatorWidth bits), config.cols),
      config.rows
    )
  }

  val pes = Array.tabulate(config.rows, config.cols) { (_, _) =>
    new SystolicPE(config)
  }

  for (row <- 0 until config.rows; col <- 0 until config.cols) {
    val pe = pes(row)(col)
    pe.io.clear := io.clear

    if (col == 0) {
      pe.io.aIn := io.aLeft(row)
      pe.io.aValidIn := io.aValid(row)
    } else {
      pe.io.aIn := pes(row)(col - 1).io.aOut
      pe.io.aValidIn := pes(row)(col - 1).io.aValidOut
    }

    if (row == 0) {
      pe.io.bIn := io.bTop(col)
      pe.io.bValidIn := io.bValid(col)
    } else {
      pe.io.bIn := pes(row - 1)(col).io.bOut
      pe.io.bValidIn := pes(row - 1)(col).io.bValidOut
    }

    io.result(row)(col) := pe.io.accumulator
  }

  for (row <- 0 until config.rows)
    if (config.exportBoundary) {
      io.aRight(row) := pes(row)(config.cols - 1).io.aOut
      io.aValidRight(row) := pes(row)(config.cols - 1).io.aValidOut
    } else {
      io.aRight(row) := 0
      io.aValidRight(row) := False
    }
  for (col <- 0 until config.cols)
    if (config.exportBoundary) {
      io.bBottom(col) := pes(config.rows - 1)(col).io.bOut
      io.bValidBottom(col) := pes(config.rows - 1)(col).io.bValidOut
    } else {
      io.bBottom(col) := 0
      io.bValidBottom(col) := False
    }
}
