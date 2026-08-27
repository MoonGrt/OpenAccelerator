package compute.array

import chisel3._

case class SystolicConfig(
    rows: Int = 4,
    cols: Int = 4,
    depth: Int = 4,
    dataWidth: Int = 8,
    weightWidth: Int = 8,
    accumulatorWidth: Int = 32,
    exportBoundary: Boolean = false
)

class SystolicPE(config: SystolicConfig) extends Module {
  val io = IO(new Bundle {
    val clear = Input(Bool())
    val aIn = Input(SInt(config.dataWidth.W))
    val aValidIn = Input(Bool())
    val bIn = Input(SInt(config.weightWidth.W))
    val bValidIn = Input(Bool())
    val aOut = Output(SInt(config.dataWidth.W))
    val aValidOut = Output(Bool())
    val bOut = Output(SInt(config.weightWidth.W))
    val bValidOut = Output(Bool())
    val accumulator = Output(SInt(config.accumulatorWidth.W))
  })

  val aPipe = RegInit(0.S(config.dataWidth.W))
  val bPipe = RegInit(0.S(config.weightWidth.W))
  val aValidPipe = RegInit(false.B)
  val bValidPipe = RegInit(false.B)
  val sum = RegInit(0.S(config.accumulatorWidth.W))
  val product = io.aIn * io.bIn

  when(io.clear) {
    aPipe := 0.S
    bPipe := 0.S
    aValidPipe := false.B
    bValidPipe := false.B
    sum := 0.S
  }.otherwise {
    aPipe := io.aIn
    bPipe := io.bIn
    aValidPipe := io.aValidIn
    bValidPipe := io.bValidIn
    when(io.aValidIn && io.bValidIn) {
      sum := sum + product
    }
  }

  io.aOut := aPipe
  io.aValidOut := aValidPipe
  io.bOut := bPipe
  io.bValidOut := bValidPipe
  io.accumulator := sum
}

class SystolicArray(config: SystolicConfig) extends Module {
  val io = IO(new Bundle {
    val clear = Input(Bool())
    val aLeft = Input(Vec(config.rows, SInt(config.dataWidth.W)))
    val aValid = Input(Vec(config.rows, Bool()))
    val bTop = Input(Vec(config.cols, SInt(config.weightWidth.W)))
    val bValid = Input(Vec(config.cols, Bool()))
    val aRight = Output(Vec(config.rows, SInt(config.dataWidth.W)))
    val aValidRight = Output(Vec(config.rows, Bool()))
    val bBottom = Output(Vec(config.cols, SInt(config.weightWidth.W)))
    val bValidBottom = Output(Vec(config.cols, Bool()))
    val result = Output(
      Vec(
        config.rows,
        Vec(config.cols, SInt(config.accumulatorWidth.W))
      )
    )
  })

  val pes = Seq.tabulate(config.rows, config.cols) { (_, _) =>
    Module(new SystolicPE(config))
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
      io.aRight(row) := 0.S
      io.aValidRight(row) := false.B
    }
  for (col <- 0 until config.cols)
    if (config.exportBoundary) {
      io.bBottom(col) := pes(config.rows - 1)(col).io.bOut
      io.bValidBottom(col) := pes(config.rows - 1)(col).io.bValidOut
    } else {
      io.bBottom(col) := 0.S
      io.bValidBottom(col) := false.B
    }
}
