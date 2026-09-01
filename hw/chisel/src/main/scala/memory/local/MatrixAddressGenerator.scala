package memory.local

import chisel3._
import chisel3.util._

/** Decodes a row-major Linear or MatMul output element into operand addresses.
  *
  * Linear treats every leading input dimension as a flattened row and the last
  * dimension as K. MatMul supports rank-2 matrices and rank-3 batched matrices,
  * including independently transposed A and B operands.
  */
final class MatrixAddressGenerator extends Module {
  val io = IO(new Bundle {
    val linear = Input(Bool())
    val input0Rank = Input(UInt(3.W))
    val input0Dimensions = Input(Vec(4, UInt(32.W)))
    val input1Dimensions = Input(Vec(4, UInt(32.W)))
    val outputRank = Input(UInt(3.W))
    val outputDimensions = Input(Vec(4, UInt(32.W)))
    val transposeA = Input(Bool())
    val transposeB = Input(Bool())
    val outputFeatures = Input(UInt(32.W))
    val outputIndex = Input(UInt(32.W))
    val innerIndex = Input(UInt(32.W))
    val batchIndex = Output(UInt(32.W))
    val rowIndex = Output(UInt(32.W))
    val columnIndex = Output(UInt(32.W))
    val reductionLength = Output(UInt(32.W))
    val input0Offset = Output(UInt(32.W))
    val input1Offset = Output(UInt(32.W))
    val weightOffset = Output(UInt(32.W))
    val biasOffset = Output(UInt(32.W))
  })

  private def nonZero(value: UInt): UInt = Mux(value === 0.U, 1.U, value)

  val inputLastDimension = MuxLookup(io.input0Rank, nonZero(io.input0Dimensions(0)))(
    Seq(
      2.U -> nonZero(io.input0Dimensions(1)),
      3.U -> nonZero(io.input0Dimensions(2)),
      4.U -> nonZero(io.input0Dimensions(3))
    )
  )
  val features = nonZero(io.outputFeatures)
  val batched = io.outputRank === 3.U
  val matrixRows = nonZero(Mux(batched, io.outputDimensions(1), io.outputDimensions(0)))
  val matrixColumns = nonZero(Mux(batched, io.outputDimensions(2), io.outputDimensions(1)))
  val matrixBatch = Mux(batched, io.outputIndex / (matrixRows * matrixColumns), 0.U)
  val matrixRow = Mux(
    batched,
    (io.outputIndex / matrixColumns) % matrixRows,
    io.outputIndex / matrixColumns
  )
  val matrixColumn = io.outputIndex % matrixColumns
  val matrixReduction = Mux(
    batched,
    Mux(io.transposeA, io.input0Dimensions(1), io.input0Dimensions(2)),
    Mux(io.transposeA, io.input0Dimensions(0), io.input0Dimensions(1))
  )

  val linearRow = io.outputIndex / features
  val linearColumn = io.outputIndex % features
  val selectedBatch = Mux(io.linear, 0.U, matrixBatch)
  val selectedRow = Mux(io.linear, linearRow, matrixRow)
  val selectedColumn = Mux(io.linear, linearColumn, matrixColumn)
  val selectedReduction = nonZero(Mux(io.linear, inputLastDimension, matrixReduction))

  val matrixAOffset = Mux(
    batched,
    matrixBatch * io.input0Dimensions(1) * io.input0Dimensions(2) + Mux(
      io.transposeA,
      io.innerIndex * io.input0Dimensions(2) + matrixRow,
      matrixRow * io.input0Dimensions(2) + io.innerIndex
    ),
    Mux(
      io.transposeA,
      io.innerIndex * io.input0Dimensions(1) + matrixRow,
      matrixRow * io.input0Dimensions(1) + io.innerIndex
    )
  )
  val matrixBOffset = Mux(
    batched,
    matrixBatch * io.input1Dimensions(1) * io.input1Dimensions(2) + Mux(
      io.transposeB,
      matrixColumn * io.input1Dimensions(2) + io.innerIndex,
      io.innerIndex * io.input1Dimensions(2) + matrixColumn
    ),
    Mux(
      io.transposeB,
      matrixColumn * io.input1Dimensions(1) + io.innerIndex,
      io.innerIndex * io.input1Dimensions(1) + matrixColumn
    )
  )

  io.batchIndex := selectedBatch
  io.rowIndex := selectedRow
  io.columnIndex := selectedColumn
  io.reductionLength := selectedReduction
  io.input0Offset := Mux(
    io.linear,
    linearRow * inputLastDimension + io.innerIndex,
    matrixAOffset
  )
  io.input1Offset := Mux(io.linear, 0.U, matrixBOffset)
  io.weightOffset := linearColumn * inputLastDimension + io.innerIndex
  io.biasOffset := linearColumn
}
