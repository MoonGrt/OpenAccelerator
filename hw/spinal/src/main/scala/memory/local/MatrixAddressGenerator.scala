package memory.local

import spinal.core._

/** Decodes a row-major Linear or MatMul output element into operand addresses.
  *
  * Linear treats every leading input dimension as a flattened row and the last
  * dimension as K. MatMul supports rank-2 matrices and rank-3 batched matrices,
  * including independently transposed A and B operands.
  */
final class MatrixAddressGenerator extends Component {
  val io = new Bundle {
    val linear = in Bool ()
    val input0Rank = in UInt (3 bits)
    val input0Dimensions = in Vec (UInt(32 bits), 4)
    val input1Dimensions = in Vec (UInt(32 bits), 4)
    val outputRank = in UInt (3 bits)
    val outputDimensions = in Vec (UInt(32 bits), 4)
    val transposeA = in Bool ()
    val transposeB = in Bool ()
    val outputFeatures = in UInt (32 bits)
    val outputIndex = in UInt (32 bits)
    val innerIndex = in UInt (32 bits)
    val batchIndex = out UInt (32 bits)
    val rowIndex = out UInt (32 bits)
    val columnIndex = out UInt (32 bits)
    val reductionLength = out UInt (32 bits)
    val input0Offset = out UInt (32 bits)
    val input1Offset = out UInt (32 bits)
    val weightOffset = out UInt (32 bits)
    val biasOffset = out UInt (32 bits)
  }

  def nonZero(value: UInt) = Mux(value === 0, U(1, 32 bits), value)

  val inputLastDimension = UInt(32 bits)
  inputLastDimension := nonZero(io.input0Dimensions(0))
  switch(io.input0Rank) {
    is(U(2))(inputLastDimension := nonZero(io.input0Dimensions(1)))
    is(U(3))(inputLastDimension := nonZero(io.input0Dimensions(2)))
    is(U(4))(inputLastDimension := nonZero(io.input0Dimensions(3)))
  }
  val features = nonZero(io.outputFeatures)
  val batched = io.outputRank === 3
  val matrixRows = nonZero(Mux(batched, io.outputDimensions(1), io.outputDimensions(0)))
  val matrixColumns = nonZero(Mux(batched, io.outputDimensions(2), io.outputDimensions(1)))
  val matrixBatch = Mux(
    batched,
    io.outputIndex / (matrixRows * matrixColumns).resize(32),
    U(0, 32 bits)
  )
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
  io.batchIndex := Mux(io.linear, U(0, 32 bits), matrixBatch).resized
  io.rowIndex := Mux(io.linear, linearRow, matrixRow).resized
  io.columnIndex := Mux(io.linear, linearColumn, matrixColumn).resized
  io.reductionLength := nonZero(Mux(io.linear, inputLastDimension, matrixReduction)).resized

  val matrixAOffset = Mux(
    batched,
    io.input0Dimensions(1) * io.input0Dimensions(2) * matrixBatch + Mux(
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
    io.input1Dimensions(1) * io.input1Dimensions(2) * matrixBatch + Mux(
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
  io.input0Offset := Mux(
    io.linear,
    linearRow * inputLastDimension + io.innerIndex,
    matrixAOffset
  ).resized
  io.input1Offset := Mux(io.linear, U(0, 32 bits), matrixBOffset).resized
  io.weightOffset := (linearColumn * inputLastDimension + io.innerIndex).resized
  io.biasOffset := linearColumn.resized
}
