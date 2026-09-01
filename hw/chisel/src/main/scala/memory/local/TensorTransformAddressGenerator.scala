package memory.local

import accel.NetworkOpcode
import chisel3._
import chisel3.util._

/** Generates source offsets for static tensor-layout transformations.
  *
  * Permute, concat, pad, slice, and nearest-neighbor resize share this
  * row-major coordinate path. Other opcodes preserve the direct linear index.
  */
final class TensorTransformAddressGenerator extends Module {
  val io = IO(new Bundle {
    val opcode = Input(UInt(32.W))
    val input0Rank = Input(UInt(3.W))
    val input0Dimensions = Input(Vec(4, UInt(32.W)))
    val input1Rank = Input(UInt(3.W))
    val input1Dimensions = Input(Vec(4, UInt(32.W)))
    val outputRank = Input(UInt(3.W))
    val outputCoordinates = Input(Vec(4, UInt(32.W)))
    val outputIndex = Input(UInt(32.W))
    val axis = Input(UInt(2.W))
    val permutation = Input(Vec(4, UInt(2.W)))
    val starts = Input(Vec(4, UInt(32.W)))
    val steps = Input(Vec(4, UInt(32.W)))
    val paddingTop = Input(UInt(32.W))
    val paddingLeft = Input(UInt(32.W))
    val scaleRows = Input(UInt(32.W))
    val scaleColumns = Input(UInt(32.W))
    val sourceOffset = Output(UInt(32.W))
    val useSecondary = Output(Bool())
    val sourceInBounds = Output(Bool())
  })

  private def safeDimensions(values: Vec[UInt]): Vec[UInt] = {
    val result = Wire(Vec(4, UInt(32.W)))
    for (index <- 0 until 4) {
      result(index) := Mux(values(index) === 0.U, 1.U, values(index))
    }
    result
  }

  private def flatten(rank: UInt, dimensions: Vec[UInt], coordinates: Vec[UInt]): UInt =
    MuxLookup(rank, coordinates(0))(
      Seq(
        2.U -> (coordinates(0) * dimensions(1) + coordinates(1)),
        3.U -> ((coordinates(0) * dimensions(1) + coordinates(1)) * dimensions(2) +
          coordinates(2)),
        4.U -> (((coordinates(0) * dimensions(1) + coordinates(1)) * dimensions(2) +
          coordinates(2)) * dimensions(3) + coordinates(3))
      )
    )

  val input0Dimensions = safeDimensions(io.input0Dimensions)
  val input1Dimensions = safeDimensions(io.input1Dimensions)
  val coordinates = Wire(Vec(4, UInt(32.W)))
  coordinates := io.outputCoordinates

  val concatSecond = WireDefault(false.B)
  val padInBounds = WireDefault(true.B)
  val safeScaleRows = Mux(io.scaleRows === 0.U, 1.U, io.scaleRows)
  val safeScaleColumns = Mux(io.scaleColumns === 0.U, 1.U, io.scaleColumns)

  when(io.opcode === NetworkOpcode.Permute.U) {
    coordinates.foreach(_ := 0.U)
    for (outputAxis <- 0 until 4) {
      when(outputAxis.U < io.outputRank) {
        switch(io.permutation(outputAxis)) {
          is(0.U)(coordinates(0) := io.outputCoordinates(outputAxis))
          is(1.U)(coordinates(1) := io.outputCoordinates(outputAxis))
          is(2.U)(coordinates(2) := io.outputCoordinates(outputAxis))
          is(3.U)(coordinates(3) := io.outputCoordinates(outputAxis))
        }
      }
    }
  }.elsewhen(io.opcode === NetworkOpcode.Slice.U) {
    for (index <- 0 until 4) {
      coordinates(index) := io.starts(index) + io.outputCoordinates(index) * io.steps(index)
    }
  }.elsewhen(io.opcode === NetworkOpcode.Resize.U) {
    coordinates(1) := io.outputCoordinates(1) / safeScaleRows
    coordinates(2) := io.outputCoordinates(2) / safeScaleColumns
  }.elsewhen(io.opcode === NetworkOpcode.Pad2D.U) {
    val sourceRow = io.outputCoordinates(1).zext - io.paddingTop.zext
    val sourceColumn = io.outputCoordinates(2).zext - io.paddingLeft.zext
    padInBounds := sourceRow >= 0.S && sourceRow < input0Dimensions(1).zext &&
      sourceColumn >= 0.S && sourceColumn < input0Dimensions(2).zext
    coordinates(1) := sourceRow.asUInt
    coordinates(2) := sourceColumn.asUInt
  }.elsewhen(io.opcode === NetworkOpcode.Concat.U) {
    for (index <- 0 until 4) {
      when(io.axis === index.U) {
        concatSecond := io.outputCoordinates(index) >= input0Dimensions(index)
        coordinates(index) := Mux(
          io.outputCoordinates(index) < input0Dimensions(index),
          io.outputCoordinates(index),
          io.outputCoordinates(index) - input0Dimensions(index)
        )
      }
    }
  }

  val transformed = Seq(
    NetworkOpcode.Permute,
    NetworkOpcode.Concat,
    NetworkOpcode.Pad2D,
    NetworkOpcode.Slice,
    NetworkOpcode.Resize
  ).map(opcode => io.opcode === opcode.U).reduce(_ || _)
  val primaryOffset = flatten(io.input0Rank, input0Dimensions, coordinates)
  val secondaryOffset = flatten(io.input1Rank, input1Dimensions, coordinates)

  io.useSecondary := io.opcode === NetworkOpcode.Concat.U && concatSecond
  io.sourceInBounds := io.opcode =/= NetworkOpcode.Pad2D.U || padInBounds
  io.sourceOffset := Mux(
    transformed,
    Mux(io.useSecondary, secondaryOffset, primaryOffset),
    io.outputIndex
  )
}
