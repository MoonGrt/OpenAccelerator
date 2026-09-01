package memory.local

import accel.NetworkOpcode
import spinal.core._

/** Generates source offsets for static tensor-layout transformations.
  *
  * Permute, concat, pad, slice, and nearest-neighbor resize share this
  * row-major coordinate path. Other opcodes preserve the direct linear index.
  */
final class TensorTransformAddressGenerator extends Component {
  val io = new Bundle {
    val opcode = in UInt (32 bits)
    val input0Rank = in UInt (3 bits)
    val input0Dimensions = in Vec (UInt(32 bits), 4)
    val input1Rank = in UInt (3 bits)
    val input1Dimensions = in Vec (UInt(32 bits), 4)
    val outputRank = in UInt (3 bits)
    val outputCoordinates = in Vec (UInt(32 bits), 4)
    val outputIndex = in UInt (32 bits)
    val axis = in UInt (2 bits)
    val permutation = in Vec (UInt(2 bits), 4)
    val starts = in Vec (UInt(32 bits), 4)
    val steps = in Vec (UInt(32 bits), 4)
    val paddingTop = in UInt (32 bits)
    val paddingLeft = in UInt (32 bits)
    val scaleRows = in UInt (32 bits)
    val scaleColumns = in UInt (32 bits)
    val sourceOffset = out UInt (32 bits)
    val useSecondary = out Bool ()
    val sourceInBounds = out Bool ()
  }

  def safeDimensions(values: Vec[UInt]) = {
    val result = Vec(UInt(32 bits), 4)
    for (index <- 0 until 4) {
      result(index) := Mux(values(index) === 0, U(1, 32 bits), values(index))
    }
    result
  }

  def flatten(rank: UInt, dimensions: Vec[UInt], coordinates: Vec[UInt]) = {
    val result = UInt(32 bits)
    result := coordinates(0)
    switch(rank) {
      is(U(2)) {
        result := (coordinates(0) * dimensions(1) + coordinates(1)).resized
      }
      is(U(3)) {
        result := ((coordinates(0) * dimensions(1) + coordinates(1)) * dimensions(2) +
          coordinates(2)).resized
      }
      is(U(4)) {
        result := (((coordinates(0) * dimensions(1) + coordinates(1)) * dimensions(2) +
          coordinates(2)) * dimensions(3) + coordinates(3)).resized
      }
    }
    result
  }

  val input0Dimensions = safeDimensions(io.input0Dimensions)
  val input1Dimensions = safeDimensions(io.input1Dimensions)
  val coordinates = Vec(UInt(32 bits), 4)
  coordinates := io.outputCoordinates
  val concatSecond = Bool()
  val padInBounds = Bool()
  concatSecond := False
  padInBounds := True
  val safeScaleRows = Mux(io.scaleRows === 0, U(1, 32 bits), io.scaleRows)
  val safeScaleColumns = Mux(io.scaleColumns === 0, U(1, 32 bits), io.scaleColumns)

  when(io.opcode === NetworkOpcode.Permute) {
    coordinates.foreach(_ := 0)
    for (outputAxis <- 0 until 4) {
      when(U(outputAxis, 3 bits) < io.outputRank) {
        switch(io.permutation(outputAxis)) {
          is(U(0))(coordinates(0) := io.outputCoordinates(outputAxis))
          is(U(1))(coordinates(1) := io.outputCoordinates(outputAxis))
          is(U(2))(coordinates(2) := io.outputCoordinates(outputAxis))
          default(coordinates(3) := io.outputCoordinates(outputAxis))
        }
      }
    }
  }.elsewhen(io.opcode === NetworkOpcode.Slice) {
    for (index <- 0 until 4) {
      coordinates(index) :=
        (io.starts(index) + io.outputCoordinates(index) * io.steps(index)).resized
    }
  }.elsewhen(io.opcode === NetworkOpcode.Resize) {
    coordinates(1) := io.outputCoordinates(1) / safeScaleRows
    coordinates(2) := io.outputCoordinates(2) / safeScaleColumns
  }.elsewhen(io.opcode === NetworkOpcode.Pad2D) {
    val sourceRow = io.outputCoordinates(1).asSInt.resize(64) - io.paddingTop.asSInt.resize(64)
    val sourceColumn =
      io.outputCoordinates(2).asSInt.resize(64) - io.paddingLeft.asSInt.resize(64)
    padInBounds := sourceRow >= 0 && sourceRow < input0Dimensions(1).asSInt.resize(64) &&
      sourceColumn >= 0 && sourceColumn < input0Dimensions(2).asSInt.resize(64)
    coordinates(1) := sourceRow.asUInt.resized
    coordinates(2) := sourceColumn.asUInt.resized
  }.elsewhen(io.opcode === NetworkOpcode.Concat) {
    for (index <- 0 until 4) {
      when(io.axis === index) {
        concatSecond := io.outputCoordinates(index) >= input0Dimensions(index)
        coordinates(index) := Mux(
          io.outputCoordinates(index) < input0Dimensions(index),
          io.outputCoordinates(index),
          io.outputCoordinates(index) - input0Dimensions(index)
        )
      }
    }
  }

  val transformed =
    io.opcode === NetworkOpcode.Permute || io.opcode === NetworkOpcode.Concat ||
      io.opcode === NetworkOpcode.Pad2D || io.opcode === NetworkOpcode.Slice ||
      io.opcode === NetworkOpcode.Resize
  val primaryOffset = flatten(io.input0Rank, input0Dimensions, coordinates)
  val secondaryOffset = flatten(io.input1Rank, input1Dimensions, coordinates)

  io.useSecondary := io.opcode === NetworkOpcode.Concat && concatSecond
  io.sourceInBounds := io.opcode =/= NetworkOpcode.Pad2D || padInBounds
  io.sourceOffset := Mux(
    transformed,
    Mux(io.useSecondary, secondaryOffset, primaryOffset),
    io.outputIndex
  )
}
