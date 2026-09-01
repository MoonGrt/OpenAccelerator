package memory.local

import spinal.core._

/** NumPy trailing-axis broadcast address generation for two rank-1..4 tensors. */
final class BroadcastAddressGenerator extends Component {
  val io = new Bundle {
    val input0Rank = in UInt (3 bits)
    val input0Dimensions = in Vec (UInt(32 bits), 4)
    val input1Rank = in UInt (3 bits)
    val input1Dimensions = in Vec (UInt(32 bits), 4)
    val outputRank = in UInt (3 bits)
    val outputCoordinates = in Vec (UInt(32 bits), 4)
    val input0Offset = out UInt (32 bits)
    val input1Offset = out UInt (32 bits)
  }

  private def flatten(rank: UInt, dimensions: Vec[UInt], coordinates: Vec[UInt]) = {
    val result = UInt(32 bits)
    result := coordinates(0)
    switch(rank) {
      is(U(2))(result := (coordinates(0) * dimensions(1) + coordinates(1)).resized)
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

  private def broadcastCoordinates(rank: UInt, dimensions: Vec[UInt]) = {
    val coordinates = Vec(UInt(32 bits), 4)
    coordinates.foreach(_ := 0)
    val rankDelta = io.outputRank - rank
    for (outputAxis <- 0 until 4) {
      when(U(outputAxis, 3 bits) < io.outputRank && U(outputAxis, 3 bits) >= rankDelta) {
        val inputAxis = U(outputAxis, 3 bits) - rankDelta
        for (candidate <- 0 until 4) {
          when(inputAxis === candidate && dimensions(candidate) =/= 1) {
            coordinates(candidate) := io.outputCoordinates(outputAxis)
          }
        }
      }
    }
    coordinates
  }

  private val coordinates0 = broadcastCoordinates(io.input0Rank, io.input0Dimensions)
  private val coordinates1 = broadcastCoordinates(io.input1Rank, io.input1Dimensions)
  io.input0Offset := flatten(io.input0Rank, io.input0Dimensions, coordinates0)
  io.input1Offset := flatten(io.input1Rank, io.input1Dimensions, coordinates1)
}
