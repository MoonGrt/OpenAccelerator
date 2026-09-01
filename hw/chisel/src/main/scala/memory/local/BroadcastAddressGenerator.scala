package memory.local

import chisel3._
import chisel3.util._

/** NumPy trailing-axis broadcast address generation for two rank-1..4 tensors. */
final class BroadcastAddressGenerator extends RawModule {
  val io = IO(new Bundle {
    val input0Rank = Input(UInt(3.W))
    val input0Dimensions = Input(Vec(4, UInt(32.W)))
    val input1Rank = Input(UInt(3.W))
    val input1Dimensions = Input(Vec(4, UInt(32.W)))
    val outputRank = Input(UInt(3.W))
    val outputCoordinates = Input(Vec(4, UInt(32.W)))
    val input0Offset = Output(UInt(32.W))
    val input1Offset = Output(UInt(32.W))
  })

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

  private def broadcastCoordinates(rank: UInt, dimensions: Vec[UInt]): Vec[UInt] = {
    val coordinates = Wire(Vec(4, UInt(32.W)))
    coordinates.foreach(_ := 0.U)
    val rankDelta = io.outputRank - rank
    for (outputAxis <- 0 until 4) {
      when(outputAxis.U < io.outputRank && outputAxis.U >= rankDelta) {
        val inputAxis = outputAxis.U - rankDelta
        for (candidate <- 0 until 4) {
          when(inputAxis === candidate.U && dimensions(candidate) =/= 1.U) {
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
