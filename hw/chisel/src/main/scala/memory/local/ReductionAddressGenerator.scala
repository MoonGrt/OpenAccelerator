package memory.local

import chisel3._
import chisel3.util._

/** Generates row-major source offsets for GAP and arbitrary-axis reductions.
  *
  * For a general reduction, `outputCoordinates` describes the rank-minus-one
  * output tensor. The selected axis is reinserted from `innerIndex` before the
  * input coordinate is flattened. GAP treats a CHW tensor as one spatial row
  * per channel, matching the network IR contract.
  */
final class ReductionAddressGenerator extends Module {
  val io = IO(new Bundle {
    val globalAverage = Input(Bool())
    val inputRank = Input(UInt(3.W))
    val inputDimensions = Input(Vec(4, UInt(32.W)))
    val axis = Input(UInt(2.W))
    val outputCoordinates = Input(Vec(4, UInt(32.W)))
    val outputIndex = Input(UInt(32.W))
    val innerIndex = Input(UInt(32.W))
    val reductionLength = Output(UInt(32.W))
    val inputOffset = Output(UInt(32.W))
  })

  val dimensions = Wire(Vec(4, UInt(32.W)))
  for (index <- 0 until 4) {
    dimensions(index) := Mux(io.inputDimensions(index) === 0.U, 1.U, io.inputDimensions(index))
  }

  val sourceCoordinates = Wire(Vec(4, UInt(32.W)))
  for (index <- 0 until 3) {
    when(index.U < io.axis) {
      sourceCoordinates(index) := io.outputCoordinates(index)
    }.elsewhen(index.U === io.axis) {
      sourceCoordinates(index) := io.innerIndex
    }.otherwise {
      sourceCoordinates(index) :=
        (if (index == 0) 0.U else io.outputCoordinates(index - 1))
    }
  }
  sourceCoordinates(3) := Mux(io.axis === 3.U, io.innerIndex, io.outputCoordinates(2))

  val flattened = MuxLookup(io.inputRank, sourceCoordinates(0))(
    Seq(
      2.U -> (sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)),
      3.U -> ((sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)) *
        dimensions(2) + sourceCoordinates(2)),
      4.U -> (((sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)) *
        dimensions(2) + sourceCoordinates(2)) * dimensions(3) + sourceCoordinates(3))
    )
  )
  val generalLength = MuxLookup(io.axis, dimensions(3))(
    Seq(0.U -> dimensions(0), 1.U -> dimensions(1), 2.U -> dimensions(2))
  )
  val spatialLength = dimensions(1) * dimensions(2)

  io.reductionLength := Mux(io.globalAverage, spatialLength, generalLength)
  io.inputOffset := Mux(
    io.globalAverage,
    io.outputIndex * spatialLength + io.innerIndex,
    flattened
  )
}
