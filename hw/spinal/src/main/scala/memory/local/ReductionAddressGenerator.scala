package memory.local

import spinal.core._

/** Generates row-major source offsets for GAP and arbitrary-axis reductions.
  *
  * For a general reduction, `outputCoordinates` describes the rank-minus-one
  * output tensor. The selected axis is reinserted from `innerIndex` before the
  * input coordinate is flattened. GAP treats a CHW tensor as one spatial row
  * per channel, matching the network IR contract.
  */
final class ReductionAddressGenerator extends Component {
  val io = new Bundle {
    val globalAverage = in Bool ()
    val inputRank = in UInt (3 bits)
    val inputDimensions = in Vec (UInt(32 bits), 4)
    val axis = in UInt (2 bits)
    val outputCoordinates = in Vec (UInt(32 bits), 4)
    val outputIndex = in UInt (32 bits)
    val innerIndex = in UInt (32 bits)
    val reductionLength = out UInt (32 bits)
    val inputOffset = out UInt (32 bits)
  }

  val dimensions = Vec(UInt(32 bits), 4)
  for (index <- 0 until 4) {
    dimensions(index) := Mux(io.inputDimensions(index) === 0, U(1, 32 bits), io.inputDimensions(index))
  }

  val sourceCoordinates = Vec(UInt(32 bits), 4)
  for (index <- 0 until 3) {
    when(U(index, 2 bits) < io.axis) {
      sourceCoordinates(index) := io.outputCoordinates(index)
    }.elsewhen(U(index, 2 bits) === io.axis) {
      sourceCoordinates(index) := io.innerIndex
    }.otherwise {
      sourceCoordinates(index) :=
        (if (index == 0) U(0, 32 bits) else io.outputCoordinates(index - 1))
    }
  }
  sourceCoordinates(3) := Mux(io.axis === 3, io.innerIndex, io.outputCoordinates(2))

  val flattened = UInt(32 bits)
  flattened := sourceCoordinates(0)
  switch(io.inputRank) {
    is(U(2)) {
      flattened := (sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)).resized
    }
    is(U(3)) {
      flattened := ((sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)) *
        dimensions(2) + sourceCoordinates(2)).resized
    }
    is(U(4)) {
      flattened := (((sourceCoordinates(0) * dimensions(1) + sourceCoordinates(1)) *
        dimensions(2) + sourceCoordinates(2)) * dimensions(3) + sourceCoordinates(3)).resized
    }
  }

  val generalLength = UInt(32 bits)
  generalLength := dimensions(3)
  switch(io.axis) {
    is(U(0))(generalLength := dimensions(0))
    is(U(1))(generalLength := dimensions(1))
    is(U(2))(generalLength := dimensions(2))
  }
  val spatialLength = (dimensions(1) * dimensions(2)).resize(32)

  io.reductionLength := Mux(io.globalAverage, spatialLength, generalLength)
  io.inputOffset := Mux(
    io.globalAverage,
    io.outputIndex * spatialLength + io.innerIndex,
    flattened
  ).resized
}
