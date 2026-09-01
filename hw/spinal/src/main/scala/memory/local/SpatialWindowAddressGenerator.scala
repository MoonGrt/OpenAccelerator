package memory.local

import spinal.core._

/** Address generation shared by iterative convolution and pooling engines.
  *
  * `convolution` selects whether `innerIndex` includes an input-channel term.
  * All returned addresses are offsets relative to the selected tensor or
  * parameter base. Out-of-bounds taps return offset zero with `inBounds` low.
  */
final class SpatialWindowAddressGenerator extends Component {
  val io = new Bundle {
    val convolution = in Bool ()
    val inputChannels = in UInt (32 bits)
    val inputRows = in UInt (32 bits)
    val inputColumns = in UInt (32 bits)
    val outputChannels = in UInt (32 bits)
    val outputRows = in UInt (32 bits)
    val outputColumns = in UInt (32 bits)
    val kernelRows = in UInt (32 bits)
    val kernelColumns = in UInt (32 bits)
    val strideRows = in UInt (32 bits)
    val strideColumns = in UInt (32 bits)
    val dilationRows = in UInt (32 bits)
    val dilationColumns = in UInt (32 bits)
    val paddingRows = in UInt (32 bits)
    val paddingColumns = in UInt (32 bits)
    val groups = in UInt (32 bits)
    val outputIndex = in UInt (32 bits)
    val innerIndex = in UInt (32 bits)
    val inputOffset = out UInt (32 bits)
    val weightOffset = out UInt (32 bits)
    val outputChannel = out UInt (32 bits)
    val reductionLength = out UInt (32 bits)
    val inBounds = out Bool ()
  }

  val safeGroups = Mux(io.groups === 0, U(1, 32 bits), io.groups)
  val safeKernelRows = Mux(io.kernelRows === 0, U(1, 32 bits), io.kernelRows)
  val safeKernelColumns = Mux(io.kernelColumns === 0, U(1, 32 bits), io.kernelColumns)
  val safeOutputRows = Mux(io.outputRows === 0, U(1, 32 bits), io.outputRows)
  val safeOutputColumns = Mux(io.outputColumns === 0, U(1, 32 bits), io.outputColumns)
  val groupInputChannels = io.inputChannels / safeGroups
  val rawGroupOutputChannels = io.outputChannels / safeGroups
  val groupOutputChannels = Mux(rawGroupOutputChannels === 0, U(1, 32 bits), rawGroupOutputChannels)
  val taps = (safeKernelRows * safeKernelColumns).resize(32)
  val convolutionLength = (groupInputChannels * taps).resize(32)
  io.reductionLength := Mux(io.convolution, convolutionLength, taps)

  val outputPlane = (safeOutputRows * safeOutputColumns).resize(32)
  val outputChannel = io.outputIndex / outputPlane
  val outputRow = (io.outputIndex / safeOutputColumns) % safeOutputRows
  val outputColumn = io.outputIndex % safeOutputColumns
  val localChannel = Mux(io.convolution, io.innerIndex / taps, U(0, 32 bits))
  val kernelRow = (io.innerIndex / safeKernelColumns) % safeKernelRows
  val kernelColumn = io.innerIndex % safeKernelColumns
  val inputChannel = Mux(
    io.convolution,
    (outputChannel / groupOutputChannels) * groupInputChannels + localChannel,
    outputChannel
  ).resize(32)
  val dilationRows = Mux(io.convolution, io.dilationRows, U(1, 32 bits))
  val dilationColumns = Mux(io.convolution, io.dilationColumns, U(1, 32 bits))
  val sourceRow =
    (outputRow * io.strideRows + kernelRow * dilationRows).asSInt.resize(64) -
      io.paddingRows.asSInt.resize(64)
  val sourceColumn =
    (outputColumn * io.strideColumns + kernelColumn * dilationColumns).asSInt.resize(64) -
      io.paddingColumns.asSInt.resize(64)

  io.outputChannel := outputChannel.resized
  io.inBounds := sourceRow >= 0 && sourceRow < io.inputRows.asSInt.resize(64) &&
    sourceColumn >= 0 && sourceColumn < io.inputColumns.asSInt.resize(64)
  io.inputOffset := Mux(
    io.inBounds,
    inputChannel * io.inputRows * io.inputColumns +
      sourceRow.asUInt * io.inputColumns + sourceColumn.asUInt,
    U(0)
  ).resized
  io.weightOffset := (outputChannel * convolutionLength + io.innerIndex).resized
}
