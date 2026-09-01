package memory.local

import chisel3._

/** Address generation shared by iterative convolution and pooling engines.
  *
  * `convolution` selects whether `innerIndex` includes an input-channel term.
  * All returned addresses are offsets relative to the selected tensor or
  * parameter base. Out-of-bounds taps return offset zero with `inBounds` low.
  */
final class SpatialWindowAddressGenerator extends Module {
  val io = IO(new Bundle {
    val convolution = Input(Bool())
    val inputChannels = Input(UInt(32.W))
    val inputRows = Input(UInt(32.W))
    val inputColumns = Input(UInt(32.W))
    val outputChannels = Input(UInt(32.W))
    val outputRows = Input(UInt(32.W))
    val outputColumns = Input(UInt(32.W))
    val kernelRows = Input(UInt(32.W))
    val kernelColumns = Input(UInt(32.W))
    val strideRows = Input(UInt(32.W))
    val strideColumns = Input(UInt(32.W))
    val dilationRows = Input(UInt(32.W))
    val dilationColumns = Input(UInt(32.W))
    val paddingRows = Input(UInt(32.W))
    val paddingColumns = Input(UInt(32.W))
    val groups = Input(UInt(32.W))
    val outputIndex = Input(UInt(32.W))
    val innerIndex = Input(UInt(32.W))
    val inputOffset = Output(UInt(32.W))
    val weightOffset = Output(UInt(32.W))
    val outputChannel = Output(UInt(32.W))
    val reductionLength = Output(UInt(32.W))
    val inBounds = Output(Bool())
  })

  val safeGroups = Mux(io.groups === 0.U, 1.U, io.groups)
  val safeKernelRows = Mux(io.kernelRows === 0.U, 1.U, io.kernelRows)
  val safeKernelColumns = Mux(io.kernelColumns === 0.U, 1.U, io.kernelColumns)
  val safeOutputRows = Mux(io.outputRows === 0.U, 1.U, io.outputRows)
  val safeOutputColumns = Mux(io.outputColumns === 0.U, 1.U, io.outputColumns)
  val groupInputChannels = io.inputChannels / safeGroups
  val groupOutputChannels = Mux(io.outputChannels / safeGroups === 0.U, 1.U, io.outputChannels / safeGroups)
  val taps = safeKernelRows * safeKernelColumns
  val convolutionLength = groupInputChannels * taps
  io.reductionLength := Mux(io.convolution, convolutionLength, taps)

  val outputPlane = safeOutputRows * safeOutputColumns
  val outputChannel = io.outputIndex / outputPlane
  val outputRow = (io.outputIndex / safeOutputColumns) % safeOutputRows
  val outputColumn = io.outputIndex % safeOutputColumns
  val localChannel = Mux(io.convolution, io.innerIndex / taps, 0.U)
  val kernelRow = (io.innerIndex / safeKernelColumns) % safeKernelRows
  val kernelColumn = io.innerIndex % safeKernelColumns
  val inputChannel = Mux(
    io.convolution,
    (outputChannel / groupOutputChannels) * groupInputChannels + localChannel,
    outputChannel
  )
  val dilationRows = Mux(io.convolution, io.dilationRows, 1.U)
  val dilationColumns = Mux(io.convolution, io.dilationColumns, 1.U)
  val sourceRow =
    (outputRow * io.strideRows + kernelRow * dilationRows).zext - io.paddingRows.zext
  val sourceColumn =
    (outputColumn * io.strideColumns + kernelColumn * dilationColumns).zext -
      io.paddingColumns.zext

  io.outputChannel := outputChannel
  io.inBounds := sourceRow >= 0.S && sourceRow < io.inputRows.zext &&
    sourceColumn >= 0.S && sourceColumn < io.inputColumns.zext
  io.inputOffset := Mux(
    io.inBounds,
    inputChannel * io.inputRows * io.inputColumns +
      sourceRow.asUInt * io.inputColumns + sourceColumn.asUInt,
    0.U
  )
  io.weightOffset := outputChannel * convolutionLength + io.innerIndex
}
