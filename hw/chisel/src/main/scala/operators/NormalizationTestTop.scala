package operators

import chisel3._
import operators.norm.{LayerNorm, MaskedSoftmax, RMSNorm}
import operators.transformer.RotaryPositionEmbedding

/** Normalization family used by the component regression. */
class NormalizationTestTop extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(8.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(8.W))
    val rmsInputValid = Input(Bool()); val rmsInputReady = Output(Bool())
    val rmsInputData = Input(SInt(8.W)); val rmsInputGamma = Input(SInt(8.W))
    val rmsOutputValid = Output(Bool()); val rmsOutputReady = Input(Bool())
    val rmsOutputData = Output(SInt(8.W))
    val maskedInputValid = Input(Bool()); val maskedInputReady = Output(Bool())
    val maskedInputData = Input(SInt(8.W)); val maskedInputMask = Input(Bool())
    val maskedOutputValid = Output(Bool()); val maskedOutputReady = Input(Bool())
    val maskedOutputData = Output(SInt(8.W))
    val ropeInputValid = Input(Bool()); val ropeInputReady = Output(Bool())
    val ropeInputEven = Input(SInt(8.W)); val ropeInputOdd = Input(SInt(8.W))
    val ropeInputCos = Input(SInt(16.W)); val ropeInputSin = Input(SInt(16.W))
    val ropeOutputValid = Output(Bool()); val ropeOutputReady = Input(Bool())
    val ropeOutputEven = Output(SInt(8.W)); val ropeOutputOdd = Output(SInt(8.W))
  })
  val layerNorm = Module(new LayerNorm(4, 32))
  layerNorm.io.input_valid := io.inputValid; io.inputReady := layerNorm.io.input_ready
  layerNorm.io.input_data := io.inputData; io.outputValid := layerNorm.io.output_valid
  layerNorm.io.output_ready := io.outputReady; io.outputData := layerNorm.io.output_data

  val rmsNorm = Module(new RMSNorm(elements = 4))
  rmsNorm.io.inputValid := io.rmsInputValid; io.rmsInputReady := rmsNorm.io.inputReady
  rmsNorm.io.inputData := io.rmsInputData; rmsNorm.io.inputGamma := io.rmsInputGamma
  io.rmsOutputValid := rmsNorm.io.outputValid; rmsNorm.io.outputReady := io.rmsOutputReady
  io.rmsOutputData := rmsNorm.io.outputData

  val maskedSoftmax = Module(new MaskedSoftmax(elements = 4))
  maskedSoftmax.io.inputValid := io.maskedInputValid
  io.maskedInputReady := maskedSoftmax.io.inputReady
  maskedSoftmax.io.inputData := io.maskedInputData
  maskedSoftmax.io.inputMask := io.maskedInputMask
  io.maskedOutputValid := maskedSoftmax.io.outputValid
  maskedSoftmax.io.outputReady := io.maskedOutputReady
  io.maskedOutputData := maskedSoftmax.io.outputData

  val rope = Module(new RotaryPositionEmbedding())
  rope.io.inputValid := io.ropeInputValid
  io.ropeInputReady := rope.io.inputReady
  rope.io.inputEven := io.ropeInputEven
  rope.io.inputOdd := io.ropeInputOdd
  rope.io.inputCos := io.ropeInputCos
  rope.io.inputSin := io.ropeInputSin
  io.ropeOutputValid := rope.io.outputValid
  rope.io.outputReady := io.ropeOutputReady
  io.ropeOutputEven := rope.io.outputEven
  io.ropeOutputOdd := rope.io.outputOdd
}
