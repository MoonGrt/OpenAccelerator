package operators

import spinal.core._
import operators.norm.{LayerNorm, MaskedSoftmax, RMSNorm}
import operators.transformer.RotaryPositionEmbedding

/** Normalization family used by the component regression. */
class NormalizationTestTop extends Component {
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ()
    val inputData = in SInt (8 bits); val outputValid = out Bool ()
    val outputReady = in Bool (); val outputData = out SInt (8 bits)
    val rmsInputValid = in Bool (); val rmsInputReady = out Bool ()
    val rmsInputData = in SInt (8 bits); val rmsInputGamma = in SInt (8 bits)
    val rmsOutputValid = out Bool (); val rmsOutputReady = in Bool ()
    val rmsOutputData = out SInt (8 bits)
    val maskedInputValid = in Bool (); val maskedInputReady = out Bool ()
    val maskedInputData = in SInt (8 bits); val maskedInputMask = in Bool ()
    val maskedOutputValid = out Bool (); val maskedOutputReady = in Bool ()
    val maskedOutputData = out SInt (8 bits)
    val ropeInputValid = in Bool (); val ropeInputReady = out Bool ()
    val ropeInputEven = in SInt (8 bits); val ropeInputOdd = in SInt (8 bits)
    val ropeInputCos = in SInt (16 bits); val ropeInputSin = in SInt (16 bits)
    val ropeOutputValid = out Bool (); val ropeOutputReady = in Bool ()
    val ropeOutputEven = out SInt (8 bits); val ropeOutputOdd = out SInt (8 bits)
  }
  val layerNorm = new LayerNorm(4, 32)
  layerNorm.io.inputValid := io.inputValid; io.inputReady := layerNorm.io.inputReady
  layerNorm.io.inputData := io.inputData; io.outputValid := layerNorm.io.outputValid
  layerNorm.io.outputReady := io.outputReady; io.outputData := layerNorm.io.outputData

  val rmsNorm = new RMSNorm(elements = 4)
  rmsNorm.io.inputValid := io.rmsInputValid; io.rmsInputReady := rmsNorm.io.inputReady
  rmsNorm.io.inputData := io.rmsInputData; rmsNorm.io.inputGamma := io.rmsInputGamma
  io.rmsOutputValid := rmsNorm.io.outputValid; rmsNorm.io.outputReady := io.rmsOutputReady
  io.rmsOutputData := rmsNorm.io.outputData

  val maskedSoftmax = new MaskedSoftmax(elements = 4)
  maskedSoftmax.io.inputValid := io.maskedInputValid
  io.maskedInputReady := maskedSoftmax.io.inputReady
  maskedSoftmax.io.inputData := io.maskedInputData
  maskedSoftmax.io.inputMask := io.maskedInputMask
  io.maskedOutputValid := maskedSoftmax.io.outputValid
  maskedSoftmax.io.outputReady := io.maskedOutputReady
  io.maskedOutputData := maskedSoftmax.io.outputData

  val rope = new RotaryPositionEmbedding()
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
