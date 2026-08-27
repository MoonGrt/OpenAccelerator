package operators

import spinal.core._
import operators.norm.LayerNorm

/** Normalization family used by the component regression. */
class NormalizationTestTop extends Component {
  val io = new Bundle {
    val inputValid = in Bool (); val inputReady = out Bool ()
    val inputData = in SInt (8 bits); val outputValid = out Bool ()
    val outputReady = in Bool (); val outputData = out SInt (8 bits)
  }
  val layerNorm = new LayerNorm(4, 32)
  layerNorm.io.inputValid := io.inputValid; io.inputReady := layerNorm.io.inputReady
  layerNorm.io.inputData := io.inputData; io.outputValid := layerNorm.io.outputValid
  layerNorm.io.outputReady := io.outputReady; io.outputData := layerNorm.io.outputData
}
