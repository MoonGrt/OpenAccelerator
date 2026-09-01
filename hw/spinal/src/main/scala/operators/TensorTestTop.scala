package operators

import spinal.core._
import operators.tensor.{Concat, Elementwise, Flatten, LayoutConvert, Split}

/** Elementwise and tensor-layout family used by the component regression. */
class TensorTestTop extends Component {
  val io = new Bundle {
    val lhs = in SInt (8 bits); val rhs = in SInt (8 bits); val mode = in UInt (2 bits)
    val result = out SInt (32 bits)
    val concatAValid = in Bool (); val concatAReady = out Bool ()
    val concatAData = in SInt (8 bits); val concatBValid = in Bool ()
    val concatBReady = out Bool (); val concatBData = in SInt (8 bits)
    val concatOutputValid = out Bool (); val concatOutputReady = in Bool ()
    val concatOutputData = out SInt (8 bits)
    val flattenInputValid = in Bool (); val flattenInputReady = out Bool ()
    val flattenInputData = in SInt (8 bits); val flattenOutputValid = out Bool ()
    val flattenOutputReady = in Bool (); val flattenOutputData = out SInt (8 bits)
    val layoutInputValid = in Bool (); val layoutInputReady = out Bool ()
    val layoutInputData = in SInt (8 bits); val layoutOutputValid = out Bool ()
    val layoutOutputReady = in Bool (); val layoutOutputData = out SInt (8 bits)
    val splitInputValid = in Bool (); val splitInputReady = out Bool ()
    val splitInputData = in Bits (8 bits); val splitOutputValid = out Bits (2 bits)
    val splitOutputReady = in Bits (2 bits); val splitOutputData = out Bits (16 bits)
  }
  val elementwise = new Elementwise
  elementwise.io.lhs := io.lhs; elementwise.io.rhs := io.rhs; elementwise.io.mode := io.mode
  io.result := elementwise.io.result
  val concat = new Concat(2, 3)
  concat.io.aValid := io.concatAValid; io.concatAReady := concat.io.aReady
  concat.io.aData := io.concatAData; concat.io.bValid := io.concatBValid
  io.concatBReady := concat.io.bReady; concat.io.bData := io.concatBData
  io.concatOutputValid := concat.io.outputValid
  concat.io.outputReady := io.concatOutputReady; io.concatOutputData := concat.io.outputData
  val flatten = new Flatten
  flatten.io.inputValid := io.flattenInputValid; io.flattenInputReady := flatten.io.inputReady
  flatten.io.inputData := io.flattenInputData; io.flattenOutputValid := flatten.io.outputValid
  flatten.io.outputReady := io.flattenOutputReady; io.flattenOutputData := flatten.io.outputData
  val layout = new LayoutConvert(2, 2, 2, true)
  layout.io.inputValid := io.layoutInputValid; io.layoutInputReady := layout.io.inputReady
  layout.io.inputData := io.layoutInputData; io.layoutOutputValid := layout.io.outputValid
  layout.io.outputReady := io.layoutOutputReady; io.layoutOutputData := layout.io.outputData
  val split = new Split
  split.io.inputValid := io.splitInputValid; io.splitInputReady := split.io.inputReady
  split.io.inputData := io.splitInputData; split.io.outputReady := io.splitOutputReady
  io.splitOutputValid := split.io.outputValid
  for (port <- 0 until 2)
    io.splitOutputData(port * 8 + 7 downto port * 8) := split.io.outputData(port)
}
