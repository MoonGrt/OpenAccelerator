package operators

import spinal.core._
import compute.primitive.{DotProduct, Mac, Requantize}
import operators.activation.{Activation, ActivationLut}

/** Arithmetic and activation family used by the component regression. */
class PrimitiveTestTop extends Component {
  val io = new Bundle {
    val macLhs = in SInt (8 bits); val macRhs = in SInt (8 bits)
    val macAcc = in SInt (32 bits); val macResult = out SInt (32 bits)
    val dotLhs = in Bits (32 bits); val dotRhs = in Bits (32 bits)
    val dotBias = in SInt (32 bits); val dotResult = out SInt (32 bits)
    val lutValue = in SInt (8 bits); val lutMode = in UInt (2 bits)
    val lutResult = out SInt (8 bits)
    val quantValue = in SInt (32 bits); val quantShift = in UInt (6 bits)
    val quantRoundNearest = in Bool (); val quantUnsignedOutput = in Bool ()
    val quantResult = out Bits (8 bits)
    val activationValue = in SInt (8 bits); val activationMode = in UInt (3 bits)
    val activationParam = in UInt (8 bits); val activationResult = out SInt (8 bits)
  }
  val mac = new Mac
  mac.io.lhs := io.macLhs; mac.io.rhs := io.macRhs; mac.io.acc := io.macAcc
  io.macResult := mac.io.result
  val dot = new DotProduct(elementCount = 4)
  for (index <- 0 until 4) {
    dot.io.lhs(index) := io.dotLhs(index * 8 + 7 downto index * 8).asSInt
    dot.io.rhs(index) := io.dotRhs(index * 8 + 7 downto index * 8).asSInt
  }
  dot.io.bias := io.dotBias; io.dotResult := dot.io.result
  val lut = new ActivationLut
  lut.io.value := io.lutValue; lut.io.mode := io.lutMode; io.lutResult := lut.io.result
  val quant = new Requantize
  quant.io.value := io.quantValue; quant.io.shift := io.quantShift
  quant.io.roundNearest := io.quantRoundNearest
  quant.io.unsignedOutput := io.quantUnsignedOutput; io.quantResult := quant.io.result
  val activation = new Activation
  activation.io.value := io.activationValue; activation.io.mode := io.activationMode
  activation.io.activationParam := io.activationParam
  io.activationResult := activation.io.result
}
