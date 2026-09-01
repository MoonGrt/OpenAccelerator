package operators

import spinal.core._
import compute.primitive.{
  DotProduct,
  Int4DotProduct,
  Mac,
  MixedPrecisionDotProduct,
  PerChannelRequantize,
  Requantize,
  Sparse2of4DotProduct
}
import operators.activation.{Activation, ActivationLut}

/** Arithmetic and activation family used by the component regression. */
class PrimitiveTestTop extends Component {
  val io = new Bundle {
    val macLhs = in SInt (8 bits); val macRhs = in SInt (8 bits)
    val macAcc = in SInt (32 bits); val macResult = out SInt (32 bits)
    val dotLhs = in Bits (32 bits); val dotRhs = in Bits (32 bits)
    val dotBias = in SInt (32 bits); val dotResult = out SInt (32 bits)
    val int4Lhs = in Bits (32 bits); val int4Weights = in Bits (16 bits)
    val int4Bias = in SInt (32 bits); val int4Result = out SInt (32 bits)
    val mixedLhs = in Bits (32 bits); val mixedDenseWeights = in Bits (32 bits)
    val mixedCompactWeights = in Bits (16 bits); val mixedUseInt4 = in Bool ()
    val mixedBias = in SInt (32 bits); val mixedResult = out SInt (32 bits)
    val sparseLhs = in Bits (32 bits); val sparseDenseWeights = in Bits (32 bits)
    val sparseCompactWeights = in Bits (16 bits); val sparseIndices = in Bits (4 bits)
    val sparseUse2of4 = in Bool (); val sparseBias = in SInt (32 bits)
    val sparsePatternValid = out Bool (); val sparseResult = out SInt (32 bits)
    val lutValue = in SInt (8 bits); val lutMode = in UInt (2 bits)
    val lutResult = out SInt (8 bits)
    val quantValue = in SInt (32 bits); val quantShift = in UInt (6 bits)
    val quantRoundNearest = in Bool (); val quantUnsignedOutput = in Bool ()
    val quantResult = out Bits (8 bits)
    val channelQuantValue = in SInt (32 bits)
    val channelQuantMultiplier = in SInt (32 bits)
    val channelQuantShift = in UInt (6 bits)
    val channelQuantResult = out SInt (8 bits)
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
  val int4Dot = new Int4DotProduct(elementCount = 4)
  for (index <- 0 until 4) {
    int4Dot.io.lhs(index) := io.int4Lhs(index * 8 + 7 downto index * 8).asSInt
    int4Dot.io.weights(index) := io.int4Weights(index * 4 + 3 downto index * 4).asSInt
  }
  int4Dot.io.bias := io.int4Bias; io.int4Result := int4Dot.io.result
  val mixedDot = new MixedPrecisionDotProduct(elementCount = 4)
  for (index <- 0 until 4) {
    mixedDot.io.lhs(index) := io.mixedLhs(index * 8 + 7 downto index * 8).asSInt
    mixedDot.io.denseWeights(index) :=
      io.mixedDenseWeights(index * 8 + 7 downto index * 8).asSInt
    mixedDot.io.compactWeights(index) :=
      io.mixedCompactWeights(index * 4 + 3 downto index * 4).asSInt
  }
  mixedDot.io.useInt4 := io.mixedUseInt4
  mixedDot.io.bias := io.mixedBias; io.mixedResult := mixedDot.io.result
  val sparseDot = new Sparse2of4DotProduct
  for (index <- 0 until 4) {
    sparseDot.io.lhs(index) := io.sparseLhs(index * 8 + 7 downto index * 8).asSInt
    sparseDot.io.denseWeights(index) :=
      io.sparseDenseWeights(index * 8 + 7 downto index * 8).asSInt
  }
  for (index <- 0 until 2) {
    sparseDot.io.sparseWeights(index) :=
      io.sparseCompactWeights(index * 8 + 7 downto index * 8).asSInt
    sparseDot.io.sparseIndices(index) :=
      io.sparseIndices(index * 2 + 1 downto index * 2).asUInt
  }
  sparseDot.io.useSparse := io.sparseUse2of4; sparseDot.io.bias := io.sparseBias
  io.sparsePatternValid := sparseDot.io.patternValid; io.sparseResult := sparseDot.io.result
  val lut = new ActivationLut
  lut.io.value := io.lutValue; lut.io.mode := io.lutMode; io.lutResult := lut.io.result
  val quant = new Requantize
  quant.io.value := io.quantValue; quant.io.shift := io.quantShift
  quant.io.roundNearest := io.quantRoundNearest
  quant.io.unsignedOutput := io.quantUnsignedOutput; io.quantResult := quant.io.result
  val channelQuant = new PerChannelRequantize
  channelQuant.io.value := io.channelQuantValue
  channelQuant.io.multiplier := io.channelQuantMultiplier
  channelQuant.io.shift := io.channelQuantShift
  io.channelQuantResult := channelQuant.io.result
  val activation = new Activation
  activation.io.value := io.activationValue; activation.io.mode := io.activationMode
  activation.io.activationParam := io.activationParam
  io.activationResult := activation.io.result
}
