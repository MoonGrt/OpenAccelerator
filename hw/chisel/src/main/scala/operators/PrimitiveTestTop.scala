package operators

import chisel3._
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
class PrimitiveTestTop extends RawModule {
  val io = IO(new Bundle {
    val macLhs = Input(SInt(8.W)); val macRhs = Input(SInt(8.W))
    val macAcc = Input(SInt(32.W)); val macResult = Output(SInt(32.W))
    val dotLhs = Input(UInt(32.W)); val dotRhs = Input(UInt(32.W))
    val dotBias = Input(SInt(32.W)); val dotResult = Output(SInt(32.W))
    val int4Lhs = Input(UInt(32.W)); val int4Weights = Input(UInt(16.W))
    val int4Bias = Input(SInt(32.W)); val int4Result = Output(SInt(32.W))
    val mixedLhs = Input(UInt(32.W)); val mixedDenseWeights = Input(UInt(32.W))
    val mixedCompactWeights = Input(UInt(16.W)); val mixedUseInt4 = Input(Bool())
    val mixedBias = Input(SInt(32.W)); val mixedResult = Output(SInt(32.W))
    val sparseLhs = Input(UInt(32.W)); val sparseDenseWeights = Input(UInt(32.W))
    val sparseCompactWeights = Input(UInt(16.W)); val sparseIndices = Input(UInt(4.W))
    val sparseUse2of4 = Input(Bool()); val sparseBias = Input(SInt(32.W))
    val sparsePatternValid = Output(Bool()); val sparseResult = Output(SInt(32.W))
    val lutValue = Input(SInt(8.W)); val lutMode = Input(UInt(2.W))
    val lutResult = Output(SInt(8.W))
    val quantValue = Input(SInt(32.W)); val quantShift = Input(UInt(6.W))
    val quantRoundNearest = Input(Bool()); val quantUnsignedOutput = Input(Bool())
    val quantResult = Output(UInt(8.W))
    val channelQuantValue = Input(SInt(32.W))
    val channelQuantMultiplier = Input(SInt(32.W))
    val channelQuantShift = Input(UInt(6.W))
    val channelQuantResult = Output(SInt(8.W))
    val activationValue = Input(SInt(8.W)); val activationMode = Input(UInt(3.W))
    val activationParam = Input(UInt(8.W)); val activationResult = Output(SInt(8.W))
  })

  val mac = Module(new Mac)
  mac.lhs := io.macLhs; mac.rhs := io.macRhs; mac.acc := io.macAcc
  io.macResult := mac.result
  val dot = Module(new DotProduct(elements = 4))
  for (index <- 0 until 4) {
    dot.lhs(index) := io.dotLhs(index * 8 + 7, index * 8).asSInt
    dot.rhs(index) := io.dotRhs(index * 8 + 7, index * 8).asSInt
  }
  dot.bias := io.dotBias; io.dotResult := dot.result
  val int4Dot = Module(new Int4DotProduct(elements = 4))
  for (index <- 0 until 4) {
    int4Dot.lhs(index) := io.int4Lhs(index * 8 + 7, index * 8).asSInt
    int4Dot.weights(index) := io.int4Weights(index * 4 + 3, index * 4).asSInt
  }
  int4Dot.bias := io.int4Bias; io.int4Result := int4Dot.result
  val mixedDot = Module(new MixedPrecisionDotProduct(elements = 4))
  for (index <- 0 until 4) {
    mixedDot.lhs(index) := io.mixedLhs(index * 8 + 7, index * 8).asSInt
    mixedDot.denseWeights(index) := io.mixedDenseWeights(index * 8 + 7, index * 8).asSInt
    mixedDot.compactWeights(index) := io.mixedCompactWeights(index * 4 + 3, index * 4).asSInt
  }
  mixedDot.useInt4 := io.mixedUseInt4
  mixedDot.bias := io.mixedBias; io.mixedResult := mixedDot.result
  val sparseDot = Module(new Sparse2of4DotProduct())
  for (index <- 0 until 4) {
    sparseDot.lhs(index) := io.sparseLhs(index * 8 + 7, index * 8).asSInt
    sparseDot.denseWeights(index) := io.sparseDenseWeights(index * 8 + 7, index * 8).asSInt
  }
  for (index <- 0 until 2) {
    sparseDot.sparseWeights(index) :=
      io.sparseCompactWeights(index * 8 + 7, index * 8).asSInt
    sparseDot.sparseIndices(index) := io.sparseIndices(index * 2 + 1, index * 2)
  }
  sparseDot.useSparse := io.sparseUse2of4; sparseDot.bias := io.sparseBias
  io.sparsePatternValid := sparseDot.patternValid; io.sparseResult := sparseDot.result
  val lut = Module(new ActivationLut())
  lut.value := io.lutValue; lut.mode := io.lutMode; io.lutResult := lut.result
  val quant = Module(new Requantize)
  quant.value := io.quantValue; quant.shift := io.quantShift
  quant.round_nearest := io.quantRoundNearest
  quant.unsigned_output := io.quantUnsignedOutput; io.quantResult := quant.result
  val channelQuant = Module(new PerChannelRequantize)
  channelQuant.value := io.channelQuantValue
  channelQuant.multiplier := io.channelQuantMultiplier
  channelQuant.shift := io.channelQuantShift
  io.channelQuantResult := channelQuant.result
  val activation = Module(new Activation)
  activation.value := io.activationValue; activation.mode := io.activationMode
  activation.activation_param := io.activationParam
  io.activationResult := activation.result
}
