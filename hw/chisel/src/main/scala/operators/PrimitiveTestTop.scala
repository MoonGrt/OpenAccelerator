package operators

import chisel3._
import compute.primitive.{DotProduct, Mac, Requantize}
import operators.activation.{Activation, ActivationLut}

/** Arithmetic and activation family used by the component regression. */
class PrimitiveTestTop extends RawModule {
  val io = IO(new Bundle {
    val macLhs = Input(SInt(8.W)); val macRhs = Input(SInt(8.W))
    val macAcc = Input(SInt(32.W)); val macResult = Output(SInt(32.W))
    val dotLhs = Input(UInt(32.W)); val dotRhs = Input(UInt(32.W))
    val dotBias = Input(SInt(32.W)); val dotResult = Output(SInt(32.W))
    val lutValue = Input(SInt(8.W)); val lutMode = Input(UInt(2.W))
    val lutResult = Output(SInt(8.W))
    val quantValue = Input(SInt(32.W)); val quantShift = Input(UInt(6.W))
    val quantRoundNearest = Input(Bool()); val quantUnsignedOutput = Input(Bool())
    val quantResult = Output(UInt(8.W))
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
  val lut = Module(new ActivationLut())
  lut.value := io.lutValue; lut.mode := io.lutMode; io.lutResult := lut.result
  val quant = Module(new Requantize)
  quant.value := io.quantValue; quant.shift := io.quantShift
  quant.round_nearest := io.quantRoundNearest
  quant.unsigned_output := io.quantUnsignedOutput; io.quantResult := quant.result
  val activation = Module(new Activation)
  activation.value := io.activationValue; activation.mode := io.activationMode
  activation.activation_param := io.activationParam
  io.activationResult := activation.result
}
