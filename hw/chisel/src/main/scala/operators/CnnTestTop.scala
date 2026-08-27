package operators

import chisel3._
import operators.cnn._

/** Convolution, pooling and dense family used by the component regression. */
class CnnTestTop extends Module {
  val io = IO(new Bundle {
    val poolA = Input(SInt(8.W)); val poolB = Input(SInt(8.W))
    val poolC = Input(SInt(8.W)); val poolD = Input(SInt(8.W))
    val poolMode = Input(Bool()); val poolResult = Output(SInt(8.W))
    val inputData = Input(UInt(32.W)); val weightData = Input(UInt(32.W))
    val bias = Input(SInt(32.W)); val convResult = Output(SInt(32.W))
    val depthwiseResult = Output(SInt(32.W)); val pointwiseResult = Output(SInt(32.W))
    val fullyConnectedResult = Output(SInt(32.W))
    val gapInputValid = Input(Bool()); val gapInputReady = Output(Bool())
    val gapInputData = Input(SInt(8.W)); val gapOutputValid = Output(Bool())
    val gapOutputReady = Input(Bool()); val gapOutputData = Output(SInt(8.W))
  })
  val pool = Module(new Pool2D)
  pool.a := io.poolA; pool.b := io.poolB; pool.c := io.poolC; pool.d := io.poolD
  pool.mode := io.poolMode; io.poolResult := pool.result
  val standard = Module(new Conv2D(1, 2))
  standard.input_data := io.inputData; standard.weight_data := io.weightData
  standard.bias := io.bias; io.convResult := standard.result
  val depthwise = Module(new DepthwiseConv2D(2))
  depthwise.input_data := io.inputData; depthwise.weight_data := io.weightData
  depthwise.bias := io.bias; io.depthwiseResult := depthwise.result
  val pointwise = Module(new PointwiseConv2D(4))
  pointwise.input_data := io.inputData; pointwise.weight_data := io.weightData
  pointwise.bias := io.bias; io.pointwiseResult := pointwise.result
  val dense = Module(new FullyConnected(4))
  dense.input_data := io.inputData; dense.weight_data := io.weightData
  dense.bias := io.bias; io.fullyConnectedResult := dense.result
  val gap = Module(new GlobalAveragePool(5))
  gap.io.input_valid := io.gapInputValid; io.gapInputReady := gap.io.input_ready
  gap.io.input_data := io.gapInputData; io.gapOutputValid := gap.io.output_valid
  gap.io.output_ready := io.gapOutputReady; io.gapOutputData := gap.io.output_data
}
