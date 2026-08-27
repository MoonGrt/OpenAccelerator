package operators

import chisel3._
import operators.norm.LayerNorm

/** Normalization family used by the component regression. */
class NormalizationTestTop extends Module {
  val io = IO(new Bundle {
    val inputValid = Input(Bool()); val inputReady = Output(Bool())
    val inputData = Input(SInt(8.W)); val outputValid = Output(Bool())
    val outputReady = Input(Bool()); val outputData = Output(SInt(8.W))
  })
  val layerNorm = Module(new LayerNorm(4, 32))
  layerNorm.io.input_valid := io.inputValid; io.inputReady := layerNorm.io.input_ready
  layerNorm.io.input_data := io.inputData; io.outputValid := layerNorm.io.output_valid
  layerNorm.io.output_ready := io.outputReady; io.outputData := layerNorm.io.output_data
}
