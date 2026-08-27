package operators

import chisel3._
import operators.tensor.{Concat, Elementwise, Flatten, LayoutConvert}

/** Elementwise and tensor-layout family used by the component regression. */
class TensorTestTop extends Module {
  val io = IO(new Bundle {
    val lhs = Input(SInt(8.W)); val rhs = Input(SInt(8.W)); val mode = Input(UInt(2.W))
    val result = Output(SInt(32.W))
    val concatAValid = Input(Bool()); val concatAReady = Output(Bool())
    val concatAData = Input(SInt(8.W)); val concatBValid = Input(Bool())
    val concatBReady = Output(Bool()); val concatBData = Input(SInt(8.W))
    val concatOutputValid = Output(Bool()); val concatOutputReady = Input(Bool())
    val concatOutputData = Output(SInt(8.W))
    val flattenInputValid = Input(Bool()); val flattenInputReady = Output(Bool())
    val flattenInputData = Input(SInt(8.W)); val flattenOutputValid = Output(Bool())
    val flattenOutputReady = Input(Bool()); val flattenOutputData = Output(SInt(8.W))
    val layoutInputValid = Input(Bool()); val layoutInputReady = Output(Bool())
    val layoutInputData = Input(SInt(8.W)); val layoutOutputValid = Output(Bool())
    val layoutOutputReady = Input(Bool()); val layoutOutputData = Output(SInt(8.W))
  })
  val elementwise = Module(new Elementwise)
  elementwise.lhs := io.lhs; elementwise.rhs := io.rhs; elementwise.mode := io.mode
  io.result := elementwise.result
  val concat = Module(new Concat(2, 3))
  concat.io.a_valid := io.concatAValid; io.concatAReady := concat.io.a_ready
  concat.io.a_data := io.concatAData; concat.io.b_valid := io.concatBValid
  io.concatBReady := concat.io.b_ready; concat.io.b_data := io.concatBData
  io.concatOutputValid := concat.io.output_valid
  concat.io.output_ready := io.concatOutputReady; io.concatOutputData := concat.io.output_data
  val flatten = Module(new Flatten)
  flatten.input_valid := io.flattenInputValid; io.flattenInputReady := flatten.input_ready
  flatten.input_data := io.flattenInputData; io.flattenOutputValid := flatten.output_valid
  flatten.output_ready := io.flattenOutputReady; io.flattenOutputData := flatten.output_data
  val layout = Module(new LayoutConvert(2, 2, 2, true))
  layout.io.input_valid := io.layoutInputValid; io.layoutInputReady := layout.io.input_ready
  layout.io.input_data := io.layoutInputData; io.layoutOutputValid := layout.io.output_valid
  layout.io.output_ready := io.layoutOutputReady; io.layoutOutputData := layout.io.output_data
}
