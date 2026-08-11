package accel

import chisel3._
import chisel3.util._

/** Backend-native shell for a configuration-generated network. */
class OpenAccelNetwork extends RawModule {
  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val enable = IO(Input(Bool()))
  val param_valid = IO(Input(Bool()))
  val param_ready = IO(Output(Bool()))
  val param_kind = IO(Input(UInt(2.W)))
  val param_data = IO(Input(SInt(32.W)))
  val input_valid = IO(Input(Bool()))
  val input_ready = IO(Output(Bool()))
  val input_data = IO(Input(SInt(8.W)))
  val score_valid = IO(Output(Bool()))
  val score_ready = IO(Input(Bool()))
  val score_index = IO(Output(UInt(16.W)))
  val score_data = IO(Output(SInt(32.W)))
  val class_valid = IO(Output(Bool()))
  val class_ready = IO(Input(Bool()))
  val class_data = IO(Output(UInt(16.W)))

  val network = Module(new LeNet5)
  network.clk := clk
  network.reset := reset
  network.EN := enable
  network.kernel_valid := param_valid && param_kind === 0.U
  network.kernel_data := param_data(7, 0).asSInt
  network.weight_valid := param_valid && param_kind === 1.U
  network.weight_data := param_data(7, 0).asSInt
  network.bias_valid := param_valid && param_kind === 2.U
  network.bias_data := param_data
  network.shift_valid := param_valid && param_kind === 3.U
  network.shift_data := param_data(5, 0).asUInt
  param_ready := MuxLookup(param_kind, network.shift_ready)(Seq(
    0.U -> network.kernel_ready,
    1.U -> network.weight_ready,
    2.U -> network.bias_ready,
    3.U -> network.shift_ready))
  network.input_valid := input_valid
  network.input_data := input_data
  input_ready := network.input_ready
  score_valid := network.score_valid
  network.score_ready := score_ready
  score_index := network.score_index
  score_data := network.score_data
  class_valid := network.output_valid
  network.output_ready := class_ready
  class_data := network.output_payload
}

object OpenAccelNetworkElaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/chisel/network"
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new OpenAccelNetwork, Array("--target-dir", target),
      Array("--disable-all-randomization"))
  }
}
