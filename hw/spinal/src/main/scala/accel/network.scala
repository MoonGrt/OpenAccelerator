package accel

import spinal.core._

/** Backend-native shell for a configuration-generated network. */
class OpenAccelNetwork extends Component {
  val io = new Bundle {
    val enable = in Bool()
    val paramValid = in Bool()
    val paramReady = out Bool()
    val paramKind = in UInt(2 bits)
    val paramData = in SInt(32 bits)
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val scoreValid = out Bool()
    val scoreReady = in Bool()
    val scoreIndex = out UInt(16 bits)
    val scoreData = out SInt(32 bits)
    val classValid = out Bool()
    val classReady = in Bool()
    val classData = out UInt(16 bits)
  }
  noIoPrefix()
  io.paramValid.setName("param_valid"); io.paramReady.setName("param_ready")
  io.paramKind.setName("param_kind"); io.paramData.setName("param_data")
  io.inputValid.setName("input_valid"); io.inputReady.setName("input_ready")
  io.inputData.setName("input_data"); io.scoreValid.setName("score_valid")
  io.scoreReady.setName("score_ready"); io.scoreIndex.setName("score_index")
  io.scoreData.setName("score_data"); io.classValid.setName("class_valid")
  io.classReady.setName("class_ready"); io.classData.setName("class_data")

  val network = new LeNet5
  network.io.EN := io.enable
  network.io.kernelValid := io.paramValid && io.paramKind === 0
  network.io.kernelData := io.paramData(7 downto 0)
  network.io.weightValid := io.paramValid && io.paramKind === 1
  network.io.weightData := io.paramData(7 downto 0)
  network.io.biasValid := io.paramValid && io.paramKind === 2
  network.io.biasData := io.paramData
  network.io.shiftValid := io.paramValid && io.paramKind === 3
  network.io.shiftData := io.paramData(5 downto 0).asUInt
  io.paramReady := Mux(io.paramKind === 0, network.io.kernelReady,
    Mux(io.paramKind === 1, network.io.weightReady,
      Mux(io.paramKind === 2, network.io.biasReady, network.io.shiftReady)))
  network.io.inputValid := io.inputValid
  network.io.inputData := io.inputData
  io.inputReady := network.io.inputReady
  io.scoreValid := network.io.scoreValid
  network.io.scoreReady := io.scoreReady
  io.scoreIndex := network.io.scoreIndex.resized
  io.scoreData := network.io.scoreData
  io.classValid := network.io.outputValid
  network.io.outputReady := io.classReady
  io.classData := network.io.outputPayload.resized
}

object OpenAccelNetworkGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "rtl"
    SpinalConfig(targetDirectory = target, oneFilePerComponent = true)
      .generateVerilog(new OpenAccelNetwork)
  }
}
