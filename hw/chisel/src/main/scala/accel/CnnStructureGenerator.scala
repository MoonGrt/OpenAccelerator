package accel

import java.nio.file.{Files, Paths}

/** Chisel entry point for a compiler-validated CNN mapping build.
  *
  * `network_structure.json` is checked here so the requested mapping cannot reuse an incompatible
  * cache entry. The generated hardware is always native Chisel; no SystemVerilog template or RTL
  * from another backend is read.
  */
object OpenAccelCnnStructureElaborate {
  def main(args: Array[String]): Unit = {
    require(
      args.length >= 11,
      "usage: OpenAccelCnnStructureElaborate target-dir network-ir.json backend-root mapping rows cols max-k activation-banks parameter-banks conv-mac-lanes depthwise-channel-lanes"
    )
    val target = Paths.get(args(0)).toAbsolutePath
    val irPath = Paths.get(args(1)).toAbsolutePath
    val mapping = args(3)
    require(mapping == "structural" || mapping == "shared")
    val ir = NetworkIr.load(irPath)
    val structure = CnnStructure.load(irPath.resolveSibling("network_structure.json"), ir)
    require(structure.mapping == mapping, s"structure mapping ${structure.mapping} does not match $mapping")
    Files.createDirectories(target)
    val activationBanks = args(7).toInt
    val parameterBanks = args(8).toInt
    val convMacLanes = args(9).toInt
    val depthwiseChannelLanes = args(10).toInt
    require(structure.convMacLanes == convMacLanes, "structure MAC lanes do not match build")
    require(
      structure.depthwiseChannelLanes == depthwiseChannelLanes,
      "structure depthwise channel lanes do not match build"
    )
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new CnnMappedNetwork(
        ir,
        structure,
        activationBanks,
        parameterBanks,
        convMacLanes,
        depthwiseChannelLanes
      ),
      Array("--target-dir", target.toString),
      Array("--disable-all-randomization")
    )
  }
}
