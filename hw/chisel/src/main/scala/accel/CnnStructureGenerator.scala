package accel

import java.nio.file.{Files, Paths, StandardCopyOption}
import scala.sys.process._
import compute.array.MatMulEngine

/** Chisel-backend elaboration entry for static CNN component graphs.
  *
  * The graph and node engine are owned by this backend. The generated top is
  * structural SystemVerilog so stable node instance names survive CIRCT.
  */
object OpenAccelCnnStructureElaborate {
  def main(args: Array[String]): Unit = {
    require(args.length >= 7,
      "usage: OpenAccelCnnStructureElaborate target-dir network-ir.json backend-root mapping rows cols max-k")
    val target = Paths.get(args(0)).toAbsolutePath
    val ir = Paths.get(args(1)).toAbsolutePath
    val root = Paths.get(args(2)).toAbsolutePath
    val mapping = args(3)
    val rows = args(4).toInt
    val cols = args(5).toInt
    val maxK = args(6).toInt
    require(mapping == "structural" || mapping == "shared")
    val structure = ir.resolveSibling("network_structure.json")
    val declared = ujson.read(Files.readString(structure))("mapping").str
    require(declared == mapping, s"structure mapping $declared does not match $mapping")
    Files.createDirectories(target)
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new MatMulEngine(rows, cols, maxK),
      Array("--target-dir", target.toString),
      Array("--disable-all-randomization")
    )
    val command = Seq(
      "python3", root.resolve("scripts/emit_cnn.py").toString,
      "--ir", ir.toString,
      "--structure", structure.toString,
      "--output", target.resolve("OpenAccelNetwork.sv").toString)
    require(Process(command, root.toFile).! == 0, "CNN structural emitter failed")
    Files.copy(
      root.resolve("vsrc/accel/OpenAccelCnnNode.sv"),
      target.resolve("OpenAccelCnnNode.sv"),
      StandardCopyOption.REPLACE_EXISTING)
  }
}
