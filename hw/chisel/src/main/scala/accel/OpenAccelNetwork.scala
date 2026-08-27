package accel

import compute.array.MatMulEngine
import java.nio.file.{Files, Paths}

/** Chisel backend entry point for the schema-v2 DAG executor.
  *
  * The descriptor is elaborated from neutral IR inside this backend and
  * combined with the backend-local synthesizable execution core.  No source
  * or generated RTL from another backend is read.
  */
object OpenAccelNetworkElaborate {
  def main(args: Array[String]): Unit = {
    require(args.length >= 6,
      "usage: OpenAccelNetworkElaborate target-dir network-ir.json backend-root array-m array-n array-max-k")
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val root = Paths.get(args(2)).toAbsolutePath
    NetworkDescriptor.emit(
      Paths.get(args(1)).toAbsolutePath,
      root.resolve("vsrc/accel/OpenAccelNetwork.sv"),
      target.resolve("OpenAccelNetwork.sv"))
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new MatMulEngine(args(3).toInt, args(4).toInt, args(5).toInt),
      Array("--target-dir", target.toString),
      Array("--disable-all-randomization")
    )
  }
}
