package accel

import compute.array.MatMulEngine
import java.nio.file.{Files, Paths}
import spinal.core._

/** SpinalHDL backend entry point for the schema-v2 DAG executor.
  * Descriptor elaboration and the execution core are backend-local.
  */
object OpenAccelNetworkGen {
  def main(args: Array[String]): Unit = {
    require(args.length >= 6,
      "usage: OpenAccelNetworkGen target-dir network-ir.json backend-root array-m array-n array-max-k")
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val root = Paths.get(args(2)).toAbsolutePath
    NetworkDescriptor.emit(
      Paths.get(args(1)).toAbsolutePath,
      root.resolve("vsrc/accel/OpenAccelNetwork.sv"),
      target.resolve("OpenAccelNetwork.sv"))
    SpinalConfig(
      targetDirectory = target.toString,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(new MatMulEngine(args(3).toInt, args(4).toInt, args(5).toInt))
  }
}
