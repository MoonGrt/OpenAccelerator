package accel

import java.nio.file.{Files, Paths}
import spinal.core._

/** SpinalHDL entry point for a compiler-validated CNN mapping build.
  *
  * `network_structure.json` is checked here so the requested mapping cannot reuse an incompatible
  * cache entry. The generated hardware is always native SpinalHDL; no SystemVerilog template or RTL
  * from another backend is read.
  */
object OpenAccelCnnStructureGen {
  def main(args: Array[String]): Unit = {
    require(
      args.length >= 7,
      "usage: OpenAccelCnnStructureGen target-dir network-ir.json backend-root mapping rows cols max-k"
    )
    val target = Paths.get(args(0)).toAbsolutePath
    val irPath = Paths.get(args(1)).toAbsolutePath
    val mapping = args(3)
    require(mapping == "structural" || mapping == "shared")
    val structurePath = irPath.resolveSibling("network_structure.json")
    val declared = ujson.read(Files.readString(structurePath))("mapping").str
    require(declared == mapping, s"structure mapping $declared does not match $mapping")
    Files.createDirectories(target)
    SpinalConfig(
      targetDirectory = target.toString,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(new OpenAccelNetwork(NetworkIr.load(irPath)))
  }
}
