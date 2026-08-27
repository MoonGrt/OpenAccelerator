ThisBuild / scalaVersion := "2.13.12"
ThisBuild / organization := "org.openchips"
ThisBuild / version := "0.1.0"

lazy val root = (project in file(".")).settings(
  name := "OpenAccelSpinal",
  scalacOptions += "-language:reflectiveCalls",
  libraryDependencies ++= Seq(
    "com.github.spinalhdl" %% "spinalhdl-core" % "1.12.0",
    "com.github.spinalhdl" %% "spinalhdl-lib" % "1.12.0",
    "com.lihaoyi" %% "ujson" % "3.3.1"
  ),
  addCompilerPlugin(
    "com.github.spinalhdl" %% "spinalhdl-idsl-plugin" % "1.12.0"
  ),
  Compile / run / fork := true
)
