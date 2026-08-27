ThisBuild / scalaVersion := "2.13.12"
ThisBuild / organization := "org.openchips"
ThisBuild / version := "0.1.0"

lazy val root = (project in file(".")).settings(
  name := "OpenAccelChisel",
  scalacOptions += "-language:reflectiveCalls",
  libraryDependencies ++= Seq(
    "org.chipsalliance" %% "chisel" % "6.6.0",
    "com.lihaoyi" %% "ujson" % "3.3.1"
  ),
  addCompilerPlugin("org.chipsalliance" % "chisel-plugin" % "6.6.0" cross CrossVersion.full)
)
