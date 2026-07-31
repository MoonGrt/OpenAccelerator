ThisBuild / scalaVersion := "2.13.14"
ThisBuild / organization := "org.openchips"
ThisBuild / version := "0.1.0"

lazy val root = (project in file(".")).settings(
  name := "OpenAccelChisel",
  libraryDependencies += "org.chipsalliance" %% "chisel" % "6.6.0",
  addCompilerPlugin("org.chipsalliance" % "chisel-plugin" % "6.6.0" cross CrossVersion.full)
)
