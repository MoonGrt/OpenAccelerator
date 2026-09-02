ThisBuild / scalaVersion := "2.13.12"
ThisBuild / organization := "org.openchips"
ThisBuild / version := "0.1.0"

val spinalSettings = Seq(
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

lazy val root = (project in file(".")).settings(
  name := "OpenAccelSpinal"
).settings(spinalSettings)

lazy val network = (project in file(".sbt-network")).settings(
  name := "OpenAccelSpinalNetwork",
  Compile / unmanagedSources := Seq(
    baseDirectory.value.getParentFile / "src/main/scala/accel/CnnStructureGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/CnnStructure.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/CnnMappedNetwork.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/CnnNodeEngine.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/ExecutionCounter.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/NetworkInterface.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/NetworkIr.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/NetworkOpcode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/NetworkDispatcher.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/NetworkState.scala",
    baseDirectory.value.getParentFile / "src/main/scala/accel/OpenAccelNetwork.scala",
    baseDirectory.value.getParentFile / "src/main/scala/compute/array/MatMulEngine.scala",
    baseDirectory.value.getParentFile / "src/main/scala/compute/array/SystolicArray.scala",
    baseDirectory.value.getParentFile / "src/main/scala/compute/primitive/PerChannelRequantize.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/ParameterStore.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/MatrixAddressGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/TensorArena.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/TensorCoordinateDecoder.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/SpatialWindowAddressGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/ReductionAddressGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/TensorTransformAddressGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/memory/local/BroadcastAddressGenerator.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/activation/ActivationNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/cnn/ConvNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/cnn/DepthwiseChannelEngine.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/cnn/LinearNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/cnn/PoolNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/matrix/MatMulNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/normalization/NormalizationNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/normalization/SoftmaxNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/reduction/ArgMax.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/reduction/ReductionNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/tensor/TensorNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/transformer/EmbeddingNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/transformer/GatherNode.scala",
    baseDirectory.value.getParentFile / "src/main/scala/operators/transformer/RotaryNode.scala"
  ),
  target := baseDirectory.value.getParentFile / "target/network"
).settings(spinalSettings)
