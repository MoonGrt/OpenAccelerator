package accel

import chisel3._
import chisel3.util._
import chisel3.util.experimental.forceName
import compute.primitive.PerChannelRequantize
import operators.activation.ActivationNode
import operators.cnn.{ConvNode, DepthwiseChannelEngine, LinearNode, PoolNode}
import operators.normalization.NormalizationNode
import operators.reduction.ReductionNode
import operators.tensor.TensorNode

/** Static configuration for one node accepted by a mapped CNN engine. */
private[accel] final case class CnnNodeConfig(
    descriptor: NodeDescriptor,
    mapped: CnnMappedNode,
    input0: TensorDescriptor,
    input1: Option[TensorDescriptor],
    output: TensorDescriptor
)

private[accel] object CnnNodeConfig {
  def apply(ir: NetworkIr, mapped: CnnMappedNode): CnnNodeConfig = {
    val descriptor = ir.nodes(mapped.index)
    CnnNodeConfig(
      descriptor,
      mapped,
      ir.tensors(descriptor.input0),
      Option.when(descriptor.input1 >= 0)(ir.tensors(descriptor.input1)),
      ir.tensors(descriptor.output)
    )
  }
}

/** Native iterative executor for one structural node or one shared operator family.
  *
  * Tensor traversal is local to this engine. The parent scheduler supplies asynchronous activation
  * and parameter reads and accepts one write per cycle, so independent structural engines can run
  * concurrently without a global `nodeIndex` opcode loop.
  */
private[accel] final class CnnNodeEngine(
    configs: Vector[CnnNodeConfig],
    family: String,
    componentInstance: String,
    ir: NetworkIr,
    convMacLanes: Int,
    depthwiseChannelLanes: Int
) extends Module {
  require(configs.nonEmpty)
  require(configs.forall(_.mapped.family == family))
  require(Set(1, 2, 4, 8).contains(convMacLanes))
  require(Set(1, 2, 4, 8).contains(depthwiseChannelLanes))
  private val linearWeightWidth =
    if (
      family == "linear" &&
      configs.forall(config =>
        ir.parameterEncodingAt(config.descriptor.weight) == ParameterEncoding.Int4
      )
    ) 4
    else 8

  private val selectionWidth = math.max(1, log2Ceil(configs.size))
  val io = IO(new Bundle {
    val start = Input(Bool())
    val selection = Input(UInt(selectionWidth.W))
    val busy = Output(Bool())
    val done = Output(Bool())

    val activationAddress0 = Output(UInt(32.W))
    val activationData0 = Input(SInt(32.W))
    val activationAddress1 = Output(UInt(32.W))
    val activationData1 = Input(SInt(32.W))
    val weightAddress = Output(UInt(32.W))
    val weightData = Input(SInt(32.W))
    val convActivationAddress = Output(Vec(convMacLanes, UInt(32.W)))
    val convActivationData = Input(Vec(convMacLanes, SInt(32.W)))
    val convWeightAddress = Output(Vec(convMacLanes, UInt(32.W)))
    val convWeightData = Input(Vec(convMacLanes, SInt(32.W)))
    val depthwiseActivationAddress =
      Output(Vec(depthwiseChannelLanes, Vec(convMacLanes, UInt(32.W))))
    val depthwiseActivationData =
      Input(Vec(depthwiseChannelLanes, Vec(convMacLanes, SInt(32.W))))
    val depthwiseWeightAddress =
      Output(Vec(depthwiseChannelLanes, Vec(convMacLanes, UInt(32.W))))
    val depthwiseWeightData =
      Input(Vec(depthwiseChannelLanes, Vec(convMacLanes, SInt(32.W))))
    val depthwiseBiasAddress = Output(Vec(depthwiseChannelLanes, UInt(32.W)))
    val depthwiseBiasData = Input(Vec(depthwiseChannelLanes, SInt(32.W)))
    val biasAddress = Output(UInt(32.W))
    val biasData = Input(SInt(32.W))
    val shiftAddress = Output(UInt(32.W))
    val shiftData = Input(UInt(6.W))
    val requantMultiplierAddress = Output(UInt(32.W))
    val requantMultiplierData = Input(SInt(32.W))
    val requantShiftAddress = Output(UInt(32.W))
    val requantShiftData = Input(UInt(6.W))
    val gammaAddress = Output(UInt(32.W))
    val gammaData = Input(SInt(32.W))
    val betaAddress = Output(UInt(32.W))
    val betaData = Input(SInt(32.W))

    val writeValid = Output(Bool())
    val writeReady = Input(Bool())
    val writeAddress = Output(UInt(32.W))
    val writeData = Output(SInt(32.W))
  })

  private def ints(values: Seq[Int]) = VecInit(values.map(_.S(32.W)))
  private def bools(values: Seq[Boolean]) = VecInit(values.map(_.B))
  private def select(values: Seq[Int], index: UInt): SInt =
    if (values.size == 1) values.head.S(32.W) else ints(values)(index)
  private def selectBool(values: Seq[Boolean], index: UInt): Bool =
    if (values.size == 1) values.head.B else bools(values)(index)
  private def shape(tensor: TensorDescriptor, axis: Int): Int = tensor.dimensions(axis)
  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0.S, -value, value)
    Mux(value < 0.S, -((magnitude + divisor / 2.S) / divisor), (magnitude + divisor / 2.S) / divisor)
  }
  private def saturate8(value: SInt): SInt =
    Mux(value > 127.S, 127.S(32.W), Mux(value < -128.S, -128.S(32.W), value(31, 0).asSInt))
  private def isqrt(value: UInt): UInt = {
    var root = 0.U(32.W)
    for (bit <- 31 to 0 by -1) {
      val trial = root | (1.U(32.W) << bit)
      root = Mux(trial * trial <= value, trial, root)
    }
    root
  }

  private object EngineState extends ChiselEnum {
    val Idle, Mac, DepthwiseMac, DepthwiseWrite, Copy, Pool, Reduce, NormalizeSum,
      NormalizeVariance, NormalizeOutput, View = Value
  }
  import EngineState._

  private val state = RegInit(Idle)
  val activeSelection = RegInit(0.U(selectionWidth.W))
  val selected = Mux(state === Idle, io.selection, activeSelection)
  val outputIndex = RegInit(0.U(32.W))
  val innerIndex = RegInit(0.U(32.W))
  val accumulator = RegInit(0.S(64.W))
  val rowSum = RegInit(0.S(64.W))
  val rowMean = RegInit(0.S(64.W))
  val variance = RegInit(0.S(64.W))
  val denominator = RegInit(1.U(32.W))
  val done = RegInit(false.B)
  val depthwiseChannelBase = RegInit(0.U(32.W))
  val depthwiseWriteLane = RegInit(0.U(math.max(1, log2Ceil(depthwiseChannelLanes)).W))

  val opcode = select(configs.map(_.mapped.executionOpcode), selected)
  val fusedActivation = select(configs.map(_.mapped.fusedActivation), selected)
  val fusedParameter = select(configs.map(_.mapped.fusedParameter), selected)
  val input0Base = select(configs.map(_.mapped.inputBases.head), selected).asUInt
  val input1Base = select(configs.map(_.mapped.inputBases.lift(1).getOrElse(0)), selected).asUInt
  val outputBase = select(configs.map(_.mapped.outputBase), selected).asUInt
  val input0Elements = select(configs.map(_.input0.elements), selected).asUInt
  val input1Elements = select(configs.map(_.input1.map(_.elements).getOrElse(0)), selected).asUInt
  val outputElements = select(configs.map(_.output.elements), selected).asUInt
  val inputRank = select(configs.map(_.input0.rank), selected).asUInt
  val outputRank = select(configs.map(_.output.rank), selected).asUInt
  val inputD0 = select(configs.map(config => shape(config.input0, 0)), selected).asUInt
  val inputD1 = select(configs.map(config => shape(config.input0, 1)), selected).asUInt
  val inputD2 = select(configs.map(config => shape(config.input0, 2)), selected).asUInt
  val inputD3 = select(configs.map(config => shape(config.input0, 3)), selected).asUInt
  val outputD0 = select(configs.map(config => shape(config.output, 0)), selected).asUInt
  val outputD1 = select(configs.map(config => shape(config.output, 1)), selected).asUInt
  val outputD2 = select(configs.map(config => shape(config.output, 2)), selected).asUInt
  val outputD3 = select(configs.map(config => shape(config.output, 3)), selected).asUInt
  val kernelH = select(configs.map(_.descriptor.kernelH), selected).asUInt
  val kernelW = select(configs.map(_.descriptor.kernelW), selected).asUInt
  val strideH = select(configs.map(_.descriptor.strideH), selected).asUInt
  val strideW = select(configs.map(_.descriptor.strideW), selected).asUInt
  val dilationH = select(configs.map(_.descriptor.dilationH), selected).asUInt
  val dilationW = select(configs.map(_.descriptor.dilationW), selected).asUInt
  val paddingH = select(configs.map(_.descriptor.paddingH), selected)
  val paddingW = select(configs.map(_.descriptor.paddingW), selected)
  val groups = select(configs.map(_.descriptor.groups), selected).asUInt
  val activationParameter = select(configs.map(_.descriptor.parameter), selected)
  val weightBase = select(configs.map(_.descriptor.weight), selected)
  val biasBase = select(configs.map(_.descriptor.bias), selected)
  val gammaBase = select(configs.map(_.descriptor.gamma), selected)
  val betaBase = select(configs.map(_.descriptor.beta), selected)
  val multiplierBase = select(configs.map(_.descriptor.multiplier), selected)
  val parameterValueBase = select(configs.map(_.descriptor.value), selected)
  val normalizationShiftBase = select(configs.map(_.descriptor.shift), selected)
  val requantScalarShiftBase = select(configs.map(_.descriptor.requantShift), selected)
  val requantMultiplierBase = select(configs.map(_.descriptor.requantChannelMultiplier), selected)
  val requantChannelShiftBase = select(configs.map(_.descriptor.requantChannelShift), selected)
  val requantChannelCount = select(configs.map(_.descriptor.requantChannelCount), selected).asUInt
  val requantChannelInner = select(configs.map(_.descriptor.requantChannelInner), selected).asUInt
  val outputInt32 = selectBool(configs.map(_.output.int32), selected)

  val linear = opcode === NetworkOpcode.Linear.S
  val depthwise = opcode === NetworkOpcode.Depthwise.S
  val iterativeConvolution = opcode === NetworkOpcode.Conv.S || opcode === NetworkOpcode.Pointwise.S
  val convolution = iterativeConvolution || depthwise
  val maxPool = opcode === NetworkOpcode.MaxPool.S
  val avgPool = opcode === NetworkOpcode.AvgPool.S
  val reduction = opcode === NetworkOpcode.Gap.S || opcode === NetworkOpcode.Mean.S ||
    opcode === NetworkOpcode.ReduceSum.S || opcode === NetworkOpcode.ReduceMax.S
  val layerNormalization = opcode === NetworkOpcode.LayerNorm.S || opcode === NetworkOpcode.AffineLayerNorm.S
  val rmsNormalization = opcode === NetworkOpcode.RMSNorm.S
  val rowNormalization = layerNormalization || rmsNormalization
  val batchNormalization = opcode === NetworkOpcode.BatchNorm.S
  val view = opcode === NetworkOpcode.Identity.S || opcode === NetworkOpcode.Flatten.S ||
    opcode === NetworkOpcode.Reshape.S

  val axis = select(configs.map(_.descriptor.axis), selected).asUInt
  val axisIndex = axis(1, 0)
  val permutation = Vector.tabulate(4)(index => select(configs.map(_.descriptor.permutation(index)), selected).asUInt)
  val starts = Vector.tabulate(4)(index => select(configs.map(_.descriptor.starts(index)), selected).asUInt)
  val steps = Vector.tabulate(4)(index => select(configs.map(_.descriptor.steps(index)), selected).asUInt)
  val padding = Vector.tabulate(4)(index => select(configs.map(_.descriptor.padding(index)), selected))
  val padConstant = select(configs.map(_.descriptor.constant), selected)
  val scaleH = select(configs.map(_.descriptor.scaleH), selected).asUInt
  val scaleW = select(configs.map(_.descriptor.scaleW), selected).asUInt

  private def decodeCoordinates(index: UInt, rank: UInt, d1: UInt, d2: UInt, d3: UInt): Vec[UInt] = {
    val coordinates = Wire(Vec(4, UInt(32.W)))
    coordinates.foreach(_ := 0.U)
    switch(rank) {
      is(1.U)(coordinates(0) := index)
      is(2.U) {
        coordinates(0) := index / d1
        coordinates(1) := index % d1
      }
      is(3.U) {
        coordinates(0) := index / (d1 * d2)
        coordinates(1) := (index / d2) % d1
        coordinates(2) := index % d2
      }
      is(4.U) {
        coordinates(0) := index / (d1 * d2 * d3)
        coordinates(1) := (index / (d2 * d3)) % d1
        coordinates(2) := (index / d3) % d2
        coordinates(3) := index % d3
      }
    }
    coordinates
  }
  private def flattenInput(coordinates: Vec[UInt]): UInt = MuxLookup(inputRank, coordinates(0))(
    Seq(
      2.U -> (coordinates(0) * inputD1 + coordinates(1)),
      3.U -> ((coordinates(0) * inputD1 + coordinates(1)) * inputD2 + coordinates(2)),
      4.U -> (((coordinates(0) * inputD1 + coordinates(1)) * inputD2 + coordinates(2)) * inputD3 + coordinates(3))
    )
  )
  val outputCoordinates = decodeCoordinates(outputIndex, outputRank, outputD1, outputD2, outputD3)

  val outputChannel = outputIndex / (outputD1 * outputD2)
  val outputRow = (outputIndex / outputD2) % outputD1
  val outputColumn = outputIndex % outputD2
  val groupInputs = inputD0 / groups
  val groupOutputs = outputD0 / groups
  val convolutionLimit = groupInputs * kernelH * kernelW
  val localChannel = innerIndex / (kernelH * kernelW)
  val kernelRow = (innerIndex / kernelW) % kernelH
  val kernelColumn = innerIndex % kernelW
  val inputChannel = (outputChannel / groupOutputs) * groupInputs + localChannel
  val sourceRow = (outputRow * strideH + kernelRow * dilationH).zext - paddingH
  val sourceColumn = (outputColumn * strideW + kernelColumn * dilationW).zext - paddingW
  val sourceInBounds =
    sourceRow >= 0.S && sourceRow < inputD1.zext && sourceColumn >= 0.S && sourceColumn < inputD2.zext
  val convolutionAddress =
    input0Base + inputChannel * inputD1 * inputD2 + sourceRow.asUInt * inputD2 + sourceColumn.asUInt

  // Convolution consumes consecutive reduction taps in parallel. Each lane
  // owns an activation and parameter read port, while padding or a short tail
  // disables only that lane and leaves the other products active.
  val convLaneIndex = VecInit((0 until convMacLanes).map(lane => innerIndex + lane.U))
  val convLaneValid = Wire(Vec(convMacLanes, Bool()))
  for (lane <- 0 until convMacLanes) {
    val laneIndex = convLaneIndex(lane)
    val laneLocalChannel = laneIndex / (kernelH * kernelW)
    val laneKernelRow = (laneIndex / kernelW) % kernelH
    val laneKernelColumn = laneIndex % kernelW
    val laneInputChannel = (outputChannel / groupOutputs) * groupInputs + laneLocalChannel
    val laneSourceRow = (outputRow * strideH + laneKernelRow * dilationH).zext - paddingH
    val laneSourceColumn = (outputColumn * strideW + laneKernelColumn * dilationW).zext - paddingW
    val laneInBounds = laneSourceRow >= 0.S && laneSourceRow < inputD1.zext &&
      laneSourceColumn >= 0.S && laneSourceColumn < inputD2.zext
    convLaneValid(lane) := laneIndex < convolutionLimit && laneInBounds
    io.convActivationAddress(lane) := Mux(
      convLaneValid(lane),
      input0Base + laneInputChannel * inputD1 * inputD2 + laneSourceRow.asUInt * inputD2 + laneSourceColumn.asUInt,
      input0Base
    )
    io.convWeightAddress(lane) := Mux(
      laneIndex < convolutionLimit,
      weightBase.asUInt + outputChannel * convolutionLimit + laneIndex,
      0.U
    )
  }

  val depthwiseSpatialElements = outputD1 * outputD2
  val depthwiseOutputRow = outputIndex / outputD2
  val depthwiseOutputColumn = outputIndex % outputD2
  val depthwiseTapValid = Wire(Vec(depthwiseChannelLanes, Vec(convMacLanes, Bool())))
  val depthwiseSourceValid = Wire(Vec(depthwiseChannelLanes, Vec(convMacLanes, Bool())))
  for (channelLane <- 0 until depthwiseChannelLanes) {
    val channel = depthwiseChannelBase + channelLane.U
    val channelValid = channel < outputD0
    io.depthwiseBiasAddress(channelLane) := Mux(
      channelValid && biasBase >= 0.S,
      biasBase.asUInt + channel,
      0.U
    )
    for (tapLane <- 0 until convMacLanes) {
      val tap = innerIndex + tapLane.U
      val tapKernelRow = (tap / kernelW) % kernelH
      val tapKernelColumn = tap % kernelW
      val tapSourceRow =
        (depthwiseOutputRow * strideH + tapKernelRow * dilationH).zext - paddingH
      val tapSourceColumn =
        (depthwiseOutputColumn * strideW + tapKernelColumn * dilationW).zext - paddingW
      val tapInBounds = tapSourceRow >= 0.S && tapSourceRow < inputD1.zext &&
        tapSourceColumn >= 0.S && tapSourceColumn < inputD2.zext
      depthwiseTapValid(channelLane)(tapLane) := channelValid && tap < convolutionLimit
      depthwiseSourceValid(channelLane)(tapLane) :=
        depthwiseTapValid(channelLane)(tapLane) && tapInBounds
      io.depthwiseActivationAddress(channelLane)(tapLane) := Mux(
        depthwiseSourceValid(channelLane)(tapLane),
        input0Base + channel * inputD1 * inputD2 +
          tapSourceRow.asUInt * inputD2 + tapSourceColumn.asUInt,
        input0Base
      )
      io.depthwiseWeightAddress(channelLane)(tapLane) := Mux(
        depthwiseTapValid(channelLane)(tapLane),
        weightBase.asUInt + channel * convolutionLimit + tap,
        0.U
      )
    }
  }

  val poolLimit = kernelH * kernelW
  val poolRow = (outputRow * strideH + innerIndex / kernelW).zext - paddingH
  val poolColumn = (outputColumn * strideW + innerIndex % kernelW).zext - paddingW
  val poolInBounds =
    poolRow >= 0.S && poolRow < inputD1.zext && poolColumn >= 0.S && poolColumn < inputD2.zext
  val poolAddress =
    input0Base + outputChannel * inputD1 * inputD2 + poolRow.asUInt * inputD2 + poolColumn.asUInt

  val axisDimension = MuxLookup(axisIndex, inputD3)(Seq(0.U -> inputD0, 1.U -> inputD1, 2.U -> inputD2))
  val reductionLimit = Mux(opcode === NetworkOpcode.Gap.S, inputD1 * inputD2, axisDimension)
  val reductionCoordinates = Wire(Vec(4, UInt(32.W)))
  reductionCoordinates.foreach(_ := 0.U)
  for (index <- 0 until 4) {
    when(index.U < axisIndex)(reductionCoordinates(index) := outputCoordinates(index))
      .elsewhen(index.U === axisIndex)(reductionCoordinates(index) := innerIndex)
      .otherwise {
        if (index > 0) reductionCoordinates(index) := outputCoordinates(index - 1)
      }
  }
  val reductionAddress = Mux(
    opcode === NetworkOpcode.Gap.S,
    input0Base + outputIndex * reductionLimit + innerIndex,
    input0Base + flattenInput(reductionCoordinates)
  )

  val copyCoordinates = Wire(Vec(4, UInt(32.W)))
  copyCoordinates := outputCoordinates
  when(opcode === NetworkOpcode.Permute.S) {
    copyCoordinates.foreach(_ := 0.U)
    for (index <- 0 until 4) when(index.U < outputRank) {
      switch(permutation(index)) {
        is(0.U)(copyCoordinates(0) := outputCoordinates(index))
        is(1.U)(copyCoordinates(1) := outputCoordinates(index))
        is(2.U)(copyCoordinates(2) := outputCoordinates(index))
        is(3.U)(copyCoordinates(3) := outputCoordinates(index))
      }
    }
  }.elsewhen(opcode === NetworkOpcode.Slice.S) {
    for (index <- 0 until 4)
      copyCoordinates(index) := starts(index) + outputCoordinates(index) * steps(index)
  }.elsewhen(opcode === NetworkOpcode.Resize.S) {
    copyCoordinates(1) := outputCoordinates(1) / scaleH
    copyCoordinates(2) := outputCoordinates(2) / scaleW
  }
  val padRow = outputCoordinates(1).zext - padding(0)
  val padColumn = outputCoordinates(2).zext - padding(2)
  val padValid = padRow >= 0.S && padRow < inputD1.zext && padColumn >= 0.S && padColumn < inputD2.zext
  val padAddress = input0Base + outputCoordinates(0) * inputD1 * inputD2 + padRow.asUInt * inputD2 + padColumn.asUInt
  val concatFirst = outputCoordinates(axisIndex) < axisDimension
  val concatCoordinates = Wire(Vec(4, UInt(32.W)))
  concatCoordinates := outputCoordinates
  concatCoordinates(axisIndex) := Mux(
    concatFirst,
    outputCoordinates(axisIndex),
    outputCoordinates(axisIndex) - axisDimension
  )
  val copyAddress = Mux(
    opcode === NetworkOpcode.Permute.S || opcode === NetworkOpcode.Slice.S || opcode === NetworkOpcode.Resize.S,
    input0Base + flattenInput(copyCoordinates),
    Mux(opcode === NetworkOpcode.Pad2D.S, padAddress, input0Base + outputIndex)
  )
  val lastDim = MuxLookup(inputRank, inputD0)(Seq(2.U -> inputD1, 3.U -> inputD2, 4.U -> inputD3))
  val normalizationRowBase = (outputIndex / lastDim) * lastDim
  val batchNormChannel = outputIndex / (outputD1 * outputD2)
  val sequentialRequantChannel = Mux(
    requantChannelCount > 0.U,
    (outputIndex / requantChannelInner) % requantChannelCount,
    0.U
  )
  val depthwiseWriteChannel = depthwiseChannelBase + depthwiseWriteLane
  val requantChannel = Mux(state === DepthwiseWrite, depthwiseWriteChannel, sequentialRequantChannel)
  val innerLimit = Mux(linear, input0Elements, Mux(convolution, convolutionLimit, Mux(maxPool || avgPool, poolLimit, reductionLimit)))

  io.activationAddress0 := input0Base + outputIndex
  io.activationAddress1 := input1Base + outputIndex
  io.weightAddress := Mux(weightBase >= 0.S, weightBase.asUInt, 0.U)
  io.biasAddress := Mux(biasBase >= 0.S, biasBase.asUInt, 0.U)
  io.shiftAddress := Mux(normalizationShiftBase >= 0.S, normalizationShiftBase.asUInt, 0.U)
  io.requantMultiplierAddress := Mux(
    requantMultiplierBase >= 0.S,
    requantMultiplierBase.asUInt + requantChannel,
    0.U
  )
  io.requantShiftAddress := Mux(
    requantChannelShiftBase >= 0.S,
    requantChannelShiftBase.asUInt + requantChannel,
    Mux(requantScalarShiftBase >= 0.S, requantScalarShiftBase.asUInt, 0.U)
  )
  io.gammaAddress := Mux(gammaBase >= 0.S, gammaBase.asUInt, 0.U)
  io.betaAddress := Mux(betaBase >= 0.S, betaBase.asUInt, 0.U)
  when(linear) {
    io.activationAddress0 := input0Base + innerIndex
    io.weightAddress := weightBase.asUInt + outputIndex * input0Elements + innerIndex
    io.biasAddress := biasBase.asUInt + outputIndex
  }.elsewhen(convolution) {
    when(sourceInBounds)(io.activationAddress0 := convolutionAddress)
    io.weightAddress := weightBase.asUInt + outputChannel * convolutionLimit + innerIndex
    io.biasAddress := biasBase.asUInt + outputChannel
  }.elsewhen(maxPool || avgPool) {
    when(poolInBounds)(io.activationAddress0 := poolAddress)
  }.elsewhen(reduction) {
    io.activationAddress0 := reductionAddress
  }.elsewhen(opcode === NetworkOpcode.Concat.S) {
    io.activationAddress0 := Mux(concatFirst, input0Base + flattenInput(concatCoordinates), input1Base + flattenInput(concatCoordinates))
  }.elsewhen(rowNormalization) {
    io.activationAddress0 := input0Base + normalizationRowBase + Mux(state === NormalizeOutput, outputIndex % lastDim, innerIndex)
    io.gammaAddress := Mux(gammaBase >= 0.S, gammaBase.asUInt + outputIndex % lastDim, 0.U)
    io.betaAddress := Mux(betaBase >= 0.S, betaBase.asUInt + outputIndex % lastDim, 0.U)
  }.elsewhen(batchNormalization) {
    io.activationAddress0 := input0Base + outputIndex
    io.weightAddress := Mux(multiplierBase >= 0.S, multiplierBase.asUInt + batchNormChannel, 0.U)
    io.biasAddress := Mux(biasBase >= 0.S, biasBase.asUInt + batchNormChannel, 0.U)
    io.shiftAddress := Mux(normalizationShiftBase >= 0.S, normalizationShiftBase.asUInt + batchNormChannel, 0.U)
  }.elsewhen(opcode === NetworkOpcode.ParameterAdd.S) {
    io.weightAddress := Mux(parameterValueBase >= 0.S, parameterValueBase.asUInt + outputIndex, 0.U)
  }.otherwise {
    io.activationAddress0 := copyAddress
  }

  val activation = if (family == "activation") {
    val node = Module(new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu))
    forceName(node, componentInstance)
    node.io.opcode := opcode.asUInt
    node.io.value := io.activationData0
    node.io.parameter := activationParameter
    Some(node.io.result)
  } else None
  val linearResult = if (family == "linear") {
    val node = Module(new LinearNode(linearWeightWidth))
    forceName(node, componentInstance)
    node.io.activation := io.activationData0
    node.io.weight := io.weightData
    node.io.bias := io.biasData
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0.U
    Some(node.io.next)
  } else None
  val convolutionResult = if (family == "convolution") {
    var partial: SInt = accumulator
    for (lane <- 0 until convMacLanes) {
      val node = Module(new ConvNode)
      forceName(node, if (lane == 0) componentInstance else s"${componentInstance}_lane$lane")
      node.io.sample := io.convActivationData(lane)
      node.io.weight := io.convWeightData(lane)
      node.io.bias := io.biasData
      node.io.accumulator := partial
      node.io.first := innerIndex === 0.U && lane.U === 0.U
      node.io.sampleValid := convLaneValid(lane)
      partial = node.io.next
    }
    Some(partial)
  } else None
  val depthwiseEngine = if (family == "convolution") {
    val node = Module(
      new DepthwiseChannelEngine(
        channelLanes = depthwiseChannelLanes,
        kernelTaps = convMacLanes,
        dataWidth = 8,
        accWidth = 32
      )
    )
    forceName(node, s"${componentInstance}_depthwise_channels")
    node.io.inputValid := state === DepthwiseMac && innerIndex < convolutionLimit
    node.io.outputReady :=
      (state === DepthwiseMac && node.io.outputValid && innerIndex < convolutionLimit) ||
        (state === DepthwiseWrite && node.io.outputValid &&
          io.writeReady &&
          (depthwiseWriteLane === (depthwiseChannelLanes - 1).U ||
            depthwiseWriteChannel === outputD0 - 1.U))
    for (channelLane <- 0 until depthwiseChannelLanes) {
      node.io.laneMask(channelLane) := depthwiseChannelBase + channelLane.U < outputD0
      node.io.biasData(channelLane) := Mux(
        node.io.outputValid,
        node.io.outputData(channelLane),
        io.depthwiseBiasData(channelLane)
      )
      for (tapLane <- 0 until convMacLanes) {
        node.io.inputData(channelLane)(tapLane) := Mux(
          depthwiseSourceValid(channelLane)(tapLane),
          io.depthwiseActivationData(channelLane)(tapLane)(7, 0).asSInt,
          0.S
        )
        node.io.weightData(channelLane)(tapLane) := Mux(
          depthwiseTapValid(channelLane)(tapLane),
          io.depthwiseWeightData(channelLane)(tapLane)(7, 0).asSInt,
          0.S
        )
      }
    }
    Some(node)
  } else None
  val poolResult = if (family == "pooling") {
    val node = Module(new PoolNode)
    forceName(node, componentInstance)
    node.io.opcode := opcode.asUInt
    node.io.sample := Mux(poolInBounds, io.activationData0, Mux(avgPool, 0.S, -128.S))
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0.U
    node.io.divisor := poolLimit.zext.pad(64)
    Some(node.io.next -> node.io.result)
  } else None
  val reductionResult = if (family == "reduction") {
    val node = Module(new ReductionNode)
    forceName(node, componentInstance)
    node.io.opcode := opcode.asUInt
    node.io.sample := io.activationData0
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0.U
    node.io.divisor := reductionLimit.zext.pad(64)
    Some(node.io.next -> node.io.result)
  } else None
  val tensorResult = if (family == "tensor") {
    val node = Module(new TensorNode)
    forceName(node, componentInstance)
    node.io.opcode := opcode.asUInt
    node.io.input0 := io.activationData0
    node.io.input1 := io.activationData1
    node.io.multiplier := select(configs.map(_.descriptor.requantMultiplier), selected)
    node.io.rightShift := select(configs.map(_.descriptor.requantRightShift), selected).asUInt(5, 0)
    node.io.divisor := select(configs.map(_.descriptor.requantDivisor), selected)
    node.io.shift := io.requantShiftData
    node.io.hasShift := requantScalarShiftBase >= 0.S
    Some(node.io.result)
  } else None
  val normalizationResult = if (family == "normalization") {
    val node = Module(new NormalizationNode)
    forceName(node, componentInstance)
    node.io.opcode := opcode.asUInt
    node.io.sample := io.activationData0
    node.io.accumulator := Mux(state === NormalizeSum, rowSum, variance)
    node.io.mean := rowMean
    node.io.denominator := denominator
    node.io.multiplier := io.weightData
    node.io.bias := io.biasData
    node.io.shift := io.shiftData
    node.io.gamma := io.gammaData
    node.io.beta := io.betaData
    Some((node.io.sumNext, node.io.varianceNext, node.io.result))
  } else None

  val macNext = if (family == "linear") linearResult.get
    else if (family == "convolution") convolutionResult.get
    else 0.S(64.W)
  val rawCopyValue = activation.orElse(tensorResult).getOrElse(io.activationData0.pad(64))
  val copyValue = Mux(
    opcode === NetworkOpcode.Pad2D.S && !padValid,
    padConstant.pad(64),
    Mux(opcode === NetworkOpcode.ParameterAdd.S, io.activationData0.pad(64) + io.weightData.pad(64), rawCopyValue)
  )
  val poolNext = poolResult.map(_._1).getOrElse(0.S(64.W))
  val poolValue = poolResult.map(_._2).getOrElse(0.S(64.W))
  val reductionNext = reductionResult.map(_._1).getOrElse(0.S(64.W))
  val reductionValue = reductionResult.map(_._2).getOrElse(0.S(64.W))
  val normalizationSumNext = normalizationResult.map(_._1).getOrElse(0.S(64.W))
  val normalizationVarianceNext = normalizationResult.map(_._2).getOrElse(0.S(64.W))
  val normalizationValue = normalizationResult.map(_._3).getOrElse(0.S(64.W))

  val depthwiseValue = depthwiseEngine
    .map { engine =>
      if (depthwiseChannelLanes == 1) engine.io.outputData.head.pad(64)
      else engine.io.outputData(depthwiseWriteLane).pad(64)
    }
    .getOrElse(0.S(64.W))
  val requantSource = Mux(
    state === Copy,
    copyValue,
    Mux(state === DepthwiseWrite, depthwiseValue, macNext)
  )
  val perChannelRequantize = Module(new PerChannelRequantize(dataWidth = 8, accWidth = 64))
  perChannelRequantize.suggestName("u_per_channel_requantize")
  perChannelRequantize.value := requantSource
  perChannelRequantize.multiplier := io.requantMultiplierData
  perChannelRequantize.shift := io.requantShiftData
  val requantizedValue = Mux(
    requantScalarShiftBase >= 0.S,
    roundDiv(requantSource, (1.S(64.W) << io.requantShiftData).asSInt),
    Mux(
      requantMultiplierBase >= 0.S,
      perChannelRequantize.result.pad(64),
      requantSource
    )
  )
  def outputValue(value: SInt): SInt = Mux(outputInt32, value(31, 0).asSInt, saturate8(value))
  val fusedOutputValue = if (configs.exists(_.mapped.fusedActivation >= 0)) {
    val node = Module(new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu))
    forceName(node, s"${componentInstance}_fused_activation")
    node.io.opcode := fusedActivation.asUInt
    node.io.value := outputValue(requantizedValue)
    node.io.parameter := fusedParameter
    Mux(fusedActivation >= 0.S, saturate8(node.io.result), outputValue(requantizedValue))
  } else outputValue(requantizedValue)
  def finish(): Unit = {
    state := Idle
    outputIndex := 0.U
    innerIndex := 0.U
    accumulator := 0.S
    rowSum := 0.S
    variance := 0.S
    depthwiseChannelBase := 0.U
    depthwiseWriteLane := 0.U
    done := true.B
  }

  io.busy := state =/= Idle
  io.done := done
  io.writeValid := false.B
  io.writeAddress := outputBase + outputIndex
  io.writeData := 0.S

  done := false.B
  switch(state) {
    is(Idle) {
      when(io.start) {
        activeSelection := io.selection
        outputIndex := 0.U
        innerIndex := 0.U
        accumulator := 0.S
        rowSum := 0.S
        rowMean := 0.S
        variance := 0.S
        depthwiseChannelBase := 0.U
        depthwiseWriteLane := 0.U
        when(view)(state := View)
          .elsewhen(depthwise)(state := DepthwiseMac)
          .elsewhen(linear || iterativeConvolution)(state := Mac)
          .elsewhen(maxPool || avgPool)(state := Pool)
          .elsewhen(reduction)(state := Reduce)
          .elsewhen(rmsNormalization)(state := NormalizeVariance)
          .elsewhen(layerNormalization)(state := NormalizeSum)
          .otherwise(state := Copy)
      }
    }
    is(View)(finish())
    is(Mac) {
      val lastMacCycle = Mux(
        iterativeConvolution,
        innerIndex + convMacLanes.U >= innerLimit,
        innerIndex === innerLimit - 1.U
      )
      when(lastMacCycle) {
        io.writeValid := true.B
        io.writeData := fusedOutputValue
        when(io.writeReady) {
          innerIndex := 0.U
          accumulator := 0.S
          when(outputIndex === outputElements - 1.U)(finish())
            .otherwise(outputIndex := outputIndex + 1.U)
        }
      }.otherwise {
        accumulator := macNext
        innerIndex := innerIndex + Mux(iterativeConvolution, convMacLanes.U, 1.U)
      }
    }
    is(DepthwiseMac) {
      depthwiseEngine.foreach { engine =>
        when(engine.io.inputValid && engine.io.inputReady) {
          innerIndex := innerIndex + convMacLanes.U
        }
        when(engine.io.outputValid && innerIndex >= convolutionLimit) {
          depthwiseWriteLane := 0.U
          state := DepthwiseWrite
        }
      }
    }
    is(DepthwiseWrite) {
      depthwiseEngine.foreach { engine =>
        io.writeValid := engine.io.outputValid
        io.writeAddress :=
          outputBase + depthwiseWriteChannel * depthwiseSpatialElements + outputIndex
        io.writeData := fusedOutputValue
        when(engine.io.outputValid && io.writeReady) {
          val lastLane = depthwiseWriteLane === (depthwiseChannelLanes - 1).U ||
            depthwiseWriteChannel === outputD0 - 1.U
          when(lastLane) {
            depthwiseWriteLane := 0.U
            innerIndex := 0.U
            when(depthwiseChannelBase + depthwiseChannelLanes.U >= outputD0) {
              depthwiseChannelBase := 0.U
              when(outputIndex === depthwiseSpatialElements - 1.U)(finish()).otherwise {
                outputIndex := outputIndex + 1.U
                state := DepthwiseMac
              }
            }.otherwise {
              depthwiseChannelBase := depthwiseChannelBase + depthwiseChannelLanes.U
              state := DepthwiseMac
            }
          }.otherwise {
            depthwiseWriteLane := depthwiseWriteLane + 1.U
          }
        }
      }
    }
    is(Copy) {
      io.writeValid := true.B
      val baseValue = Mux(batchNormalization, normalizationValue, copyValue)
      io.writeData := outputValue(Mux(requantMultiplierBase >= 0.S, requantizedValue, baseValue))
      when(io.writeReady) {
        when(outputIndex === outputElements - 1.U)(finish())
          .otherwise(outputIndex := outputIndex + 1.U)
      }
    }
    is(Pool) {
      when(innerIndex === innerLimit - 1.U) {
        io.writeValid := true.B
        io.writeData := outputValue(poolValue)
        when(io.writeReady) {
          innerIndex := 0.U
          accumulator := 0.S
          when(outputIndex === outputElements - 1.U)(finish())
            .otherwise(outputIndex := outputIndex + 1.U)
        }
      }.otherwise {
        accumulator := poolNext
        innerIndex := innerIndex + 1.U
      }
    }
    is(Reduce) {
      when(innerIndex === innerLimit - 1.U) {
        io.writeValid := true.B
        io.writeData := outputValue(reductionValue)
        when(io.writeReady) {
          innerIndex := 0.U
          accumulator := 0.S
          when(outputIndex === outputElements - 1.U)(finish())
            .otherwise(outputIndex := outputIndex + 1.U)
        }
      }.otherwise {
        accumulator := reductionNext
        innerIndex := innerIndex + 1.U
      }
    }
    is(NormalizeSum) {
      when(innerIndex === lastDim - 1.U) {
        rowMean := normalizationSumNext / lastDim.zext
        rowSum := 0.S
        variance := 0.S
        innerIndex := 0.U
        state := NormalizeVariance
      }.otherwise {
        rowSum := normalizationSumNext
        innerIndex := innerIndex + 1.U
      }
    }
    is(NormalizeVariance) {
      when(innerIndex === lastDim - 1.U) {
        val root = isqrt((normalizationVarianceNext / lastDim.zext).asUInt)
        denominator := Mux(root === 0.U, 1.U, root)
        innerIndex := 0.U
        state := NormalizeOutput
      }.otherwise {
        variance := normalizationVarianceNext
        innerIndex := innerIndex + 1.U
      }
    }
    is(NormalizeOutput) {
      io.writeValid := true.B
      io.writeData := outputValue(normalizationValue)
      when(io.writeReady) {
        when(outputIndex === outputElements - 1.U)(finish())
          .elsewhen(outputIndex % lastDim === lastDim - 1.U) {
            outputIndex := outputIndex + 1.U
            innerIndex := 0.U
            rowSum := 0.S
            rowMean := 0.S
            variance := 0.S
            state := Mux(rmsNormalization, NormalizeVariance, NormalizeSum)
          }.otherwise(outputIndex := outputIndex + 1.U)
      }
    }
  }
}
