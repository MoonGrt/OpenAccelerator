package accel

import operators.activation.ActivationNode
import operators.cnn.{ConvNode, DepthwiseChannelEngine, LinearNode, PoolNode}
import operators.normalization.NormalizationNode
import operators.reduction.ReductionNode
import operators.tensor.TensorNode
import spinal.core._
import compute.primitive.PerChannelRequantize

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

/** Native iterative executor for one structural node or one shared operator family. */
private[accel] final class CnnNodeEngine(
    configs: Vector[CnnNodeConfig],
    family: String,
    componentInstance: String,
    ir: NetworkIr,
    convMacLanes: Int,
    depthwiseChannelLanes: Int
) extends Component {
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
  private val selectionWidth = math.max(1, log2Up(configs.size))
  val io = new Bundle {
    val start = in Bool ()
    val selection = in UInt (selectionWidth bits)
    val busy = out Bool ()
    val done = out Bool ()
    val activationAddress0 = out UInt (32 bits)
    val activationData0 = in SInt (32 bits)
    val activationAddress1 = out UInt (32 bits)
    val activationData1 = in SInt (32 bits)
    val weightAddress = out UInt (32 bits)
    val weightData = in SInt (32 bits)
    val convActivationAddress = out Vec (UInt(32 bits), convMacLanes)
    val convActivationData = in Vec (SInt(32 bits), convMacLanes)
    val convWeightAddress = out Vec (UInt(32 bits), convMacLanes)
    val convWeightData = in Vec (SInt(32 bits), convMacLanes)
    val depthwiseActivationAddress =
      out Vec (Vec(UInt(32 bits), convMacLanes), depthwiseChannelLanes)
    val depthwiseActivationData =
      in Vec (Vec(SInt(32 bits), convMacLanes), depthwiseChannelLanes)
    val depthwiseWeightAddress =
      out Vec (Vec(UInt(32 bits), convMacLanes), depthwiseChannelLanes)
    val depthwiseWeightData =
      in Vec (Vec(SInt(32 bits), convMacLanes), depthwiseChannelLanes)
    val depthwiseBiasAddress = out Vec (UInt(32 bits), depthwiseChannelLanes)
    val depthwiseBiasData = in Vec (SInt(32 bits), depthwiseChannelLanes)
    val biasAddress = out UInt (32 bits)
    val biasData = in SInt (32 bits)
    val shiftAddress = out UInt (32 bits)
    val shiftData = in UInt (6 bits)
    val requantMultiplierAddress = out UInt (32 bits)
    val requantMultiplierData = in SInt (32 bits)
    val requantShiftAddress = out UInt (32 bits)
    val requantShiftData = in UInt (6 bits)
    val gammaAddress = out UInt (32 bits)
    val gammaData = in SInt (32 bits)
    val betaAddress = out UInt (32 bits)
    val betaData = in SInt (32 bits)
    val writeValid = out Bool ()
    val writeReady = in Bool ()
    val writeAddress = out UInt (32 bits)
    val writeData = out SInt (32 bits)
  }

  private def select(values: Seq[Int], index: UInt): SInt =
    if (values.size == 1) S(values.head, 32 bits) else Vec(values.map(S(_, 32 bits)))(index)
  private def selectBool(values: Seq[Boolean], index: UInt): Bool =
    if (values.size == 1) Bool(values.head) else Vec(values.map(Bool(_)))(index)
  private def shape(tensor: TensorDescriptor, axis: Int): Int = tensor.dimensions(axis)
  private def roundDiv(value: SInt, divisor: SInt): SInt = {
    val magnitude = Mux(value < 0, -value, value).resize(64)
    Mux(value < 0, -((magnitude + divisor / 2) / divisor), (magnitude + divisor / 2) / divisor)
      .resize(64)
  }
  private def saturate8(value: SInt): SInt =
    Mux(value > 127, S(127, 32 bits), Mux(value < -128, S(-128, 32 bits), value.resize(32)))
  private def isqrt(value: UInt): UInt = {
    var root = U(0, 32 bits)
    for (bit <- 31 to 0 by -1) {
      val trial = (root | (U(1, 32 bits) << bit).resize(32)).resize(32)
      root = Mux(trial * trial <= value, trial, root).resize(32)
    }
    root
  }

  private object EngineState extends SpinalEnum {
    val Idle, Mac, DepthwiseMac, DepthwiseWrite, Copy, Pool, Reduce, NormalizeSum,
      NormalizeVariance, NormalizeOutput, View = newElement()
  }
  private val state = Reg(EngineState()) init EngineState.Idle
  private val activeSelection = Reg(UInt(selectionWidth bits)) init 0
  private val selected = Mux(state === EngineState.Idle, io.selection, activeSelection)
  private val outputIndex = Reg(UInt(32 bits)) init 0
  private val innerIndex = Reg(UInt(32 bits)) init 0
  private val accumulator = Reg(SInt(64 bits)) init 0
  private val rowSum = Reg(SInt(64 bits)) init 0
  private val rowMean = Reg(SInt(64 bits)) init 0
  private val variance = Reg(SInt(64 bits)) init 0
  private val denominator = Reg(UInt(32 bits)) init 1
  private val done = Reg(Bool()) init False
  private val depthwiseChannelBase = Reg(UInt(32 bits)) init 0
  private val depthwiseWriteLane = Reg(UInt(math.max(1, log2Up(depthwiseChannelLanes)) bits)) init 0

  private val opcode = select(configs.map(_.mapped.executionOpcode), selected)
  private val fusedActivation = select(configs.map(_.mapped.fusedActivation), selected)
  private val fusedParameter = select(configs.map(_.mapped.fusedParameter), selected)
  private val input0Base = select(configs.map(_.mapped.inputBases.head), selected).asUInt
  private val input1Base = select(configs.map(_.mapped.inputBases.lift(1).getOrElse(0)), selected).asUInt
  private val outputBase = select(configs.map(_.mapped.outputBase), selected).asUInt
  private val input0Elements = select(configs.map(_.input0.elements), selected).asUInt
  private val input1Elements = select(configs.map(_.input1.map(_.elements).getOrElse(0)), selected).asUInt
  private val outputElements = select(configs.map(_.output.elements), selected).asUInt
  private val inputRank = select(configs.map(_.input0.rank), selected).asUInt
  private val outputRank = select(configs.map(_.output.rank), selected).asUInt
  private val inputD0 = select(configs.map(config => shape(config.input0, 0)), selected).asUInt
  private val inputD1 = select(configs.map(config => shape(config.input0, 1)), selected).asUInt
  private val inputD2 = select(configs.map(config => shape(config.input0, 2)), selected).asUInt
  private val inputD3 = select(configs.map(config => shape(config.input0, 3)), selected).asUInt
  private val outputD0 = select(configs.map(config => shape(config.output, 0)), selected).asUInt
  private val outputD1 = select(configs.map(config => shape(config.output, 1)), selected).asUInt
  private val outputD2 = select(configs.map(config => shape(config.output, 2)), selected).asUInt
  private val outputD3 = select(configs.map(config => shape(config.output, 3)), selected).asUInt
  private val kernelH = select(configs.map(_.descriptor.kernelH), selected).asUInt
  private val kernelW = select(configs.map(_.descriptor.kernelW), selected).asUInt
  private val strideH = select(configs.map(_.descriptor.strideH), selected).asUInt
  private val strideW = select(configs.map(_.descriptor.strideW), selected).asUInt
  private val dilationH = select(configs.map(_.descriptor.dilationH), selected).asUInt
  private val dilationW = select(configs.map(_.descriptor.dilationW), selected).asUInt
  private val paddingH = select(configs.map(_.descriptor.paddingH), selected)
  private val paddingW = select(configs.map(_.descriptor.paddingW), selected)
  private val groups = select(configs.map(_.descriptor.groups), selected).asUInt
  private val activationParameter = select(configs.map(_.descriptor.parameter), selected)
  private val weightBase = select(configs.map(_.descriptor.weight), selected)
  private val biasBase = select(configs.map(_.descriptor.bias), selected)
  private val gammaBase = select(configs.map(_.descriptor.gamma), selected)
  private val betaBase = select(configs.map(_.descriptor.beta), selected)
  private val multiplierBase = select(configs.map(_.descriptor.multiplier), selected)
  private val parameterValueBase = select(configs.map(_.descriptor.value), selected)
  private val normalizationShiftBase = select(configs.map(_.descriptor.shift), selected)
  private val requantScalarShiftBase = select(configs.map(_.descriptor.requantShift), selected)
  private val requantMultiplierBase = select(configs.map(_.descriptor.requantChannelMultiplier), selected)
  private val requantChannelShiftBase = select(configs.map(_.descriptor.requantChannelShift), selected)
  private val requantChannelCount = select(configs.map(_.descriptor.requantChannelCount), selected).asUInt
  private val requantChannelInner = select(configs.map(_.descriptor.requantChannelInner), selected).asUInt
  private val outputInt32 = selectBool(configs.map(_.output.int32), selected)

  private val linear = opcode === NetworkOpcode.Linear
  private val depthwise = opcode === NetworkOpcode.Depthwise
  private val iterativeConvolution = opcode === NetworkOpcode.Conv || opcode === NetworkOpcode.Pointwise
  private val convolution = iterativeConvolution || depthwise
  private val maxPool = opcode === NetworkOpcode.MaxPool
  private val avgPool = opcode === NetworkOpcode.AvgPool
  private val reduction = opcode === NetworkOpcode.Gap || opcode === NetworkOpcode.Mean ||
    opcode === NetworkOpcode.ReduceSum || opcode === NetworkOpcode.ReduceMax
  private val layerNormalization = opcode === NetworkOpcode.LayerNorm || opcode === NetworkOpcode.AffineLayerNorm
  private val rmsNormalization = opcode === NetworkOpcode.RMSNorm
  private val rowNormalization = layerNormalization || rmsNormalization
  private val batchNormalization = opcode === NetworkOpcode.BatchNorm
  private val view = opcode === NetworkOpcode.Identity || opcode === NetworkOpcode.Flatten ||
    opcode === NetworkOpcode.Reshape

  private val axis = select(configs.map(_.descriptor.axis), selected).asUInt
  private val axisIndex = axis(1 downto 0)
  private val permutation = Vector.tabulate(4)(index => select(configs.map(_.descriptor.permutation(index)), selected).asUInt)
  private val starts = Vector.tabulate(4)(index => select(configs.map(_.descriptor.starts(index)), selected).asUInt)
  private val steps = Vector.tabulate(4)(index => select(configs.map(_.descriptor.steps(index)), selected).asUInt)
  private val padding = Vector.tabulate(4)(index => select(configs.map(_.descriptor.padding(index)), selected))
  private val padConstant = select(configs.map(_.descriptor.constant), selected)
  private val scaleH = select(configs.map(_.descriptor.scaleH), selected).asUInt
  private val scaleW = select(configs.map(_.descriptor.scaleW), selected).asUInt

  private def decodeCoordinates(index: UInt, rank: UInt, d1: UInt, d2: UInt, d3: UInt): Vec[UInt] = {
    val coordinates = Vec(UInt(32 bits), 4)
    coordinates.foreach(_ := 0)
    switch(rank) {
      is(U(1))(coordinates(0) := index)
      is(U(2)) {
        coordinates(0) := index / d1
        coordinates(1) := index % d1
      }
      is(U(3)) {
        coordinates(0) := index / (d1 * d2)
        coordinates(1) := (index / d2) % d1
        coordinates(2) := index % d2
      }
      is(U(4)) {
        coordinates(0) := index / (d1 * d2 * d3)
        coordinates(1) := (index / (d2 * d3)) % d1
        coordinates(2) := (index / d3) % d2
        coordinates(3) := index % d3
      }
    }
    coordinates
  }
  private def flattenInput(coordinates: Vec[UInt]): UInt =
    Mux(
      inputRank === 1,
      coordinates(0),
      Mux(
        inputRank === 2,
        coordinates(0) * inputD1 + coordinates(1),
        Mux(
          inputRank === 3,
          (coordinates(0) * inputD1 + coordinates(1)) * inputD2 + coordinates(2),
          ((coordinates(0) * inputD1 + coordinates(1)) * inputD2 + coordinates(2)) * inputD3 + coordinates(3)
        )
      )
    ).resize(32)
  private val outputCoordinates = decodeCoordinates(outputIndex, outputRank, outputD1, outputD2, outputD3)

  private val outputChannel = outputIndex / (outputD1 * outputD2)
  private val outputRow = (outputIndex / outputD2) % outputD1
  private val outputColumn = outputIndex % outputD2
  private val groupInputs = inputD0 / groups
  private val groupOutputs = outputD0 / groups
  private val convolutionLimit = groupInputs * kernelH * kernelW
  private val localChannel = innerIndex / (kernelH * kernelW)
  private val kernelRow = (innerIndex / kernelW) % kernelH
  private val kernelColumn = innerIndex % kernelW
  private val inputChannel = (outputChannel / groupOutputs) * groupInputs + localChannel
  private val sourceRow = (outputRow * strideH + kernelRow * dilationH).asSInt.resize(32) - paddingH
  private val sourceColumn = (outputColumn * strideW + kernelColumn * dilationW).asSInt.resize(32) - paddingW
  private val sourceInBounds =
    sourceRow >= 0 && sourceRow < inputD1.asSInt && sourceColumn >= 0 && sourceColumn < inputD2.asSInt
  private val convolutionAddress =
    input0Base + inputChannel * inputD1 * inputD2 + sourceRow.asUInt * inputD2 + sourceColumn.asUInt

  // Each generated lane handles one consecutive convolution reduction tap.
  // Tail lanes and padding lanes are masked independently, so arbitrary
  // channel/kernel sizes retain the scalar engine's exact arithmetic order.
  private val convLaneIndex = Vec(UInt(32 bits), convMacLanes)
  private val convLaneValid = Vec(Bool(), convMacLanes)
  for (lane <- 0 until convMacLanes) {
    convLaneIndex(lane) := (innerIndex + lane).resized
    val laneLocalChannel = convLaneIndex(lane) / (kernelH * kernelW)
    val laneKernelRow = (convLaneIndex(lane) / kernelW) % kernelH
    val laneKernelColumn = convLaneIndex(lane) % kernelW
    val laneInputChannel = (outputChannel / groupOutputs) * groupInputs + laneLocalChannel
    val laneSourceRow = (outputRow * strideH + laneKernelRow * dilationH).asSInt.resize(32) - paddingH
    val laneSourceColumn = (outputColumn * strideW + laneKernelColumn * dilationW).asSInt.resize(32) - paddingW
    val laneInBounds = laneSourceRow >= 0 && laneSourceRow < inputD1.asSInt &&
      laneSourceColumn >= 0 && laneSourceColumn < inputD2.asSInt
    convLaneValid(lane) := convLaneIndex(lane) < convolutionLimit && laneInBounds
    io.convActivationAddress(lane) := Mux(
      convLaneValid(lane),
      input0Base + laneInputChannel * inputD1 * inputD2 + laneSourceRow.asUInt * inputD2 + laneSourceColumn.asUInt,
      input0Base
    ).resized
    io.convWeightAddress(lane) := Mux(
      convLaneIndex(lane) < convolutionLimit,
      weightBase.asUInt + outputChannel * convolutionLimit + convLaneIndex(lane),
      U(0, 32 bits)
    ).resized
  }

  private val depthwiseSpatialElements = outputD1 * outputD2
  private val depthwiseOutputRow = outputIndex / outputD2
  private val depthwiseOutputColumn = outputIndex % outputD2
  private val depthwiseTapValid = Vec(Vec(Bool(), convMacLanes), depthwiseChannelLanes)
  private val depthwiseSourceValid = Vec(Vec(Bool(), convMacLanes), depthwiseChannelLanes)
  for (channelLane <- 0 until depthwiseChannelLanes) {
    val channel = depthwiseChannelBase + channelLane
    val channelValid = channel < outputD0
    io.depthwiseBiasAddress(channelLane) := Mux(
      channelValid && biasBase >= 0,
      biasBase.asUInt + channel,
      U(0, 32 bits)
    ).resized
    for (tapLane <- 0 until convMacLanes) {
      val tap = innerIndex + tapLane
      val tapKernelRow = (tap / kernelW) % kernelH
      val tapKernelColumn = tap % kernelW
      val tapSourceRow =
        (depthwiseOutputRow * strideH + tapKernelRow * dilationH).asSInt.resize(32) - paddingH
      val tapSourceColumn =
        (depthwiseOutputColumn * strideW + tapKernelColumn * dilationW).asSInt.resize(32) - paddingW
      val tapInBounds = tapSourceRow >= 0 && tapSourceRow < inputD1.asSInt &&
        tapSourceColumn >= 0 && tapSourceColumn < inputD2.asSInt
      depthwiseTapValid(channelLane)(tapLane) := channelValid && tap < convolutionLimit
      depthwiseSourceValid(channelLane)(tapLane) :=
        depthwiseTapValid(channelLane)(tapLane) && tapInBounds
      io.depthwiseActivationAddress(channelLane)(tapLane) := Mux(
        depthwiseSourceValid(channelLane)(tapLane),
        input0Base + channel * inputD1 * inputD2 +
          tapSourceRow.asUInt * inputD2 + tapSourceColumn.asUInt,
        input0Base
      ).resized
      io.depthwiseWeightAddress(channelLane)(tapLane) := Mux(
        depthwiseTapValid(channelLane)(tapLane),
        weightBase.asUInt + channel * convolutionLimit + tap,
        U(0, 32 bits)
      ).resized
    }
  }

  private val poolLimit = kernelH * kernelW
  private val poolRow = (outputRow * strideH + innerIndex / kernelW).asSInt.resize(32) - paddingH
  private val poolColumn = (outputColumn * strideW + innerIndex % kernelW).asSInt.resize(32) - paddingW
  private val poolInBounds =
    poolRow >= 0 && poolRow < inputD1.asSInt && poolColumn >= 0 && poolColumn < inputD2.asSInt
  private val poolAddress =
    input0Base + outputChannel * inputD1 * inputD2 + poolRow.asUInt * inputD2 + poolColumn.asUInt
  private val axisDimension = Mux(
    axisIndex === 0,
    inputD0,
    Mux(axisIndex === 1, inputD1, Mux(axisIndex === 2, inputD2, inputD3))
  )
  private val reductionLimit = Mux(opcode === NetworkOpcode.Gap, inputD1 * inputD2, axisDimension)
  private val reductionCoordinates = Vec(UInt(32 bits), 4)
  reductionCoordinates.foreach(_ := 0)
  for (index <- 0 until 4) {
    if (index < 3) {
      when(U(index, 2 bits) < axisIndex)(reductionCoordinates(index) := outputCoordinates(index))
        .elsewhen(U(index, 2 bits) === axisIndex)(reductionCoordinates(index) := innerIndex)
        .otherwise {
          if (index > 0) reductionCoordinates(index) := outputCoordinates(index - 1)
        }
    } else {
      when(axisIndex === 3)(reductionCoordinates(index) := innerIndex)
        .otherwise(reductionCoordinates(index) := outputCoordinates(index - 1))
    }
  }
  private val reductionAddress = Mux(
    opcode === NetworkOpcode.Gap,
    input0Base + outputIndex * reductionLimit + innerIndex,
    input0Base + flattenInput(reductionCoordinates)
  )
  private val copyCoordinates = Vec(UInt(32 bits), 4)
  copyCoordinates := outputCoordinates
  when(opcode === NetworkOpcode.Permute) {
    copyCoordinates.foreach(_ := 0)
    for (index <- 0 until 4) when(U(index, 3 bits) < outputRank) {
      switch(permutation(index)) {
        is(U(0))(copyCoordinates(0) := outputCoordinates(index))
        is(U(1))(copyCoordinates(1) := outputCoordinates(index))
        is(U(2))(copyCoordinates(2) := outputCoordinates(index))
        is(U(3))(copyCoordinates(3) := outputCoordinates(index))
      }
    }
  }.elsewhen(opcode === NetworkOpcode.Slice) {
    for (index <- 0 until 4)
      copyCoordinates(index) := (starts(index) + outputCoordinates(index) * steps(index)).resized
  }.elsewhen(opcode === NetworkOpcode.Resize) {
    copyCoordinates(1) := outputCoordinates(1) / scaleH
    copyCoordinates(2) := outputCoordinates(2) / scaleW
  }
  private val padRow = outputCoordinates(1).asSInt.resize(32) - padding(0)
  private val padColumn = outputCoordinates(2).asSInt.resize(32) - padding(2)
  private val padValid = padRow >= 0 && padRow < inputD1.asSInt && padColumn >= 0 && padColumn < inputD2.asSInt
  private val padAddress = input0Base + outputCoordinates(0) * inputD1 * inputD2 + padRow.asUInt * inputD2 + padColumn.asUInt
  private val concatFirst = outputCoordinates(axisIndex) < axisDimension
  private val concatCoordinates = Vec(UInt(32 bits), 4)
  concatCoordinates := outputCoordinates
  concatCoordinates(axisIndex) := Mux(
    concatFirst,
    outputCoordinates(axisIndex),
    outputCoordinates(axisIndex) - axisDimension
  )
  private val copyAddress = Mux(
    opcode === NetworkOpcode.Permute || opcode === NetworkOpcode.Slice || opcode === NetworkOpcode.Resize,
    input0Base + flattenInput(copyCoordinates),
    Mux(opcode === NetworkOpcode.Pad2D, padAddress, input0Base + outputIndex)
  )
  private val lastDim = Mux(
    inputRank === 1,
    inputD0,
    Mux(inputRank === 2, inputD1, Mux(inputRank === 3, inputD2, inputD3))
  )
  private val normalizationRowBase = (outputIndex / lastDim) * lastDim
  private val batchNormChannel = outputIndex / (outputD1 * outputD2)
  private val sequentialRequantChannel = Mux(
    requantChannelCount > 0,
    (outputIndex / requantChannelInner) % requantChannelCount,
    U(0, 32 bits)
  )
  private val depthwiseWriteChannel = depthwiseChannelBase + depthwiseWriteLane
  private val requantChannel = Mux(
    state === EngineState.DepthwiseWrite,
    depthwiseWriteChannel,
    sequentialRequantChannel
  ).resize(32)
  private val innerLimit = Mux(
    linear,
    input0Elements,
    Mux(convolution, convolutionLimit, Mux(maxPool || avgPool, poolLimit, reductionLimit))
  )

  io.activationAddress0 := input0Base + outputIndex
  io.activationAddress1 := input1Base + outputIndex
  io.weightAddress := Mux(weightBase >= 0, weightBase.asUInt, U(0, 32 bits))
  io.biasAddress := Mux(biasBase >= 0, biasBase.asUInt, U(0, 32 bits))
  io.shiftAddress := Mux(normalizationShiftBase >= 0, normalizationShiftBase.asUInt, U(0, 32 bits))
  io.requantMultiplierAddress := Mux(
    requantMultiplierBase >= 0,
    requantMultiplierBase.asUInt + requantChannel,
    U(0, 32 bits)
  ).resized
  io.requantShiftAddress := Mux(
    requantChannelShiftBase >= 0,
    requantChannelShiftBase.asUInt + requantChannel,
    Mux(requantScalarShiftBase >= 0, requantScalarShiftBase.asUInt, U(0, 32 bits))
  ).resized
  io.gammaAddress := Mux(gammaBase >= 0, gammaBase.asUInt, U(0, 32 bits))
  io.betaAddress := Mux(betaBase >= 0, betaBase.asUInt, U(0, 32 bits))
  when(linear) {
    io.activationAddress0 := input0Base + innerIndex
    io.weightAddress := (weightBase.asUInt + outputIndex * input0Elements + innerIndex).resized
    io.biasAddress := (biasBase.asUInt + outputIndex).resized
  }.elsewhen(convolution) {
    when(sourceInBounds)(io.activationAddress0 := convolutionAddress.resized)
    io.weightAddress := (weightBase.asUInt + outputChannel * convolutionLimit + innerIndex).resized
    io.biasAddress := (biasBase.asUInt + outputChannel).resized
  }.elsewhen(maxPool || avgPool) {
    when(poolInBounds)(io.activationAddress0 := poolAddress.resized)
  }.elsewhen(reduction) {
    io.activationAddress0 := reductionAddress.resized
  }.elsewhen(opcode === NetworkOpcode.Concat) {
    io.activationAddress0 := Mux(
      concatFirst,
      input0Base + flattenInput(concatCoordinates),
      input1Base + flattenInput(concatCoordinates)
    ).resized
  }.elsewhen(rowNormalization) {
    io.activationAddress0 := (input0Base + normalizationRowBase + Mux(state === EngineState.NormalizeOutput, outputIndex % lastDim, innerIndex)).resized
    io.gammaAddress := Mux(gammaBase >= 0, gammaBase.asUInt + outputIndex % lastDim, U(0, 32 bits)).resized
    io.betaAddress := Mux(betaBase >= 0, betaBase.asUInt + outputIndex % lastDim, U(0, 32 bits)).resized
  }.elsewhen(batchNormalization) {
    io.activationAddress0 := (input0Base + outputIndex).resized
    io.weightAddress := Mux(multiplierBase >= 0, multiplierBase.asUInt + batchNormChannel, U(0, 32 bits)).resized
    io.biasAddress := Mux(biasBase >= 0, biasBase.asUInt + batchNormChannel, U(0, 32 bits)).resized
    io.shiftAddress := Mux(normalizationShiftBase >= 0, normalizationShiftBase.asUInt + batchNormChannel, U(0, 32 bits)).resized
  }.elsewhen(opcode === NetworkOpcode.ParameterAdd) {
    io.weightAddress := Mux(parameterValueBase >= 0, parameterValueBase.asUInt + outputIndex, U(0, 32 bits)).resized
  }.otherwise {
    io.activationAddress0 := copyAddress.resized
  }

  private val activation = if (family == "activation") {
    val node = new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu)
    node.setName(componentInstance)
    node.io.opcode := opcode.asUInt.resize(8)
    node.io.value := io.activationData0
    node.io.parameter := activationParameter
    Some(node.io.result)
  } else None
  private val linearResult = if (family == "linear") {
    val node = new LinearNode(linearWeightWidth)
    node.setName(componentInstance)
    node.io.activation := io.activationData0
    node.io.weight := io.weightData
    node.io.bias := io.biasData
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0
    Some(node.io.next)
  } else None
  private val convolutionResult = if (family == "convolution") {
    var partial: SInt = accumulator
    for (lane <- 0 until convMacLanes) {
      val node = new ConvNode
      node.setName(if (lane == 0) componentInstance else s"${componentInstance}_lane$lane")
      node.io.sample := io.convActivationData(lane)
      node.io.weight := io.convWeightData(lane)
      node.io.bias := io.biasData
      node.io.accumulator := partial
      node.io.first := (if (lane == 0) innerIndex === 0 else False)
      node.io.sampleValid := convLaneValid(lane)
      partial = node.io.next
    }
    Some(partial)
  } else None
  private val depthwiseEngine = if (family == "convolution") {
    val node = new DepthwiseChannelEngine(
      channelLanes = depthwiseChannelLanes,
      kernelTaps = convMacLanes,
      dataWidth = 8,
      accWidth = 32
    )
    node.setName(s"${componentInstance}_depthwise_channels")
    node.io.inputValid := state === EngineState.DepthwiseMac && innerIndex < convolutionLimit
    node.io.outputReady :=
      (state === EngineState.DepthwiseMac && node.io.outputValid && innerIndex < convolutionLimit) ||
        (state === EngineState.DepthwiseWrite && node.io.outputValid &&
          io.writeReady &&
          (depthwiseWriteLane === depthwiseChannelLanes - 1 ||
            depthwiseWriteChannel === outputD0 - 1))
    for (channelLane <- 0 until depthwiseChannelLanes) {
      node.io.laneMask(channelLane) := depthwiseChannelBase + channelLane < outputD0
      node.io.biasData(channelLane) := Mux(
        node.io.outputValid,
        node.io.outputData(channelLane),
        io.depthwiseBiasData(channelLane)
      )
      for (tapLane <- 0 until convMacLanes) {
        node.io.inputData(channelLane)(tapLane) := Mux(
          depthwiseSourceValid(channelLane)(tapLane),
          io.depthwiseActivationData(channelLane)(tapLane).resize(8),
          S(0, 8 bits)
        )
        node.io.weightData(channelLane)(tapLane) := Mux(
          depthwiseTapValid(channelLane)(tapLane),
          io.depthwiseWeightData(channelLane)(tapLane).resize(8),
          S(0, 8 bits)
        )
      }
    }
    Some(node)
  } else None
  private val poolResult = if (family == "pooling") {
    val node = new PoolNode
    node.setName(componentInstance)
    node.io.opcode := opcode.asUInt.resize(8)
    node.io.sample := Mux(poolInBounds, io.activationData0, Mux(avgPool, S(0, 32 bits), S(-128, 32 bits)))
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0
    node.io.divisor := poolLimit.asSInt.resize(64)
    Some(node.io.next -> node.io.result)
  } else None
  private val reductionResult = if (family == "reduction") {
    val node = new ReductionNode
    node.setName(componentInstance)
    node.io.opcode := opcode.asUInt.resize(8)
    node.io.sample := io.activationData0
    node.io.accumulator := accumulator
    node.io.first := innerIndex === 0
    node.io.divisor := reductionLimit.asSInt.resize(64)
    Some(node.io.next -> node.io.result)
  } else None
  private val tensorResult = if (family == "tensor") {
    val node = new TensorNode
    node.setName(componentInstance)
    node.io.opcode := opcode.asUInt.resize(8)
    node.io.input0 := io.activationData0
    node.io.input1 := io.activationData1
    node.io.multiplier := select(configs.map(_.descriptor.requantMultiplier), selected)
    node.io.rightShift := select(configs.map(_.descriptor.requantRightShift), selected).asUInt.resize(6)
    node.io.divisor := select(configs.map(_.descriptor.requantDivisor), selected)
    node.io.shift := io.requantShiftData
    node.io.hasShift := requantScalarShiftBase >= 0
    Some(node.io.result)
  } else None
  private val normalizationResult = if (family == "normalization") {
    val node = new NormalizationNode
    node.setName(componentInstance)
    node.io.opcode := opcode.asUInt.resize(8)
    node.io.sample := io.activationData0
    node.io.accumulator := Mux(state === EngineState.NormalizeSum, rowSum, variance)
    node.io.mean := rowMean
    node.io.denominator := denominator
    node.io.multiplier := io.weightData
    node.io.bias := io.biasData
    node.io.shift := io.shiftData
    node.io.gamma := io.gammaData
    node.io.beta := io.betaData
    Some((node.io.sumNext, node.io.varianceNext, node.io.result))
  } else None

  private val macNext =
    if (family == "linear") linearResult.get
    else if (family == "convolution") convolutionResult.get
    else S(0, 64 bits)
  private val rawCopyValue = activation.orElse(tensorResult).getOrElse(io.activationData0.resize(64))
  private val copyValue = Mux(
    opcode === NetworkOpcode.Pad2D && !padValid,
    padConstant.resize(64),
    Mux(
      opcode === NetworkOpcode.ParameterAdd,
      (io.activationData0.resize(64) + io.weightData.resize(64)).resize(64),
      rawCopyValue
    )
  )
  private val poolNext = poolResult.map(_._1).getOrElse(S(0, 64 bits))
  private val poolValue = poolResult.map(_._2).getOrElse(S(0, 64 bits))
  private val reductionNext = reductionResult.map(_._1).getOrElse(S(0, 64 bits))
  private val reductionValue = reductionResult.map(_._2).getOrElse(S(0, 64 bits))
  private val normalizationSumNext = normalizationResult.map(_._1).getOrElse(S(0, 64 bits))
  private val normalizationVarianceNext = normalizationResult.map(_._2).getOrElse(S(0, 64 bits))
  private val normalizationValue = normalizationResult.map(_._3).getOrElse(S(0, 64 bits))

  private val depthwiseValue = depthwiseEngine
    .map { engine =>
      if (depthwiseChannelLanes == 1) engine.io.outputData.head.resize(64)
      else engine.io.outputData(depthwiseWriteLane).resize(64)
    }
    .getOrElse(S(0, 64 bits))
  private val requantSource = Mux(
    state === EngineState.Copy,
    copyValue,
    Mux(state === EngineState.DepthwiseWrite, depthwiseValue, macNext)
  )
  private val perChannelRequantize = new PerChannelRequantize(dataWidth = 8, accWidth = 64)
  perChannelRequantize.setName("u_per_channel_requantize")
  perChannelRequantize.io.value := requantSource
  perChannelRequantize.io.multiplier := io.requantMultiplierData
  perChannelRequantize.io.shift := io.requantShiftData
  private val requantizedValue = Mux(
    requantScalarShiftBase >= 0,
    roundDiv(requantSource, (U(1, 64 bits) << io.requantShiftData).asSInt),
    Mux(
      requantMultiplierBase >= 0,
      perChannelRequantize.io.result.resize(64),
      requantSource
    )
  )
  private def outputValue(value: SInt): SInt =
    Mux(outputInt32, value.resize(32), saturate8(value))
  private val fusedOutputValue = if (configs.exists(_.mapped.fusedActivation >= 0)) {
    val node = new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu)
    node.setName(s"${componentInstance}_fused_activation")
    node.io.opcode := fusedActivation.asUInt.resize(8)
    node.io.value := outputValue(requantizedValue)
    node.io.parameter := fusedParameter.resize(32)
    Mux(fusedActivation >= 0, saturate8(node.io.result), outputValue(requantizedValue))
  } else outputValue(requantizedValue)
  private def finish(): Unit = {
    state := EngineState.Idle
    outputIndex := 0
    innerIndex := 0
    accumulator := 0
    rowSum := 0
    variance := 0
    depthwiseChannelBase := 0
    depthwiseWriteLane := 0
    done := True
  }

  io.busy := state =/= EngineState.Idle
  io.done := done
  io.writeValid := False
  io.writeAddress := (outputBase + outputIndex).resized
  io.writeData := 0
  done := False

  switch(state) {
    is(EngineState.Idle) {
      when(io.start) {
        activeSelection := io.selection
        outputIndex := 0
        innerIndex := 0
        accumulator := 0
        rowSum := 0
        rowMean := 0
        variance := 0
        depthwiseChannelBase := 0
        depthwiseWriteLane := 0
        when(view)(state := EngineState.View)
          .elsewhen(depthwise)(state := EngineState.DepthwiseMac)
          .elsewhen(linear || iterativeConvolution)(state := EngineState.Mac)
          .elsewhen(maxPool || avgPool)(state := EngineState.Pool)
          .elsewhen(reduction)(state := EngineState.Reduce)
          .elsewhen(rmsNormalization)(state := EngineState.NormalizeVariance)
          .elsewhen(layerNormalization)(state := EngineState.NormalizeSum)
          .otherwise(state := EngineState.Copy)
      }
    }
    is(EngineState.View)(finish())
    is(EngineState.Mac) {
      val lastMacCycle = Mux(
        iterativeConvolution,
        innerIndex + convMacLanes >= innerLimit,
        innerIndex === innerLimit - 1
      )
      when(lastMacCycle) {
        io.writeValid := True
        io.writeData := fusedOutputValue
        when(io.writeReady) {
          innerIndex := 0
          accumulator := 0
          when(outputIndex === outputElements - 1)(finish())
            .otherwise(outputIndex := outputIndex + 1)
        }
      }.otherwise {
        accumulator := macNext
        innerIndex := innerIndex + Mux(iterativeConvolution, U(convMacLanes, 32 bits), U(1, 32 bits))
      }
    }
    is(EngineState.DepthwiseMac) {
      depthwiseEngine.foreach { engine =>
        when(engine.io.inputValid && engine.io.inputReady) {
          innerIndex := innerIndex + convMacLanes
        }
        when(engine.io.outputValid && innerIndex >= convolutionLimit) {
          depthwiseWriteLane := 0
          state := EngineState.DepthwiseWrite
        }
      }
    }
    is(EngineState.DepthwiseWrite) {
      depthwiseEngine.foreach { engine =>
        io.writeValid := engine.io.outputValid
        io.writeAddress :=
          (outputBase + depthwiseWriteChannel * depthwiseSpatialElements + outputIndex).resized
        io.writeData := fusedOutputValue
        when(engine.io.outputValid && io.writeReady) {
          val lastLane = depthwiseWriteLane === depthwiseChannelLanes - 1 ||
            depthwiseWriteChannel === outputD0 - 1
          when(lastLane) {
            depthwiseWriteLane := 0
            innerIndex := 0
            when(depthwiseChannelBase + depthwiseChannelLanes >= outputD0) {
              depthwiseChannelBase := 0
              when(outputIndex === depthwiseSpatialElements - 1)(finish()).otherwise {
                outputIndex := outputIndex + 1
                state := EngineState.DepthwiseMac
              }
            }.otherwise {
              depthwiseChannelBase := depthwiseChannelBase + depthwiseChannelLanes
              state := EngineState.DepthwiseMac
            }
          }.otherwise {
            depthwiseWriteLane := depthwiseWriteLane + 1
          }
        }
      }
    }
    is(EngineState.Copy) {
      io.writeValid := True
      val baseValue = Mux(batchNormalization, normalizationValue, copyValue)
      io.writeData := outputValue(Mux(requantMultiplierBase >= 0, requantizedValue, baseValue))
      when(io.writeReady) {
        when(outputIndex === outputElements - 1)(finish())
          .otherwise(outputIndex := outputIndex + 1)
      }
    }
    is(EngineState.Pool) {
      when(innerIndex === innerLimit - 1) {
        io.writeValid := True
        io.writeData := outputValue(poolValue)
        when(io.writeReady) {
          innerIndex := 0
          accumulator := 0
          when(outputIndex === outputElements - 1)(finish())
            .otherwise(outputIndex := outputIndex + 1)
        }
      }.otherwise {
        accumulator := poolNext
        innerIndex := innerIndex + 1
      }
    }
    is(EngineState.Reduce) {
      when(innerIndex === innerLimit - 1) {
        io.writeValid := True
        io.writeData := outputValue(reductionValue)
        when(io.writeReady) {
          innerIndex := 0
          accumulator := 0
          when(outputIndex === outputElements - 1)(finish())
            .otherwise(outputIndex := outputIndex + 1)
        }
      }.otherwise {
        accumulator := reductionNext
        innerIndex := innerIndex + 1
      }
    }
    is(EngineState.NormalizeSum) {
      when(innerIndex === lastDim - 1) {
        rowMean := (normalizationSumNext / lastDim.asSInt).resize(64)
        rowSum := 0
        variance := 0
        innerIndex := 0
        state := EngineState.NormalizeVariance
      }.otherwise {
        rowSum := normalizationSumNext
        innerIndex := innerIndex + 1
      }
    }
    is(EngineState.NormalizeVariance) {
      when(innerIndex === lastDim - 1) {
        val root = isqrt((normalizationVarianceNext / lastDim.asSInt).asUInt)
        denominator := Mux(root === 0, U(1, 32 bits), root)
        innerIndex := 0
        state := EngineState.NormalizeOutput
      }.otherwise {
        variance := normalizationVarianceNext
        innerIndex := innerIndex + 1
      }
    }
    is(EngineState.NormalizeOutput) {
      io.writeValid := True
      io.writeData := outputValue(normalizationValue)
      when(io.writeReady) {
        when(outputIndex === outputElements - 1)(finish())
          .elsewhen(outputIndex % lastDim === lastDim - 1) {
            outputIndex := outputIndex + 1
            innerIndex := 0
            rowSum := 0
            rowMean := 0
            variance := 0
            state := Mux(rmsNormalization, EngineState.NormalizeVariance, EngineState.NormalizeSum)
          }.otherwise(outputIndex := outputIndex + 1)
      }
    }
  }
}
