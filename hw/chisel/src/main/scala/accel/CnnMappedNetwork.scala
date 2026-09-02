package accel

import chisel3._
import chisel3.util._
import memory.ParameterStore
import memory.local.TensorArena
import operators.reduction.ArgMax

private final case class CnnEngineSpec(
    name: String,
    family: String,
    nodeIndices: Vector[Int]
)

/** Native dependency-driven CNN implementation used by structural and shared mappings. */
private final class CnnMappedNetworkCore(
    ir: NetworkIr,
    structure: CnnStructure,
    activationBanks: Int,
    parameterBanks: Int,
    convMacLanes: Int,
    depthwiseChannelLanes: Int
) extends Module {
  val io = IO(new NetworkInterface)

  private val engineSpecs =
    if (structure.structural)
      structure.nodes.map(node => CnnEngineSpec(node.instance, node.family, Vector(node.index)))
    else {
      val shared = structure.sharedEngines.map { engine =>
        CnnEngineSpec(
          engine.instance,
          engine.family,
          structure.nodes.filter(_.family == engine.family).map(_.index)
        )
      }
      val views = structure.nodes.filter(_.family == "view").map { node =>
        CnnEngineSpec(node.instance, node.family, Vector(node.index))
      }
      shared ++ views
    }
  require(engineSpecs.nonEmpty)

  private val inputStorage = structure.tensorStorage(structure.inputTensor)
  private val inputBase = structure.buffers.find(_.tensor == inputStorage).get.offset
  private val outputNode = structure.nodes.find(_.output == structure.outputTensor).get
  private val outputBase = outputNode.outputBase
  private val nodeCount = structure.nodes.size
  private val nodeIndexWidth = math.max(1, log2Ceil(nodeCount))
  private val arenaAddressWidth = math.max(1, log2Ceil(structure.storageWords))

  val running = RegInit(false.B)
  val classPhase = RegInit(false.B)
  val inputIndex = RegInit(0.U(32.W))
  val scoreIndex = RegInit(0.U(32.W))
  val nodeStarted = RegInit(VecInit(Seq.fill(nodeCount)(false.B)))
  val nodeComplete = RegInit(VecInit(Seq.fill(nodeCount)(false.B)))

  private val engineActivationReadPorts =
    2 + convMacLanes + depthwiseChannelLanes * convMacLanes
  private val arenaReadPorts = engineSpecs.size * engineActivationReadPorts + 1
  private val arenaWritePorts = engineSpecs.size + 1
  val arena = Module(
    new TensorArena(structure.storageWords, arenaReadPorts, arenaWritePorts, activationBanks)
  )
  arena.suggestName("tensor_arena")
  arena.io.readAddress.foreach(_ := 0.U)
  arena.io.writeValid.foreach(_ := false.B)
  arena.io.writeAddress.foreach(_ := 0.U)
  arena.io.writeData.foreach(_ := 0.S)
  private def arenaAddress(address: UInt): UInt = address.pad(arenaAddressWidth)(arenaAddressWidth - 1, 0)

  private val engineParameterReadPorts =
    7 + convMacLanes + depthwiseChannelLanes * (convMacLanes + 1)
  private val parameterReadPorts = engineSpecs.size * engineParameterReadPorts
  val parameterStore = Module(
    new ParameterStore(
      ir.parameters.map(_.count),
      ir.parameters.map(_.byteWidth),
      ir.parameters.map(_.signed),
      parameterReadPorts,
      parameterBanks,
      ir.parameters.map(_.encoding)
    )
  )
  parameterStore.suggestName("parameter_store")
  parameterStore.io.acceptEnable := !running && inputIndex === 0.U
  parameterStore.io.paramValid := io.paramValid
  parameterStore.io.paramId := io.paramId
  parameterStore.io.paramData := io.paramData
  parameterStore.io.readAddress.foreach(_ := 0.U)
  io.paramReady := parameterStore.io.paramReady

  def nodeReady(index: Int): Bool = {
    val dependencies = structure.nodes(index).dependencies.map(nodeComplete(_))
    running && !nodeStarted(index) &&
      (if (dependencies.isEmpty) true.B else dependencies.reduce(_ && _))
  }

  engineSpecs.zipWithIndex.foreach { case (spec, engineIndex) =>
    val configs = spec.nodeIndices.map(index => CnnNodeConfig(ir, structure.nodes(index)))
    val engine = Module(
      new CnnNodeEngine(
        configs,
        spec.family,
        spec.name,
        ir,
        convMacLanes,
        depthwiseChannelLanes
      )
    )
    engine.suggestName(s"${spec.name}_controller")
    val candidates = spec.nodeIndices.map(nodeReady)
    val candidateValid = candidates.reduce(_ || _)
    val localWidth = math.max(1, log2Ceil(spec.nodeIndices.size))
    val candidateLocal =
      if (spec.nodeIndices.size == 1) 0.U(localWidth.W)
      else PriorityEncoder(VecInit(candidates))
    val candidateGlobal =
      if (spec.nodeIndices.size == 1) spec.nodeIndices.head.U(nodeIndexWidth.W)
      else VecInit(spec.nodeIndices.map(_.U(nodeIndexWidth.W)))(candidateLocal)
    val activeGlobal = RegInit(spec.nodeIndices.head.U(nodeIndexWidth.W))

    engine.io.start := !engine.io.busy && candidateValid
    engine.io.selection := candidateLocal
    when(engine.io.start) {
      activeGlobal := candidateGlobal
      nodeStarted(candidateGlobal) := true.B
    }
    when(engine.io.done) {
      nodeComplete(activeGlobal) := true.B
    }

    val activationPort = engineIndex * engineActivationReadPorts
    arena.io.readAddress(activationPort) := arenaAddress(engine.io.activationAddress0)
    arena.io.readAddress(activationPort + 1) := arenaAddress(engine.io.activationAddress1)
    engine.io.activationData0 := arena.io.readData(activationPort)
    engine.io.activationData1 := arena.io.readData(activationPort + 1)
    for (lane <- 0 until convMacLanes) {
      arena.io.readAddress(activationPort + 2 + lane) :=
        arenaAddress(engine.io.convActivationAddress(lane))
      engine.io.convActivationData(lane) := arena.io.readData(activationPort + 2 + lane)
    }
    val depthwiseActivationPort = activationPort + 2 + convMacLanes
    for (channelLane <- 0 until depthwiseChannelLanes; tapLane <- 0 until convMacLanes) {
      val localPort = channelLane * convMacLanes + tapLane
      arena.io.readAddress(depthwiseActivationPort + localPort) :=
        arenaAddress(engine.io.depthwiseActivationAddress(channelLane)(tapLane))
      engine.io.depthwiseActivationData(channelLane)(tapLane) :=
        arena.io.readData(depthwiseActivationPort + localPort)
    }

    val parameterPort = engineIndex * engineParameterReadPorts
    parameterStore.io.readAddress(parameterPort) := engine.io.weightAddress
    parameterStore.io.readAddress(parameterPort + 1) := engine.io.biasAddress
    parameterStore.io.readAddress(parameterPort + 2) := engine.io.shiftAddress
    parameterStore.io.readAddress(parameterPort + 3) := engine.io.gammaAddress
    parameterStore.io.readAddress(parameterPort + 4) := engine.io.betaAddress
    parameterStore.io.readAddress(parameterPort + 5) := engine.io.requantMultiplierAddress
    parameterStore.io.readAddress(parameterPort + 6) := engine.io.requantShiftAddress
    engine.io.weightData := parameterStore.io.readData(parameterPort)
    engine.io.biasData := parameterStore.io.readData(parameterPort + 1)
    engine.io.shiftData := parameterStore.io.readData(parameterPort + 2)(5, 0)
    engine.io.gammaData := parameterStore.io.readData(parameterPort + 3)
    engine.io.betaData := parameterStore.io.readData(parameterPort + 4)
    engine.io.requantMultiplierData := parameterStore.io.readData(parameterPort + 5)
    engine.io.requantShiftData := parameterStore.io.readData(parameterPort + 6)(5, 0)
    for (lane <- 0 until convMacLanes) {
      parameterStore.io.readAddress(parameterPort + 7 + lane) := engine.io.convWeightAddress(lane)
      engine.io.convWeightData(lane) := parameterStore.io.readData(parameterPort + 7 + lane)
    }
    val depthwiseParameterPort = parameterPort + 7 + convMacLanes
    for (channelLane <- 0 until depthwiseChannelLanes) {
      val channelPort = depthwiseParameterPort + channelLane * (convMacLanes + 1)
      parameterStore.io.readAddress(channelPort) := engine.io.depthwiseBiasAddress(channelLane)
      engine.io.depthwiseBiasData(channelLane) := parameterStore.io.readData(channelPort)
      for (tapLane <- 0 until convMacLanes) {
        parameterStore.io.readAddress(channelPort + 1 + tapLane) :=
          engine.io.depthwiseWeightAddress(channelLane)(tapLane)
        engine.io.depthwiseWeightData(channelLane)(tapLane) :=
          parameterStore.io.readData(channelPort + 1 + tapLane)
      }
    }

    arena.io.writeValid(engineIndex) := engine.io.writeValid
    arena.io.writeAddress(engineIndex) := arenaAddress(engine.io.writeAddress)
    arena.io.writeData(engineIndex) := engine.io.writeData
    engine.io.writeReady := arena.io.writeReady(engineIndex)
  }

  io.inputReady := !running && parameterStore.io.full && io.enable && !io.paramValid
  val inputTransfer = io.inputValid && io.inputReady
  val inputWritePort = engineSpecs.size
  arena.io.writeValid(inputWritePort) := inputTransfer
  arena.io.writeAddress(inputWritePort) := arenaAddress(inputBase.U + inputIndex)
  arena.io.writeData(inputWritePort) := io.inputData.pad(32)
  when(inputTransfer) {
    assert(arena.io.writeReady(inputWritePort), "input loader lost a TensorArena write")
  }
  when(inputTransfer) {
    when(inputIndex === (ir.inputElements - 1).U) {
      inputIndex := 0.U
      scoreIndex := 0.U
      running := true.B
      classPhase := false.B
      nodeStarted.foreach(_ := false.B)
      nodeComplete.foreach(_ := false.B)
    }.otherwise(inputIndex := inputIndex + 1.U)
  }

  val scoreReadPort = engineSpecs.size * engineActivationReadPorts
  arena.io.readAddress(scoreReadPort) := arenaAddress(outputBase.U + scoreIndex)
  val scoreSample = arena.io.readData(scoreReadPort)
  val argMax = Module(new ArgMax(dataWidth = 32, elements = ir.scoreCount, indexWidth = 16))
  argMax.suggestName("u_argmax")
  io.scoreValid := running && nodeComplete(outputNode.index) && !classPhase && argMax.io.input_ready
  io.scoreIndex := scoreIndex(15, 0)
  io.scoreData := scoreSample
  argMax.io.input_valid := io.scoreValid && io.scoreReady
  argMax.io.input_data := scoreSample
  argMax.io.output_ready := classPhase && io.classReady
  io.classValid := classPhase && argMax.io.output_valid
  io.classData := argMax.io.output_index

  when(io.scoreValid && io.scoreReady) {
    when(scoreIndex === (ir.scoreCount - 1).U)(classPhase := true.B)
      .otherwise(scoreIndex := scoreIndex + 1.U)
  }
  when(io.classValid && io.classReady) {
    running := false.B
    classPhase := false.B
    inputIndex := 0.U
    scoreIndex := 0.U
    nodeStarted.foreach(_ := false.B)
    nodeComplete.foreach(_ := false.B)
  }
}

/** Flat public ABI wrapper for the native mapped CNN core. */
final class CnnMappedNetwork(
    ir: NetworkIr,
    structure: CnnStructure,
    activationBanks: Int,
    parameterBanks: Int,
    convMacLanes: Int,
    depthwiseChannelLanes: Int
) extends RawModule {
  override def desiredName: String = "OpenAccelNetwork"

  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val enable = IO(Input(Bool()))
  val param_valid = IO(Input(Bool()))
  val param_ready = IO(Output(Bool()))
  val param_id = IO(Input(UInt(16.W)))
  val param_data = IO(Input(SInt(32.W)))
  val input_valid = IO(Input(Bool()))
  val input_ready = IO(Output(Bool()))
  val input_data = IO(Input(SInt(8.W)))
  val score_valid = IO(Output(Bool()))
  val score_ready = IO(Input(Bool()))
  val score_index = IO(Output(UInt(16.W)))
  val score_data = IO(Output(SInt(32.W)))
  val class_valid = IO(Output(Bool()))
  val class_ready = IO(Input(Bool()))
  val class_data = IO(Output(UInt(16.W)))

  withClockAndReset(clk, reset) {
    val core = Module(
      new CnnMappedNetworkCore(
        ir,
        structure,
        activationBanks,
        parameterBanks,
        convMacLanes,
        depthwiseChannelLanes
      )
    )
    core.io.enable := enable
    core.io.paramValid := param_valid
    param_ready := core.io.paramReady
    core.io.paramId := param_id
    core.io.paramData := param_data
    core.io.inputValid := input_valid
    input_ready := core.io.inputReady
    core.io.inputData := input_data
    score_valid := core.io.scoreValid
    core.io.scoreReady := score_ready
    score_index := core.io.scoreIndex
    score_data := core.io.scoreData
    class_valid := core.io.classValid
    core.io.classReady := class_ready
    class_data := core.io.classData
  }
}
