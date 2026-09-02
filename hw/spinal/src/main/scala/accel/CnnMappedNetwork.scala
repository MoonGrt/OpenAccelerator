package accel

import memory.ParameterStore
import memory.local.TensorArena
import operators.reduction.ArgMax
import spinal.core._

private final case class CnnEngineSpec(
    name: String,
    family: String,
    nodeIndices: Vector[Int]
)

/** Native dependency-driven CNN implementation used by structural and shared mappings. */
final class CnnMappedNetwork(
    ir: NetworkIr,
    structure: CnnStructure,
    activationBanks: Int,
    parameterBanks: Int,
    convMacLanes: Int,
    depthwiseChannelLanes: Int
) extends Component {
  setDefinitionName("OpenAccelNetwork")
  val io = new NetworkInterface
  noIoPrefix()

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
  private val nodeIndexWidth = math.max(1, log2Up(nodeCount))

  private val running = Reg(Bool()) init False
  private val classPhase = Reg(Bool()) init False
  private val inputIndex = Reg(UInt(32 bits)) init 0
  private val scoreIndex = Reg(UInt(32 bits)) init 0
  private val nodeStarted = Vec(Reg(Bool()) init False, nodeCount)
  private val nodeComplete = Vec(Reg(Bool()) init False, nodeCount)

  private val arena =
    new TensorArena(structure.storageWords, engineSpecs.size + 1, activationBanks)
  private val engineParameterReadPorts =
    7 + convMacLanes + depthwiseChannelLanes * (convMacLanes + 1)
  private val parameterReadPorts = engineSpecs.size * engineParameterReadPorts
  private val parameterStore = new ParameterStore(
    ir.parameters.map(_.count),
    ir.parameters.map(_.byteWidth),
    ir.parameters.map(_.signed),
    parameterReadPorts,
    parameterBanks,
    ir.parameters.map(_.encoding)
  )
  parameterStore.setName("parameter_store")
  parameterStore.io.acceptEnable := !running && inputIndex === 0
  parameterStore.io.paramValid := io.paramValid
  parameterStore.io.paramId := io.paramId
  parameterStore.io.paramData := io.paramData
  io.paramReady := parameterStore.io.paramReady

  private def nodeReady(index: Int): Bool = {
    val dependencies = structure.nodes(index).dependencies.map(nodeComplete(_))
    running && !nodeStarted(index) &&
      (if (dependencies.isEmpty) True else dependencies.reduce(_ && _))
  }

  engineSpecs.zipWithIndex.foreach { case (spec, engineIndex) =>
    val configs = spec.nodeIndices.map(index => CnnNodeConfig(ir, structure.nodes(index)))
    val engine = new CnnNodeEngine(
      configs,
      spec.family,
      spec.name,
      ir,
      convMacLanes,
      depthwiseChannelLanes
    )
    engine.setName(s"${spec.name}_controller")
    val candidates = spec.nodeIndices.map(nodeReady)
    val candidateValid = candidates.reduce(_ || _)
    val localWidth = math.max(1, log2Up(spec.nodeIndices.size))
    val candidateLocal = UInt(localWidth bits)
    candidateLocal := 0
    for (index <- candidates.indices.reverse) {
      when(candidates(index))(candidateLocal := index)
    }
    val candidateGlobal =
      if (spec.nodeIndices.size == 1) U(spec.nodeIndices.head, nodeIndexWidth bits)
      else Vec(spec.nodeIndices.map(U(_, nodeIndexWidth bits)))(candidateLocal)
    val activeGlobal = Reg(UInt(nodeIndexWidth bits)) init spec.nodeIndices.head

    engine.io.start := !engine.io.busy && candidateValid
    engine.io.selection := candidateLocal.resized
    when(engine.io.start) {
      activeGlobal := candidateGlobal
      nodeStarted(candidateGlobal) := True
    }
    when(engine.io.done)(nodeComplete(activeGlobal) := True)

    engine.io.activationData0 := arena.read(engine.io.activationAddress0)
    engine.io.activationData1 := arena.read(engine.io.activationAddress1)
    for (lane <- 0 until convMacLanes)
      engine.io.convActivationData(lane) := arena.read(engine.io.convActivationAddress(lane))
    for (channelLane <- 0 until depthwiseChannelLanes; tapLane <- 0 until convMacLanes)
      engine.io.depthwiseActivationData(channelLane)(tapLane) :=
        arena.read(engine.io.depthwiseActivationAddress(channelLane)(tapLane))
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
    engine.io.shiftData := parameterStore.io.readData(parameterPort + 2)(5 downto 0).asUInt
    engine.io.gammaData := parameterStore.io.readData(parameterPort + 3)
    engine.io.betaData := parameterStore.io.readData(parameterPort + 4)
    engine.io.requantMultiplierData := parameterStore.io.readData(parameterPort + 5)
    engine.io.requantShiftData := parameterStore.io.readData(parameterPort + 6)(5 downto 0).asUInt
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
    engine.io.writeReady := arena.write(
      engine.io.writeAddress,
      engine.io.writeData,
      engine.io.writeValid
    )
  }

  io.inputReady := !running && parameterStore.io.full && io.enable && !io.paramValid
  private val inputTransfer = io.inputValid && io.inputReady
  when(inputTransfer) {
    val inputWriteReady = arena.write(
      U(inputBase, 32 bits) + inputIndex,
      io.inputData.resize(32),
      io.inputValid && io.inputReady
    )
    when(io.inputValid && io.inputReady) {
      assert(inputWriteReady, "input loader lost a TensorArena write")
    }
    when(inputIndex === ir.inputElements - 1) {
      inputIndex := 0
      scoreIndex := 0
      running := True
      classPhase := False
      nodeStarted.foreach(_ := False)
      nodeComplete.foreach(_ := False)
    }.otherwise(inputIndex := inputIndex + 1)
  }

  private val scoreSample = arena.read(U(outputBase, 32 bits) + scoreIndex)
  private val argMax = new ArgMax(dataWidth = 32, elements = ir.scoreCount, indexWidth = 16)
  argMax.setName("u_argmax")
  io.scoreValid := running && nodeComplete(outputNode.index) && !classPhase && argMax.io.inputReady
  io.scoreIndex := scoreIndex.resized
  io.scoreData := scoreSample
  argMax.io.inputValid := io.scoreValid && io.scoreReady
  argMax.io.inputData := scoreSample
  argMax.io.outputReady := classPhase && io.classReady
  io.classValid := classPhase && argMax.io.outputValid
  io.classData := argMax.io.outputIndex

  when(io.scoreValid && io.scoreReady) {
    when(scoreIndex === ir.scoreCount - 1)(classPhase := True)
      .otherwise(scoreIndex := scoreIndex + 1)
  }
  when(io.classValid && io.classReady) {
    running := False
    classPhase := False
    inputIndex := 0
    scoreIndex := 0
    nodeStarted.foreach(_ := False)
    nodeComplete.foreach(_ := False)
  }
}
