package accel

import java.nio.file.{Files, Paths}
import compute.array.MatMulEngine
import compute.primitive.PerChannelRequantize
import memory.ParameterStore
import memory.local.{
  BroadcastAddressGenerator,
  MatrixAddressGenerator,
  ReductionAddressGenerator,
  SpatialWindowAddressGenerator,
  TensorArena,
  TensorCoordinateDecoder,
  TensorTransformAddressGenerator
}
import operators.activation.ActivationNode
import operators.cnn.ConvNode
import operators.cnn.LinearNode
import operators.cnn.PoolNode
import operators.matrix.MatMulNode
import operators.normalization.NormalizationNode
import operators.normalization.SoftmaxNode
import operators.reduction.{ArgMax, ReductionNode}
import operators.tensor.TensorNode
import operators.transformer.{EmbeddingNode, GatherNode, RotaryNode}
import spinal.core._

/** Native SpinalHDL implementation of the IR-v6 network controller.
  *
  * The compiler resolves graph topology, tensor lifetimes, shapes, and parameter bindings before
  * elaboration. This module therefore executes a compact table of immutable descriptors. It owns
  * only run-time state: parameter loading, one input transaction, node execution, and result
  * streaming.
  */
final class OpenAccelNetwork(
    ir: NetworkIr,
    arrayRows: Int,
    arrayCols: Int,
    arrayMaxK: Int,
    activationBanks: Int,
    parameterBanks: Int
) extends Component {
  import NetworkOpcode._
  val io = new NetworkInterface
  noIoPrefix()

  // Arithmetic is widened before rounding or saturation so every backend follows the integer
  // rules documented in docs/OPERATOR_INTERFACE.md.
  def ints(xs: Seq[Int]) = Vec(xs.map(v => S(v, 32 bits)))
  def bools(xs: Seq[Boolean]) = Vec(xs.map(Bool(_)))
  def nodes(f: NodeDescriptor => Int) = ints(ir.nodes.map(f))
  def sx(x: SInt) = x.resize(64)
  def roundDiv(x: SInt, d: SInt) = {
    val mag = Mux(x < 0, -x, x).resize(64)
    Mux(x < 0, -((mag + d / 2) / d), (mag + d / 2) / d).resize(64)
  }
  def sat8(x: SInt) = Mux(x > 127, S(127, 32 bits), Mux(x < -128, S(-128, 32 bits), x.resize(32)))
  def isqrt(x: UInt) = {
    var root = U(0, 32 bits)
    for (bit <- 31 to 0 by -1) {
      val trial = (root | (U(1, 32 bits) << bit).resize(32)).resize(32)
      root = Mux((trial * trial) <= x, trial, root).resize(32)
    }
    root
  }

  // Elaboration-time IR becomes constant hardware lookup tables. The generated circuit never
  // parses JSON and does not contain a mutable graph representation.
  val tensorOffsetTable = ints(ir.tensors.map(_.offset))
  val tensorElementTable = ints(ir.tensors.map(_.elements))
  val tensorRankTable = ints(ir.tensors.map(_.rank))
  val tensorDim0Table = ints(ir.tensors.map(_.dimensions(0)))
  val tensorDim1Table = ints(ir.tensors.map(_.dimensions(1)))
  val tensorDim2Table = ints(ir.tensors.map(_.dimensions(2)))
  val tensorDim3Table = ints(ir.tensors.map(_.dimensions(3)))
  val tensorInt32Table = bools(ir.tensors.map(_.int32))
  val nodeOpcodeTable = nodes(_.opcode)
  val nodeInput0Table = nodes(_.input0)
  val nodeInput1Table = nodes(_.input1)
  val nodeOutputTable = nodes(_.output)
  val nodeTransposeATable = bools(ir.nodes.map(_.transposeA))
  val nodeTransposeBTable = bools(ir.nodes.map(_.transposeB))
  val nodeWeightTable = nodes(_.weight)
  val nodeBiasTable = nodes(_.bias)
  val nodeGammaTable = nodes(_.gamma)
  val nodeBetaTable = nodes(_.beta)
  val nodeCosineTable = nodes(_.cosine)
  val nodeSineTable = nodes(_.sine)
  val nodeVocabularySizeTable = nodes(_.vocabularySize)
  val nodeEmbeddingDimTable = nodes(_.embeddingDim)
  val nodeGatherAxisDimensionTable = nodes(_.gatherAxisDimension)
  val nodeGatherInnerSizeTable = nodes(_.gatherInnerSize)
  val nodeGatherIndexCountTable = nodes(_.gatherIndexCount)
  val nodeValueTable = nodes(_.value)
  val nodeMultiplierTable = nodes(_.multiplier)
  val nodeShiftTable = nodes(_.shift)
  val nodeKernelHeightTable = nodes(_.kernelH)
  val nodeKernelWidthTable = nodes(_.kernelW)
  val nodeStrideHeightTable = nodes(_.strideH)
  val nodeStrideWidthTable = nodes(_.strideW)
  val nodeDilationHeightTable = nodes(_.dilationH)
  val nodeDilationWidthTable = nodes(_.dilationW)
  val nodePaddingHeightTable = nodes(_.paddingH)
  val nodePaddingWidthTable = nodes(_.paddingW)
  val nodeConstantTable = nodes(_.constant)
  val nodeGroupsTable = nodes(_.groups)
  val nodeOutputFeaturesTable = nodes(_.outFeatures)
  val nodeParameterTable = nodes(_.parameter)
  val nodeAxisTable = nodes(_.axis)
  val nodeScaleHeightTable = nodes(_.scaleH)
  val nodeScaleWidthTable = nodes(_.scaleW)
  val nodeRequantShiftTable = nodes(_.requantShift)
  val nodeRequantChannelMultiplierTable = nodes(_.requantChannelMultiplier)
  val nodeRequantChannelShiftTable = nodes(_.requantChannelShift)
  val nodeRequantChannelCountTable = nodes(_.requantChannelCount)
  val nodeRequantChannelInnerTable = nodes(_.requantChannelInner)
  val nodeRequantMultiplierTable = nodes(_.requantMultiplier)
  val nodeRequantRightShiftTable = nodes(_.requantRightShift)
  val nodeRequantDivisorTable = nodes(_.requantDivisor)
  val nodePaddingTable = Vector.tabulate(4)(i => nodes(_.padding(i)))
  val nodePermutationTable = Vector.tabulate(4)(i => nodes(_.permutation(i)))
  val nodeStartsTable = Vector.tabulate(4)(i => nodes(_.starts(i)))
  val nodeStepsTable = Vector.tabulate(4)(i => nodes(_.steps(i)))
  val softmaxLut = Vec(ir.softmax.map(v => U(v, 16 bits)))

  // Activations share one compiler-sized arena. Explicit ports keep memory ownership out of the
  // scheduler and form the boundary for later banking or SRAM replacement.
  private val arenaReadPorts = 12
  private val arenaWritePorts = 8
  val arena = new TensorArena(ir.arenaWords, arenaWritePorts, activationBanks)
  private var nextArenaReadPort = 0
  private var nextArenaWritePort = 0
  private def arenaRead(address: UInt): SInt = {
    require(nextArenaReadPort < arenaReadPorts, "TensorArena read-port budget exceeded")
    nextArenaReadPort += 1
    arena.read(address)
  }
  private def arenaWrite(address: UInt, data: SInt): Unit = {
    require(nextArenaWritePort < arenaWritePorts, "TensorArena write-port budget exceeded")
    nextArenaWritePort += 1
    val ready = arena.write(address, data)
    assert(ready, "generic network issued an unaccepted TensorArena write")
  }

  // outputIndex selects an output element; innerIndex walks a reduction dimension, kernel window,
  // or normalized row. Only one complete input sample is active at a time.
  val state = Reg(NetworkState()) init (NetworkState.Input)
  val nodeIndex = Reg(UInt(math.max(1, log2Up(ir.nodes.size)) bits)) init 0
  val inputIndex = Reg(UInt(32 bits)) init 0
  val outputIndex = Reg(UInt(32 bits)) init 0
  val innerIndex = Reg(UInt(32 bits)) init 0
  val accumulator = Reg(SInt(64 bits)) init 0
  val rowSum = Reg(SInt(64 bits)) init 0
  val rowMean = Reg(SInt(64 bits)) init 0
  val variance = Reg(SInt(64 bits)) init 0
  val denominator = Reg(UInt(32 bits)) init 1
  val rowMax = Reg(SInt(32 bits)) init 0
  val exponentialSum = Reg(UInt(64 bits)) init 0
  val gatherIndexValue = Reg(SInt(32 bits)) init 0
  val matrixBatch = Reg(UInt(32 bits)) init 0
  val matrixRowBase = Reg(UInt(32 bits)) init 0
  val matrixColumnBase = Reg(UInt(32 bits)) init 0
  val matrixReductionBase = Reg(UInt(32 bits)) init 0
  val matrixLoadCount = Reg(UInt(32 bits)) init 0
  val matrixOutputCount = Reg(UInt(32 bits)) init 0

  private val parameterReadPorts = 13
  val parameterStore = new ParameterStore(
    ir.parameters.map(_.count),
    ir.parameters.map(_.byteWidth),
    ir.parameters.map(_.signed),
    parameterReadPorts,
    parameterBanks,
    ir.parameters.map(_.encoding)
  )
  parameterStore.setName("parameter_store")
  parameterStore.io.acceptEnable := state === NetworkState.Input && inputIndex === 0
  parameterStore.io.paramValid := io.paramValid
  parameterStore.io.paramId := io.paramId
  parameterStore.io.paramData := io.paramData
  parameterStore.io.readAddress.foreach { address =>
    address := 0
    address.allowOverride
  }
  private var nextParameterReadPort = 0
  private def parameterAt(address: UInt): SInt = {
    require(nextParameterReadPort < parameterReadPorts, "ParameterStore read-port budget exceeded")
    val port = nextParameterReadPort
    nextParameterReadPort += 1
    parameterStore.io.readAddress(port) := address.resized
    parameterStore.io.readData(port)
  }

  // Current-node descriptor lookup and generic rank-1-to-rank-4 coordinate conversion.
  val currentOpcode = nodeOpcodeTable(nodeIndex)
  val primaryTensor = nodeInput0Table(nodeIndex).asUInt.resized
  val secondaryTensor =
    Mux(nodeInput1Table(nodeIndex) >= 0, nodeInput1Table(nodeIndex).asUInt, U(0)).resized
  val outputTensor = nodeOutputTable(nodeIndex).asUInt.resized
  val primaryBase = tensorOffsetTable(primaryTensor).asUInt
  val secondaryBase = tensorOffsetTable(secondaryTensor).asUInt
  val outputBase = tensorOffsetTable(outputTensor).asUInt
  val outputElements = tensorElementTable(outputTensor).asUInt
  val inputElements = tensorElementTable(primaryTensor).asUInt
  val coordinateDecoder = new TensorCoordinateDecoder
  coordinateDecoder.setDefinitionName("TensorCoordinateDecoder")
  coordinateDecoder.io.rank := tensorRankTable(outputTensor).asUInt.resize(3)
  coordinateDecoder.io.dimensions(0) := tensorDim0Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(1) := tensorDim1Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(2) := tensorDim2Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(3) := tensorDim3Table(outputTensor).asUInt
  coordinateDecoder.io.linearIndex := outputIndex
  val outputCoordinates = coordinateDecoder.io.coordinates

  // Operators in one family share a scalar datapath and differ in address generation or the final
  // transform. The compiler has already established a legal topological execution order.
  val dispatcher = new NetworkDispatcher
  dispatcher.setDefinitionName("NetworkDispatcher")
  dispatcher.io.opcode := currentOpcode.asUInt
  val linear = dispatcher.io.linear
  val conv = dispatcher.io.convolution
  val matrix = dispatcher.io.matrix
  val maxPool = currentOpcode === MaxPool
  val avgPool = currentOpcode === AvgPool
  val reduction = dispatcher.io.reduction
  val layerNorm = dispatcher.io.normalization
  val rmsNorm = currentOpcode === RMSNorm
  val rope = currentOpcode === RoPE
  val embedding = currentOpcode === Embedding
  val gather = currentOpcode === Gather
  val broadcastElementwise = currentOpcode === Add || currentOpcode === Multiply ||
    currentOpcode === Maximum || currentOpcode === Minimum
  val zeroCopyView = dispatcher.io.zeroCopy
  val lastDim = UInt(32 bits)
  lastDim := tensorDim0Table(primaryTensor).asUInt
  switch(tensorRankTable(primaryTensor).asUInt) {
    is(U(2))(lastDim := tensorDim1Table(primaryTensor).asUInt)
    is(U(3))(lastDim := tensorDim2Table(primaryTensor).asUInt)
    is(U(4))(lastDim := tensorDim3Table(primaryTensor).asUInt)
  }
  val spatialAddress = new SpatialWindowAddressGenerator
  spatialAddress.setDefinitionName("SpatialWindowAddressGenerator")
  spatialAddress.io.convolution := conv
  spatialAddress.io.inputChannels := tensorDim0Table(primaryTensor).asUInt
  spatialAddress.io.inputRows := tensorDim1Table(primaryTensor).asUInt
  spatialAddress.io.inputColumns := tensorDim2Table(primaryTensor).asUInt
  spatialAddress.io.outputChannels := tensorDim0Table(outputTensor).asUInt
  spatialAddress.io.outputRows := tensorDim1Table(outputTensor).asUInt
  spatialAddress.io.outputColumns := tensorDim2Table(outputTensor).asUInt
  spatialAddress.io.kernelRows := nodeKernelHeightTable(nodeIndex).asUInt
  spatialAddress.io.kernelColumns := nodeKernelWidthTable(nodeIndex).asUInt
  spatialAddress.io.strideRows := nodeStrideHeightTable(nodeIndex).asUInt
  spatialAddress.io.strideColumns := nodeStrideWidthTable(nodeIndex).asUInt
  spatialAddress.io.dilationRows := nodeDilationHeightTable(nodeIndex).asUInt
  spatialAddress.io.dilationColumns := nodeDilationWidthTable(nodeIndex).asUInt
  spatialAddress.io.paddingRows := nodePaddingHeightTable(nodeIndex).asUInt
  spatialAddress.io.paddingColumns := nodePaddingWidthTable(nodeIndex).asUInt
  spatialAddress.io.groups := nodeGroupsTable(nodeIndex).asUInt
  spatialAddress.io.outputIndex := outputIndex
  spatialAddress.io.innerIndex := innerIndex
  val outputChannel = spatialAddress.io.outputChannel
  val convolutionLimit = spatialAddress.io.reductionLength
  val convolutionInputValid = spatialAddress.io.inBounds
  val convAddress = primaryBase + spatialAddress.io.inputOffset
  val matrixAddress = new MatrixAddressGenerator
  matrixAddress.setDefinitionName("MatrixAddressGenerator")
  matrixAddress.io.linear := linear
  matrixAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt.resize(3)
  matrixAddress.io.outputRank := tensorRankTable(outputTensor).asUInt.resize(3)
  matrixAddress.io.transposeA := nodeTransposeATable(nodeIndex)
  matrixAddress.io.transposeB := nodeTransposeBTable(nodeIndex)
  matrixAddress.io.outputFeatures := nodeOutputFeaturesTable(nodeIndex).asUInt
  val matrixDimensionTables = Seq(
    tensorDim0Table,
    tensorDim1Table,
    tensorDim2Table,
    tensorDim3Table
  )
  for (i <- 0 until 4) {
    matrixAddress.io.input0Dimensions(i) := matrixDimensionTables(i)(primaryTensor).asUInt
    matrixAddress.io.input1Dimensions(i) := matrixDimensionTables(i)(secondaryTensor).asUInt
    matrixAddress.io.outputDimensions(i) := matrixDimensionTables(i)(outputTensor).asUInt
  }
  val matrixReductionLength = matrixAddress.io.reductionLength
  val matrixBatches = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    tensorDim0Table(outputTensor).asUInt,
    U(1, 32 bits)
  )
  val matrixTotalRows = Mux(
    linear,
    inputElements / matrixReductionLength,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3,
      tensorDim1Table(outputTensor).asUInt,
      tensorDim0Table(outputTensor).asUInt
    )
  ).resize(32)
  val matrixTotalColumns = Mux(
    linear,
    nodeOutputFeaturesTable(nodeIndex).asUInt,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3,
      tensorDim2Table(outputTensor).asUInt,
      tensorDim1Table(outputTensor).asUInt
    )
  ).resize(32)
  val matrixActiveRows = Mux(
    matrixTotalRows - matrixRowBase < arrayRows,
    matrixTotalRows - matrixRowBase,
    U(arrayRows, 32 bits)
  ).resize(32)
  val matrixActiveColumns = Mux(
    matrixTotalColumns - matrixColumnBase < arrayCols,
    matrixTotalColumns - matrixColumnBase,
    U(arrayCols, 32 bits)
  ).resize(32)
  val matrixReductionBlock =
    if (ir.matrixSparse2of4) (arrayMaxK / 4) * 4 else arrayMaxK
  require(!ir.matrixSparse2of4 || matrixReductionBlock >= 4)
  val matrixActiveReduction = Mux(
    matrixReductionLength - matrixReductionBase < matrixReductionBlock,
    matrixReductionLength - matrixReductionBase,
    U(matrixReductionBlock, 32 bits)
  ).resize(32)
  val matrixOutputColumn =
    (matrixColumnBase + matrixOutputCount % matrixActiveColumns).resize(32)
  val matrixOutputIndex =
    ((matrixBatch * matrixTotalRows + matrixRowBase + matrixOutputCount / matrixActiveColumns) *
      matrixTotalColumns + matrixOutputColumn).resize(32)
  val matrixALogicalOutput = Mux(
    linear,
    (matrixRowBase + matrixLoadCount / matrixActiveReduction) * matrixTotalColumns,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3,
      (matrixBatch * matrixTotalRows + matrixRowBase + matrixLoadCount / matrixActiveReduction) *
        matrixTotalColumns,
      (matrixRowBase + matrixLoadCount / matrixActiveReduction) * matrixTotalColumns
    )
  ).resize(32)
  val matrixBLogicalOutput = Mux(
    linear,
    matrixColumnBase + matrixLoadCount % matrixActiveColumns,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3,
      matrixBatch * matrixTotalRows * matrixTotalColumns + matrixColumnBase +
        matrixLoadCount % matrixActiveColumns,
      matrixColumnBase + matrixLoadCount % matrixActiveColumns
    )
  ).resize(32)
  val matrixALogicalInner =
    (matrixReductionBase + matrixLoadCount % matrixActiveReduction).resize(32)
  val matrixBLogicalInner = (matrixReductionBase +
    (if (ir.matrixSparse2of4) (matrixLoadCount / matrixActiveColumns) << 2
     else matrixLoadCount / matrixActiveColumns)).resize(32)
  matrixAddress.io.outputIndex := Mux(
    state === NetworkState.MatrixLoadB,
    matrixBLogicalOutput,
    matrixALogicalOutput
  )
  matrixAddress.io.innerIndex := Mux(
    state === NetworkState.MatrixLoadB,
    matrixBLogicalInner,
    matrixALogicalInner
  )
  val matrixA = primaryBase + matrixAddress.io.input0Offset
  val matrixB = secondaryBase + matrixAddress.io.input1Offset
  val linearW = nodeWeightTable(nodeIndex).asUInt + matrixAddress.io.weightOffset
  val linearB = nodeBiasTable(nodeIndex).asUInt + Mux(
    state === NetworkState.MatrixOutput,
    matrixOutputColumn,
    matrixAddress.io.biasOffset
  )
  val convW = nodeWeightTable(nodeIndex).asUInt + spatialAddress.io.weightOffset
  val convB = nodeBiasTable(nodeIndex).asUInt + outputChannel
  val macLimit = Mux(linear || matrix, matrixReductionLength, convolutionLimit)
  val macAAddress = Mux(
    state === NetworkState.MatrixOutput,
    outputBase + matrixOutputIndex,
    Mux(linear || matrix, matrixA, convAddress)
  )
  val macBAddress = Mux(linear, linearW, Mux(conv, convW, matrixB))
  val macA =
    Mux(!conv || convolutionInputValid, arenaRead(macAAddress), S(0, 32 bits))
  val macB =
    Mux(matrix, arenaRead(macBAddress), parameterAt(macBAddress))
  val macBias = Mux(matrix, S(0, 32 bits), parameterAt(Mux(linear, linearB, convB)))
  val matrixEngine = new MatMulEngine(
    arrayRows,
    arrayCols,
    arrayMaxK,
    ir.matrixWeightWidth,
    ir.matrixSparse2of4
  )
  matrixEngine.setName("u_matrix_engine")
  matrixEngine.io.cfgValid := state === NetworkState.MatrixConfig
  matrixEngine.io.cfgM := matrixActiveRows.resize(4)
  matrixEngine.io.cfgN := matrixActiveColumns.resize(4)
  matrixEngine.io.cfgK := matrixActiveReduction.resize(7)
  matrixEngine.io.aValid := state === NetworkState.MatrixLoadA
  matrixEngine.io.aData := macA.resize(8)
  matrixEngine.io.bValid := state === NetworkState.MatrixLoadB
  matrixEngine.io.bData := macB.resize(ir.matrixWeightWidth)
  matrixEngine.io.bStorageData := parameterStore.io.readStorageData(0)
  matrixEngine.io.startValid := state === NetworkState.MatrixStart
  matrixEngine.io.cReady := state === NetworkState.MatrixOutput
  val matrixAccumulated = matrixEngine.io.cData.resize(64) + Mux(
    matrixReductionBase === 0,
    Mux(linear, macBias.resize(64), S(0, 64 bits)),
    macA.resize(64)
  )
  val poolLimit = spatialAddress.io.reductionLength
  val poolValid = spatialAddress.io.inBounds
  val poolAddress = primaryBase + spatialAddress.io.inputOffset
  val axis = nodeAxisTable(nodeIndex).asUInt.resize(2)
  val reductionAddress = new ReductionAddressGenerator
  reductionAddress.setDefinitionName("ReductionAddressGenerator")
  reductionAddress.io.globalAverage := currentOpcode === Gap
  reductionAddress.io.inputRank := tensorRankTable(primaryTensor).asUInt.resize(3)
  reductionAddress.io.inputDimensions(0) := tensorDim0Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(1) := tensorDim1Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(2) := tensorDim2Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(3) := tensorDim3Table(primaryTensor).asUInt
  reductionAddress.io.axis := axis
  reductionAddress.io.outputCoordinates := outputCoordinates
  reductionAddress.io.outputIndex := outputIndex
  reductionAddress.io.innerIndex := innerIndex
  val reduceLimit = reductionAddress.io.reductionLength
  val reduceAddress = primaryBase + reductionAddress.io.inputOffset
  val transformAddress = new TensorTransformAddressGenerator
  transformAddress.setDefinitionName("TensorTransformAddressGenerator")
  transformAddress.io.opcode := currentOpcode.asUInt
  transformAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt.resize(3)
  transformAddress.io.input1Rank := tensorRankTable(secondaryTensor).asUInt.resize(3)
  transformAddress.io.outputRank := tensorRankTable(outputTensor).asUInt.resize(3)
  transformAddress.io.outputCoordinates := outputCoordinates
  transformAddress.io.outputIndex := outputIndex
  transformAddress.io.axis := axis
  val dimensionTables = Seq(
    tensorDim0Table,
    tensorDim1Table,
    tensorDim2Table,
    tensorDim3Table
  )
  for (i <- 0 until 4) {
    transformAddress.io.input0Dimensions(i) := dimensionTables(i)(primaryTensor).asUInt
    transformAddress.io.input1Dimensions(i) := dimensionTables(i)(secondaryTensor).asUInt
    transformAddress.io.permutation(i) := nodePermutationTable(i)(nodeIndex).asUInt.resize(2)
    transformAddress.io.starts(i) := nodeStartsTable(i)(nodeIndex).asUInt
    transformAddress.io.steps(i) := nodeStepsTable(i)(nodeIndex).asUInt
  }
  transformAddress.io.paddingTop := nodePaddingTable(0)(nodeIndex).asUInt
  transformAddress.io.paddingLeft := nodePaddingTable(2)(nodeIndex).asUInt
  transformAddress.io.scaleRows := nodeScaleHeightTable(nodeIndex).asUInt
  transformAddress.io.scaleColumns := nodeScaleWidthTable(nodeIndex).asUInt
  val broadcastAddress = new BroadcastAddressGenerator
  broadcastAddress.setDefinitionName("BroadcastAddressGenerator")
  broadcastAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt.resize(3)
  broadcastAddress.io.input1Rank := tensorRankTable(secondaryTensor).asUInt.resize(3)
  broadcastAddress.io.outputRank := tensorRankTable(outputTensor).asUInt.resize(3)
  broadcastAddress.io.outputCoordinates := outputCoordinates
  for (i <- 0 until 4) {
    broadcastAddress.io.input0Dimensions(i) := dimensionTables(i)(primaryTensor).asUInt
    broadcastAddress.io.input1Dimensions(i) := dimensionTables(i)(secondaryTensor).asUInt
  }
  val embeddingDim = nodeEmbeddingDimTable(nodeIndex).asUInt
  val safeEmbeddingDim = Mux(embeddingDim === 0, U(1), embeddingDim)
  val embeddingTokenOffset = outputIndex / safeEmbeddingDim
  val gatherNode = new GatherNode
  gatherNode.setName("u_gather")
  gatherNode.io.outputIndex := outputIndex
  gatherNode.io.indexCount := nodeGatherIndexCountTable(nodeIndex).asUInt.resized
  gatherNode.io.axisDimension := nodeGatherAxisDimensionTable(nodeIndex).asUInt.resized
  gatherNode.io.innerSize := nodeGatherInnerSizeTable(nodeIndex).asUInt.resized
  val regularCopyAddress = Mux(
    transformAddress.io.useSecondary,
    secondaryBase,
    primaryBase
  ) + transformAddress.io.sourceOffset
  val copyAddress = Mux(
    embedding,
    primaryBase + embeddingTokenOffset,
    Mux(gather, primaryBase + gatherNode.io.sourceOffset, regularCopyAddress)
  )
  val copyA =
    Mux(
      currentOpcode === Pad2D && !transformAddress.io.sourceInBounds,
      nodeConstantTable(nodeIndex),
      arenaRead(
        Mux(
          broadcastElementwise,
          primaryBase + broadcastAddress.io.input0Offset,
          copyAddress
        )
      )
    )
  val ropePartnerIndex = outputIndex ^ U(1, 32 bits)
  val copyB = arenaRead(
    Mux(
      rope,
      primaryBase + ropePartnerIndex,
      Mux(
        gather,
        secondaryBase + gatherNode.io.indexOffset,
        Mux(
          broadcastElementwise,
          secondaryBase + broadcastAddress.io.input1Offset,
          secondaryBase + outputIndex
        )
      )
    )
  )
  gatherNode.io.indexValue := gatherIndexValue
  gatherNode.io.sourceValue := copyA
  val gatherResult = gatherNode.io.result
  val batchNormChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)

  // The generic DAG path owns one runtime-selected arithmetic node per operator family. CNN
  // structural/shared mappings are implemented by CnnMappedNetwork and never enter this module.
  val activationNode = new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu)
  activationNode.setName("u_activation")
  activationNode.io.opcode := currentOpcode.asUInt.resized
  activationNode.io.value := copyA
  activationNode.io.parameter := nodeParameterTable(nodeIndex)
  val activationResult = activationNode.io.result

  val poolSample = Mux(
    poolValid,
    arenaRead(poolAddress),
    Mux(avgPool, S(0, 32 bits), S(-128, 32 bits))
  )
  val poolNode = new PoolNode
  poolNode.setName("u_pool")
  poolNode.io.opcode := currentOpcode.asUInt.resized
  poolNode.io.sample := poolSample
  poolNode.io.accumulator := accumulator
  poolNode.io.first := innerIndex === 0
  poolNode.io.divisor := poolLimit.asSInt.resize(64)
  val poolNext = poolNode.io.next
  val poolResult = poolNode.io.result

  val reductionSample = arenaRead(reduceAddress)
  val reductionNode = new ReductionNode
  reductionNode.setName("u_reduction")
  reductionNode.io.opcode := currentOpcode.asUInt.resized
  reductionNode.io.sample := reductionSample
  reductionNode.io.accumulator := accumulator
  reductionNode.io.first := innerIndex === 0
  reductionNode.io.divisor := reduceLimit.asSInt.resize(64)
  val reductionNext = reductionNode.io.next
  val reductionResult = reductionNode.io.result

  val linearNode = new LinearNode(ir.matrixWeightWidth)
  linearNode.setName("u_linear")
  linearNode.io.activation := macA
  linearNode.io.weight := macB
  linearNode.io.bias := macBias
  linearNode.io.accumulator := accumulator
  linearNode.io.first := innerIndex === 0
  val linearNext = linearNode.io.next

  val convolutionNode = new ConvNode
  convolutionNode.setName("u_convolution")
  convolutionNode.io.sample := macA
  convolutionNode.io.weight := macB
  convolutionNode.io.bias := macBias
  convolutionNode.io.accumulator := accumulator
  convolutionNode.io.first := innerIndex === 0
  convolutionNode.io.sampleValid := convolutionInputValid
  val matMulNode = new MatMulNode
  matMulNode.setName("u_matmul")
  matMulNode.io.operandA := macA
  matMulNode.io.operandB := macB
  matMulNode.io.accumulator := accumulator
  matMulNode.io.first := innerIndex === 0
  val macNext = Mux(linear, linearNext, Mux(conv, convolutionNode.io.next, matMulNode.io.next))

  val tensorNode = new TensorNode
  tensorNode.setName("u_tensor")
  val tensorShiftBase = nodeRequantShiftTable(nodeIndex)
  tensorNode.io.opcode := currentOpcode.asUInt.resized
  tensorNode.io.input0 := copyA
  tensorNode.io.input1 := copyB
  tensorNode.io.multiplier := nodeRequantMultiplierTable(nodeIndex)
  tensorNode.io.rightShift := nodeRequantRightShiftTable(nodeIndex).asUInt.resized
  tensorNode.io.divisor := nodeRequantDivisorTable(nodeIndex)
  tensorNode.io.hasShift := tensorShiftBase >= 0
  tensorNode.io.shift := parameterAt(Mux(tensorShiftBase >= 0, tensorShiftBase.asUInt, U(0)))(5 downto 0).asUInt
  val tensorResult = tensorNode.io.result

  val normalizationRowBase = (outputIndex / lastDim) * lastDim
  val normalizationSample = Mux(
    state === NetworkState.LayerNormSum || state === NetworkState.LayerNormVariance,
    arenaRead(primaryBase + normalizationRowBase + innerIndex),
    Mux(state === NetworkState.LayerNormOutput, arenaRead(primaryBase + outputIndex), copyA)
  )
  val normalizationNode = new NormalizationNode
  normalizationNode.setName("u_normalization")
  val gammaBase = nodeGammaTable(nodeIndex)
  val betaBase = nodeBetaTable(nodeIndex)
  val cosineBase = nodeCosineTable(nodeIndex)
  val sineBase = nodeSineTable(nodeIndex)
  val multiplierBase = nodeMultiplierTable(nodeIndex)
  val normalizationBiasBase = nodeBiasTable(nodeIndex)
  val normalizationShiftBase = nodeShiftTable(nodeIndex)
  normalizationNode.io.opcode := currentOpcode.asUInt.resized
  normalizationNode.io.sample := normalizationSample
  normalizationNode.io.accumulator := Mux(state === NetworkState.LayerNormSum, rowSum, variance)
  normalizationNode.io.mean := rowMean
  normalizationNode.io.denominator := denominator
  normalizationNode.io.multiplier := parameterAt(Mux(multiplierBase >= 0, multiplierBase.asUInt + batchNormChannel, U(0)))
  normalizationNode.io.bias := parameterAt(Mux(normalizationBiasBase >= 0, normalizationBiasBase.asUInt + batchNormChannel, U(0)))
  normalizationNode.io.shift := parameterAt(Mux(normalizationShiftBase >= 0, normalizationShiftBase.asUInt + batchNormChannel, U(0)))(5 downto 0).asUInt
  val coefficientIndex = (outputIndex % lastDim) >> 1
  val gammaOrCosineBase = Mux(rope, cosineBase, gammaBase)
  val betaOrSineBase = Mux(rope, sineBase, betaBase)
  val gammaOrCosine = parameterAt(
    Mux(
      gammaOrCosineBase >= 0,
      gammaOrCosineBase.asUInt + Mux(rope, coefficientIndex, outputIndex % lastDim),
      U(0)
    )
  )
  val betaOrSine = parameterAt(
    Mux(
      betaOrSineBase >= 0,
      betaOrSineBase.asUInt + Mux(rope, coefficientIndex, outputIndex % lastDim),
      U(0)
    )
  )
  normalizationNode.io.gamma := gammaOrCosine
  normalizationNode.io.beta := betaOrSine
  val normalizationSumNext = normalizationNode.io.sumNext
  val normalizationVarianceNext = normalizationNode.io.varianceNext
  val normalizationResult = normalizationNode.io.result

  val rotaryNode = new RotaryNode()
  rotaryNode.setName("u_rope")
  rotaryNode.io.inputEven := Mux(outputIndex(0), copyB, copyA).resize(8)
  rotaryNode.io.inputOdd := Mux(outputIndex(0), copyA, copyB).resize(8)
  rotaryNode.io.inputCos := gammaOrCosine.resize(16)
  rotaryNode.io.inputSin := betaOrSine.resize(16)
  val rotaryResult = Mux(outputIndex(0), rotaryNode.io.outputOdd, rotaryNode.io.outputEven).resize(64)

  val embeddingWeightAddress = nodeWeightTable(nodeIndex).asUInt +
    copyA(7 downto 0).asUInt * embeddingDim + outputIndex % safeEmbeddingDim
  val embeddingNode = new EmbeddingNode
  embeddingNode.setName("u_embedding")
  embeddingNode.io.tokenId := copyA(7 downto 0).asUInt
  embeddingNode.io.vocabularySize := nodeVocabularySizeTable(nodeIndex).asUInt.resize(16)
  embeddingNode.io.tableValue := parameterAt(embeddingWeightAddress).resize(32)
  val embeddingResult = embeddingNode.io.result

  val softmaxRowBase = (outputIndex / lastDim) * lastDim
  val softmaxSample = Mux(
    state === NetworkState.SoftmaxOutput,
    arenaRead(primaryBase + outputIndex),
    arenaRead(primaryBase + softmaxRowBase + innerIndex)
  )
  val softmaxDifference =
    Mux(rowMax - softmaxSample > 255, U(255), (rowMax - softmaxSample).asUInt).resize(8)
  val softmaxMaskIndex = Mux(
    state === NetworkState.SoftmaxOutput,
    outputIndex,
    softmaxRowBase + innerIndex
  )
  val softmaxEnabled =
    Mux(currentOpcode === MaskedSoftmax, arenaRead(secondaryBase + softmaxMaskIndex) =/= 0, True)
  val softmaxNode = new SoftmaxNode
  softmaxNode.setName("u_softmax")
  softmaxNode.io.sample := softmaxSample
  softmaxNode.io.rowMaximum := rowMax
  softmaxNode.io.first := innerIndex === 0
  softmaxNode.io.enabled := softmaxEnabled
  softmaxNode.io.exponential := softmaxLut(softmaxDifference)
  softmaxNode.io.exponentialSum := exponentialSum
  val softmaxMaximumNext = softmaxNode.io.maximumNext
  val softmaxSumNext = softmaxNode.io.sumNext
  val softmaxProbability = softmaxNode.io.probability

  val executionCounter = new ExecutionCounter
  executionCounter.setDefinitionName("ExecutionCounter")
  executionCounter.io.outputIndex := outputIndex
  executionCounter.io.innerIndex := innerIndex
  executionCounter.io.outputLimit := Mux(
    state === NetworkState.Score,
    U(ir.scoreCount, 32 bits),
    outputElements
  )
  executionCounter.io.innerLimit := Mux(
    state === NetworkState.Mac,
    macLimit,
    Mux(
      state === NetworkState.Pool,
      poolLimit,
      Mux(state === NetworkState.Reduce, reduceLimit, lastDim)
    )
  )
  executionCounter.io.rowLength := lastDim

  // Parameter traffic has priority over image traffic, avoiding ambiguous same-cycle transfers.
  // Score and class state advance only when their consumers assert ready.
  io.paramReady := parameterStore.io.paramReady
  io.inputReady := state === NetworkState.Input && parameterStore.io.full && io.enable && !io.paramValid
  val argMax = new ArgMax(dataWidth = 32, elements = ir.scoreCount, indexWidth = 16)
  argMax.setName("u_argmax")
  val scoreSample = arenaRead(ir.tensors(ir.outputTensor).offset + outputIndex)
  io.scoreValid := state === NetworkState.Score && argMax.io.inputReady
  io.scoreIndex := outputIndex.resized
  io.scoreData := scoreSample
  argMax.io.inputValid := io.scoreValid && io.scoreReady
  argMax.io.inputData := scoreSample
  io.classValid := state === NetworkState.Classification && argMax.io.outputValid
  io.classData := argMax.io.outputIndex
  argMax.io.outputReady := state === NetworkState.Classification && io.classReady

  // Common completion and requantization helpers keep every operator family bit-exact.
  def finishNode() = {
    outputIndex := 0
    innerIndex := 0
    accumulator := 0
    rowSum := 0
    when(nodeIndex === ir.nodes.size - 1) {
      state := NetworkState.Score
    }.otherwise {
      nodeIndex := nodeIndex + 1
      state := NetworkState.Dispatch
    }
  }
  def writeResult(x: SInt) =
    arenaWrite(
      (outputBase + outputIndex).resized,
      Mux(tensorInt32Table(outputTensor), x.resize(32), sat8(x))
    )
  def requant(x: SInt) = {
    val shift = nodeRequantShiftTable(nodeIndex)
    val a = roundDiv(
      x,
      (U(1, 64 bits) << parameterAt(Mux(shift >= 0, shift.asUInt, U(0)))(5 downto 0).asUInt).asSInt
    )
    val b = roundDiv(
      (x * nodeRequantMultiplierTable(nodeIndex)).resize(64),
      (U(1, 64 bits) << nodeRequantRightShiftTable(nodeIndex).asUInt(5 downto 0)).asSInt
    )
    val c = roundDiv(x, nodeRequantDivisorTable(nodeIndex).resize(64))
    val channelMultiplierBase = nodeRequantChannelMultiplierTable(nodeIndex)
    val channelShiftBase = nodeRequantChannelShiftTable(nodeIndex)
    val requantOutputIndex = Mux(state === NetworkState.MatrixOutput, matrixOutputIndex, outputIndex)
    val channelCount = nodeRequantChannelCountTable(nodeIndex).asUInt
    val channelInner = nodeRequantChannelInnerTable(nodeIndex).asUInt
    val channelIndex = Mux(
      channelCount > 0,
      (requantOutputIndex / channelInner) % channelCount,
      U(0, 32 bits)
    )
    val channelMultiplier = parameterAt(
      Mux(channelMultiplierBase >= 0, channelMultiplierBase.asUInt + channelIndex, U(0))
    )
    val channelShift = parameterAt(
      Mux(channelShiftBase >= 0, channelShiftBase.asUInt + channelIndex, U(0))
    )
    val perChannel = new PerChannelRequantize(dataWidth = 8, accWidth = 64)
    perChannel.setName("u_per_channel_requantize")
    perChannel.io.value := x.resize(64)
    perChannel.io.multiplier := channelMultiplier.resize(32)
    perChannel.io.shift := channelShift(5 downto 0).asUInt
    Mux(
      shift >= 0,
      a,
      Mux(
        channelMultiplierBase >= 0,
        perChannel.io.result.resize(64),
        Mux(
          nodeRequantMultiplierTable(nodeIndex) > 0,
          b,
          Mux(nodeRequantDivisorTable(nodeIndex) > 0, c, x)
        )
      )
    )
  }
  val executionValue = Mux(state === NetworkState.MatrixOutput, matrixAccumulated, macNext)
  val requantSource = Mux(state === NetworkState.Copy, copyA.resize(64), executionValue)
  val requantizedExecutionValue = requant(requantSource)

  // Exactly one phase is active per cycle: load, dispatch, execute, or stream results.
  when(state === NetworkState.Input) {
    when(io.inputValid && io.inputReady) {
      arenaWrite(ir.tensors.head.offset + inputIndex, io.inputData.resize(32))
      when(inputIndex === ir.inputElements - 1) {
        inputIndex := 0
        nodeIndex := 0
        state := NetworkState.Dispatch
      }.otherwise(inputIndex := inputIndex + 1)
    }
  }
    .elsewhen(state === NetworkState.Dispatch) {
      outputIndex := 0
      innerIndex := 0
      accumulator := 0
      rowSum := 0
      rowMean := 0
      variance := 0
      matrixBatch := 0
      matrixRowBase := 0
      matrixColumnBase := 0
      matrixReductionBase := 0
      matrixLoadCount := 0
      matrixOutputCount := 0
      when(linear || matrix)(state := NetworkState.MatrixConfig)
        .elsewhen(conv)(state := NetworkState.Mac)
        .elsewhen(dispatcher.io.pooling)(state := NetworkState.Pool)
        .elsewhen(reduction)(state := NetworkState.Reduce)
        .elsewhen(layerNorm)(
          state := Mux(rmsNorm, NetworkState.LayerNormVariance, NetworkState.LayerNormSum)
        )
      .elsewhen(dispatcher.io.softmax)(state := NetworkState.SoftmaxMax)
      .elsewhen(gather)(state := NetworkState.GatherIndex)
      .elsewhen(zeroCopyView)(finishNode())
      .otherwise(state := NetworkState.Copy)
    }
    .elsewhen(state === NetworkState.GatherIndex) {
      gatherIndexValue := copyB
      state := NetworkState.Copy
    }
    .elsewhen(state === NetworkState.MatrixConfig) {
      when(matrixEngine.io.cfgReady) {
        matrixLoadCount := 0
        state := NetworkState.MatrixLoadA
      }
    }
    .elsewhen(state === NetworkState.MatrixLoadA) {
      when(matrixEngine.io.aReady) {
        when(matrixLoadCount === matrixActiveRows * matrixActiveReduction - 1) {
          matrixLoadCount := 0
          state := NetworkState.MatrixLoadB
        }.otherwise(matrixLoadCount := matrixLoadCount + 1)
      }
    }
    .elsewhen(state === NetworkState.MatrixLoadB) {
      when(matrixEngine.io.bReady) {
        val matrixBElements =
          if (ir.matrixSparse2of4) (matrixActiveReduction >> 2) * matrixActiveColumns
          else matrixActiveReduction * matrixActiveColumns
        when(matrixLoadCount === matrixBElements - 1) {
          matrixLoadCount := 0
          state := NetworkState.MatrixStart
        }.otherwise(matrixLoadCount := matrixLoadCount + 1)
      }
    }
    .elsewhen(state === NetworkState.MatrixStart) {
      when(matrixEngine.io.startReady) {
        matrixOutputCount := 0
        state := NetworkState.MatrixOutput
      }
    }
    .elsewhen(state === NetworkState.MatrixOutput) {
      when(matrixEngine.io.cValid) {
        val finalReductionBlock =
          matrixReductionBase + matrixActiveReduction === matrixReductionLength
        arenaWrite(
          (outputBase + matrixOutputIndex).resized,
          Mux(
            finalReductionBlock,
            Mux(
              tensorInt32Table(outputTensor),
              requantizedExecutionValue.resize(32),
              sat8(requantizedExecutionValue)
            ),
            matrixAccumulated.resize(32)
          )
        )
        when(matrixOutputCount === matrixActiveRows * matrixActiveColumns - 1) {
          matrixOutputCount := 0
          when(matrixReductionBase + matrixActiveReduction < matrixReductionLength) {
            matrixReductionBase := matrixReductionBase + matrixActiveReduction
            state := NetworkState.MatrixConfig
          }.elsewhen(matrixColumnBase + matrixActiveColumns < matrixTotalColumns) {
            matrixReductionBase := 0
            matrixColumnBase := matrixColumnBase + matrixActiveColumns
            state := NetworkState.MatrixConfig
          }.elsewhen(matrixRowBase + matrixActiveRows < matrixTotalRows) {
            matrixReductionBase := 0
            matrixColumnBase := 0
            matrixRowBase := matrixRowBase + matrixActiveRows
            state := NetworkState.MatrixConfig
          }.elsewhen(matrixBatch + 1 < matrixBatches) {
            matrixReductionBase := 0
            matrixColumnBase := 0
            matrixRowBase := 0
            matrixBatch := matrixBatch + 1
            state := NetworkState.MatrixConfig
          }.otherwise(finishNode())
        }.otherwise(matrixOutputCount := matrixOutputCount + 1)
      }
    }
    .elsewhen(state === NetworkState.Mac) {
      when(executionCounter.io.innerLast) {
        writeResult(requantizedExecutionValue)
        innerIndex := 0
        accumulator := 0
        when(executionCounter.io.outputLast)(finishNode()).otherwise(
          outputIndex := executionCounter.io.nextOutput
        )
      }.otherwise {
        accumulator := macNext
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.Copy) {
      val transformed = SInt(64 bits)
      transformed := tensorResult
      when(
        currentOpcode === Relu || currentOpcode === Relu6 || currentOpcode === Leaky ||
          currentOpcode === HardSwish || currentOpcode === Gelu || currentOpcode === Sigmoid ||
          currentOpcode === Tanh || currentOpcode === Silu
      )(transformed := activationResult)
      switch(currentOpcode) {
        is(ParameterAdd) {
          transformed := copyA.resize(64) + parameterAt(
            nodeValueTable(nodeIndex).asUInt + outputIndex
          ).resize(64)
        }
      is(BatchNorm) {
        transformed := normalizationResult
      }
      is(RoPE) {
        transformed := rotaryResult
      }
      is(Embedding) {
        transformed := embeddingResult
      }
      is(Gather) {
        transformed := gatherResult
      }
      }
      when(nodeRequantChannelMultiplierTable(nodeIndex) >= 0) {
        transformed := requantizedExecutionValue
      }
      writeResult(transformed)
      when(executionCounter.io.outputLast)(finishNode()).otherwise {
        outputIndex := executionCounter.io.nextOutput
        when(gather)(state := NetworkState.GatherIndex)
      }
    }
    .elsewhen(state === NetworkState.Pool) {
      when(executionCounter.io.innerLast) {
        writeResult(poolResult)
        innerIndex := 0
        accumulator := 0
        when(executionCounter.io.outputLast)(finishNode()).otherwise(
          outputIndex := executionCounter.io.nextOutput
        )
      }.otherwise {
        accumulator := poolNext
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.Reduce) {
      when(executionCounter.io.innerLast) {
        writeResult(reductionResult)
        innerIndex := 0
        accumulator := 0
        when(executionCounter.io.outputLast)(finishNode()).otherwise(
          outputIndex := executionCounter.io.nextOutput
        )
      }.otherwise {
        accumulator := reductionNext
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.LayerNormSum) {
      val next = normalizationSumNext
      when(executionCounter.io.innerLast) {
        rowMean := next / lastDim.asSInt.resize(64)
        rowSum := 0
        variance := 0
        innerIndex := 0
        state := NetworkState.LayerNormVariance
      }.otherwise {
        rowSum := next
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.LayerNormVariance) {
      val next = normalizationVarianceNext
      when(executionCounter.io.innerLast) {
        val root = isqrt((next / lastDim.asSInt.resize(64)).asUInt)
        denominator := Mux(root === 0, U(1, 32 bits), root).resize(32)
        innerIndex := 0
        state := NetworkState.LayerNormOutput
      }.otherwise {
        variance := next
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.LayerNormOutput) {
      writeResult(normalizationResult)
      when(executionCounter.io.outputLast)(finishNode())
        .elsewhen(executionCounter.io.rowLast) {
          outputIndex := executionCounter.io.nextOutput
          innerIndex := 0
          rowSum := 0
          rowMean := 0
          variance := 0
          state := Mux(rmsNorm, NetworkState.LayerNormVariance, NetworkState.LayerNormSum)
        }
        .otherwise(outputIndex := executionCounter.io.nextOutput)
    }
    .elsewhen(state === NetworkState.SoftmaxMax) {
      rowMax := softmaxMaximumNext
      when(executionCounter.io.innerLast) {
        innerIndex := 0
        exponentialSum := 0
        state := NetworkState.SoftmaxSum
      }
        .otherwise(innerIndex := executionCounter.io.nextInner)
    }
    .elsewhen(state === NetworkState.SoftmaxSum) {
      exponentialSum := softmaxSumNext
      when(executionCounter.io.innerLast) {
        innerIndex := 0
        state := NetworkState.SoftmaxOutput
      }.otherwise {
        innerIndex := executionCounter.io.nextInner
      }
    }
    .elsewhen(state === NetworkState.SoftmaxOutput) {
      arenaWrite(
        (outputBase + outputIndex).resized,
        softmaxProbability
      )
      when(executionCounter.io.outputLast)(finishNode())
        .elsewhen(executionCounter.io.rowLast) {
          outputIndex := executionCounter.io.nextOutput
          innerIndex := 0
          state := NetworkState.SoftmaxMax
        }
        .otherwise(outputIndex := executionCounter.io.nextOutput)
    }
    .elsewhen(state === NetworkState.Score) {
      when(io.scoreValid && io.scoreReady) {
        when(executionCounter.io.outputLast) {
          state := NetworkState.Classification
        }.otherwise(outputIndex := executionCounter.io.nextOutput)
      }
    }
    .elsewhen(state === NetworkState.Classification) {
      when(io.classValid && io.classReady) {
        state := NetworkState.Input
        inputIndex := 0
      }
    }

  require(nextArenaReadPort == arenaReadPorts, "TensorArena read-port budget is stale")
  require(nextArenaWritePort == arenaWritePorts, "TensorArena write-port budget is stale")

}
object OpenAccelNetworkGen {
  def main(args: Array[String]): Unit = {
    require(args.length >= 8)
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val ir = NetworkIr.load(Paths.get(args(1)).toAbsolutePath)
    val arrayRows = args(3).toInt
    val arrayCols = args(4).toInt
    val arrayMaxK = args(5).toInt
    val activationBanks = args(6).toInt
    val parameterBanks = args(7).toInt
    SpinalConfig(
      targetDirectory = target.toString,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(
      new OpenAccelNetwork(
        ir,
        arrayRows,
        arrayCols,
        arrayMaxK,
        activationBanks,
        parameterBanks
      )
    )
  }
}
