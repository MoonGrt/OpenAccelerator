package accel

import chisel3._
import chisel3.util._
import compute.array.MatMulEngine
import compute.primitive.PerChannelRequantize
import java.nio.file.{Files, Paths}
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

/** Native Chisel implementation of the IR-v6 network controller.
  *
  * The compiler resolves graph topology, tensor lifetimes, shapes, and parameter bindings before
  * elaboration. This module therefore executes a compact table of immutable descriptors. It owns
  * only run-time state: parameter loading, one input transaction, node execution, and result
  * streaming.
  */
private final class OpenAccelNetworkCore(
    ir: NetworkIr,
    arrayRows: Int,
    arrayCols: Int,
    arrayMaxK: Int,
    activationBanks: Int,
    parameterBanks: Int
) extends Module {
  import NetworkOpcode._
  import NetworkState._
  val io = IO(new NetworkInterface)

  // Arithmetic is widened before rounding or saturation so every backend follows the integer
  // rules documented in docs/OPERATOR_INTERFACE.md.
  private def ints(xs: Seq[Int]) = VecInit(xs.map(_.S(32.W)))
  private def bools(xs: Seq[Boolean]) = VecInit(xs.map(_.B))
  private def nodes(f: NodeDescriptor => Int) = ints(ir.nodes.map(f))
  private def s64(x: SInt) = x.pad(64)
  private def roundDiv(x: SInt, d: SInt): SInt = {
    val m = Mux(x < 0.S, -x, x)
    Mux(x < 0.S, -((m + d / 2.S) / d), (m + d / 2.S) / d)
  }
  private def sat8(x: SInt) =
    Mux(x > 127.S, 127.S(32.W), Mux(x < -128.S, -128.S(32.W), x(31, 0).asSInt))
  private def isqrt(x: UInt): UInt = {
    var root = 0.U(32.W)
    for (bit <- 31 to 0 by -1) {
      val trial = root | (1.U(32.W) << bit)
      root = Mux(trial * trial <= x, trial, root)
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
  val softmaxLut = VecInit(ir.softmax.map(_.U(16.W)))

  // Activations share one compiler-sized arena. Explicit ports keep memory ownership out of the
  // scheduler and form the boundary for later banking or SRAM replacement.
  private val arenaReadPorts = 12
  private val arenaWritePorts = 8
  private val arenaAddressWidth = math.max(1, log2Ceil(ir.arenaWords))
  val arena = Module(
    new TensorArena(ir.arenaWords, arenaReadPorts, arenaWritePorts, activationBanks)
  )
  arena.suggestName("tensor_arena")
  arena.io.readAddress.foreach(_ := 0.U)
  arena.io.writeValid.foreach(_ := false.B)
  arena.io.writeAddress.foreach(_ := 0.U)
  arena.io.writeData.foreach(_ := 0.S)
  private var nextArenaReadPort = 0
  private var nextArenaWritePort = 0
  private def arenaAddress(address: UInt): UInt = address.pad(arenaAddressWidth)(arenaAddressWidth - 1, 0)
  private def arenaRead(address: UInt): SInt = {
    require(nextArenaReadPort < arenaReadPorts, "TensorArena read-port budget exceeded")
    val port = nextArenaReadPort
    nextArenaReadPort += 1
    arena.io.readAddress(port) := arenaAddress(address)
    arena.io.readData(port)
  }
  private def arenaWrite(address: UInt, data: SInt): Unit = {
    require(nextArenaWritePort < arenaWritePorts, "TensorArena write-port budget exceeded")
    val port = nextArenaWritePort
    nextArenaWritePort += 1
    arena.io.writeValid(port) := true.B
    arena.io.writeAddress(port) := arenaAddress(address)
    arena.io.writeData(port) := data
    assert(arena.io.writeReady(port), "generic network issued an unaccepted TensorArena write")
  }

  // outputIndex selects an output element; innerIndex walks a reduction dimension, kernel window,
  // or normalized row. Only one complete input sample is active at a time.
  val state = RegInit(Input)
  val nodeIndex = RegInit(0.U(math.max(1, log2Ceil(ir.nodes.size)).W))
  val inputIndex = RegInit(0.U(32.W))
  val outputIndex = RegInit(0.U(32.W))
  val innerIndex = RegInit(0.U(32.W))
  val accumulator = RegInit(0.S(64.W))
  val rowSum = RegInit(0.S(64.W))
  val rowMean = RegInit(0.S(64.W))
  val variance = RegInit(0.S(64.W))
  val denominator = RegInit(1.U(32.W))
  val rowMax = RegInit(0.S(32.W))
  val exponentialSum = RegInit(0.U(64.W))
  val gatherIndexValue = RegInit(0.S(32.W))
  val matrixBatch = RegInit(0.U(32.W))
  val matrixRowBase = RegInit(0.U(32.W))
  val matrixColumnBase = RegInit(0.U(32.W))
  val matrixReductionBase = RegInit(0.U(32.W))
  val matrixLoadCount = RegInit(0.U(32.W))
  val matrixOutputCount = RegInit(0.U(32.W))

  private val parameterReadPorts = 13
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
  parameterStore.io.acceptEnable := state === Input && inputIndex === 0.U
  parameterStore.io.paramValid := io.paramValid
  parameterStore.io.paramId := io.paramId
  parameterStore.io.paramData := io.paramData
  parameterStore.io.readAddress.foreach(_ := 0.U)
  private var nextParameterReadPort = 0
  private def parameterAt(address: UInt): SInt = {
    require(nextParameterReadPort < parameterReadPorts, "ParameterStore read-port budget exceeded")
    val port = nextParameterReadPort
    nextParameterReadPort += 1
    parameterStore.io.readAddress(port) := address
    parameterStore.io.readData(port)
  }

  // Current-node descriptor lookup and generic rank-1-to-rank-4 coordinate conversion.
  private val tensorIdWidth = math.max(1, log2Ceil(ir.tensors.size))
  val currentOpcode = nodeOpcodeTable(nodeIndex)
  val primaryTensor = nodeInput0Table(nodeIndex).asUInt(tensorIdWidth - 1, 0)
  val secondaryTensor =
    Mux(nodeInput1Table(nodeIndex) >= 0.S, nodeInput1Table(nodeIndex).asUInt, 0.U)(
      tensorIdWidth - 1,
      0
    )
  val outputTensor = nodeOutputTable(nodeIndex).asUInt(tensorIdWidth - 1, 0)
  val primaryBase = tensorOffsetTable(primaryTensor).asUInt
  val secondaryBase = tensorOffsetTable(secondaryTensor).asUInt
  val outputBase = tensorOffsetTable(outputTensor).asUInt
  val outputElements = tensorElementTable(outputTensor).asUInt
  val inputElements = tensorElementTable(primaryTensor).asUInt
  val coordinateDecoder = Module(new TensorCoordinateDecoder)
  coordinateDecoder.suggestName("output_coordinate_decoder")
  coordinateDecoder.io.rank := tensorRankTable(outputTensor).asUInt(2, 0)
  coordinateDecoder.io.dimensions(0) := tensorDim0Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(1) := tensorDim1Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(2) := tensorDim2Table(outputTensor).asUInt
  coordinateDecoder.io.dimensions(3) := tensorDim3Table(outputTensor).asUInt
  coordinateDecoder.io.linearIndex := outputIndex
  val outputCoordinates = coordinateDecoder.io.coordinates

  // Operators in one family share a scalar datapath and differ in address generation or the final
  // transform. The compiler has already established a legal topological execution order.
  val dispatcher = Module(new NetworkDispatcher)
  dispatcher.suggestName("network_dispatcher")
  dispatcher.io.opcode := currentOpcode.asUInt
  val linear = dispatcher.io.linear
  val conv = dispatcher.io.convolution
  val matrix = dispatcher.io.matrix
  val maxPool = currentOpcode === MaxPool.S
  val avgPool = currentOpcode === AvgPool.S
  val reduction = dispatcher.io.reduction
  val layerNorm = dispatcher.io.normalization
  val rmsNorm = currentOpcode === RMSNorm.S
  val rope = currentOpcode === RoPE.S
  val embedding = currentOpcode === Embedding.S
  val gather = currentOpcode === Gather.S
  val broadcastElementwise = Seq(Add, Multiply, Maximum, Minimum)
    .map(opcode => currentOpcode === opcode.S)
    .reduce(_ || _)
  val zeroCopyView = dispatcher.io.zeroCopy
  val lastDim =
    MuxLookup(tensorRankTable(primaryTensor).asUInt, tensorDim0Table(primaryTensor).asUInt)(
      Seq(
        2.U -> tensorDim1Table(primaryTensor).asUInt,
        3.U -> tensorDim2Table(primaryTensor).asUInt,
        4.U -> tensorDim3Table(primaryTensor).asUInt
      )
    )
  val spatialAddress = Module(new SpatialWindowAddressGenerator)
  spatialAddress.suggestName("spatial_window_address_generator")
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
  val convInner = spatialAddress.io.reductionLength
  val convInBounds = spatialAddress.io.inBounds
  val convAddress = primaryBase + spatialAddress.io.inputOffset
  val matrixAddress = Module(new MatrixAddressGenerator)
  matrixAddress.suggestName("matrix_address_generator")
  matrixAddress.io.linear := linear
  matrixAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt(2, 0)
  matrixAddress.io.outputRank := tensorRankTable(outputTensor).asUInt(2, 0)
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
  private val matrixReductionLength = matrixAddress.io.reductionLength
  private val matrixBatches = Mux(
    tensorRankTable(outputTensor).asUInt === 3.U,
    tensorDim0Table(outputTensor).asUInt,
    1.U
  )
  private val matrixTotalRows = Mux(
    linear,
    inputElements / matrixReductionLength,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      tensorDim1Table(outputTensor).asUInt,
      tensorDim0Table(outputTensor).asUInt
    )
  )
  private val matrixTotalColumns = Mux(
    linear,
    nodeOutputFeaturesTable(nodeIndex).asUInt,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      tensorDim2Table(outputTensor).asUInt,
      tensorDim1Table(outputTensor).asUInt
    )
  )
  private val matrixActiveRows = Mux(
    matrixTotalRows - matrixRowBase < arrayRows.U,
    matrixTotalRows - matrixRowBase,
    arrayRows.U
  )
  private val matrixActiveColumns = Mux(
    matrixTotalColumns - matrixColumnBase < arrayCols.U,
    matrixTotalColumns - matrixColumnBase,
    arrayCols.U
  )
  private val matrixReductionBlock =
    if (ir.matrixSparse2of4) (arrayMaxK / 4) * 4 else arrayMaxK
  require(!ir.matrixSparse2of4 || matrixReductionBlock >= 4)
  private val matrixActiveReduction = Mux(
    matrixReductionLength - matrixReductionBase < matrixReductionBlock.U,
    matrixReductionLength - matrixReductionBase,
    matrixReductionBlock.U
  )
  private val matrixOutputColumn = matrixColumnBase + matrixOutputCount % matrixActiveColumns
  private val matrixOutputIndex =
    (matrixBatch * matrixTotalRows + matrixRowBase + matrixOutputCount / matrixActiveColumns) *
      matrixTotalColumns + matrixOutputColumn
  private val matrixALogicalOutput = Mux(
    linear,
    (matrixRowBase + matrixLoadCount / matrixActiveReduction) * matrixTotalColumns,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      (matrixBatch * matrixTotalRows + matrixRowBase + matrixLoadCount / matrixActiveReduction) *
        matrixTotalColumns,
      (matrixRowBase + matrixLoadCount / matrixActiveReduction) * matrixTotalColumns
    )
  )
  private val matrixBLogicalOutput = Mux(
    linear,
    matrixColumnBase + matrixLoadCount % matrixActiveColumns,
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      matrixBatch * matrixTotalRows * matrixTotalColumns + matrixColumnBase +
        matrixLoadCount % matrixActiveColumns,
      matrixColumnBase + matrixLoadCount % matrixActiveColumns
    )
  )
  private val matrixALogicalInner =
    matrixReductionBase + matrixLoadCount % matrixActiveReduction
  private val matrixBLogicalInner = matrixReductionBase +
    (if (ir.matrixSparse2of4) (matrixLoadCount / matrixActiveColumns) << 2
     else matrixLoadCount / matrixActiveColumns)
  matrixAddress.io.outputIndex := Mux(
    state === MatrixLoadB,
    matrixBLogicalOutput,
    matrixALogicalOutput
  )
  matrixAddress.io.innerIndex := Mux(
    state === MatrixLoadB,
    matrixBLogicalInner,
    matrixALogicalInner
  )
  val matrixA = primaryBase + matrixAddress.io.input0Offset
  val matrixB = secondaryBase + matrixAddress.io.input1Offset
  val linearW = nodeWeightTable(nodeIndex).asUInt + matrixAddress.io.weightOffset
  val linearB = nodeBiasTable(nodeIndex).asUInt + Mux(
    state === MatrixOutput,
    matrixOutputColumn,
    matrixAddress.io.biasOffset
  )
  val convW = nodeWeightTable(nodeIndex).asUInt + spatialAddress.io.weightOffset
  val convB = nodeBiasTable(nodeIndex).asUInt + outputChannel
  val macLimit = Mux(linear || matrix, matrixReductionLength, convInner)
  val macAAddress = Mux(
    state === MatrixOutput,
    outputBase + matrixOutputIndex,
    Mux(linear || matrix, matrixA, convAddress)
  )
  val macBAddress = Mux(linear, linearW, Mux(conv, convW, matrixB))
  val macA = Mux(!conv || convInBounds, arenaRead(macAAddress), 0.S)
  val macB = Mux(matrix, arenaRead(macBAddress), parameterAt(macBAddress))
  val macBias = Mux(matrix, 0.S, parameterAt(Mux(linear, linearB, convB)))
  val matrixEngine = Module(
    new MatMulEngine(
      arrayRows,
      arrayCols,
      arrayMaxK,
      ir.matrixWeightWidth,
      ir.matrixSparse2of4
    )
  )
  matrixEngine.suggestName("u_matrix_engine")
  matrixEngine.clk := clock
  matrixEngine.reset := reset.asBool
  matrixEngine.cfg_valid := state === MatrixConfig
  matrixEngine.cfg_m := matrixActiveRows(3, 0)
  matrixEngine.cfg_n := matrixActiveColumns(3, 0)
  matrixEngine.cfg_k := matrixActiveReduction(6, 0)
  matrixEngine.a_valid := state === MatrixLoadA
  matrixEngine.a_data := macA(7, 0).asSInt
  matrixEngine.b_valid := state === MatrixLoadB
  matrixEngine.b_data := macB(ir.matrixWeightWidth - 1, 0).asSInt
  matrixEngine.b_storage_data := parameterStore.io.readStorageData(0)
  matrixEngine.start_valid := state === MatrixStart
  matrixEngine.c_ready := state === MatrixOutput
  private val matrixAccumulated = matrixEngine.c_data.pad(64) + Mux(
    matrixReductionBase === 0.U,
    Mux(linear, macBias.pad(64), 0.S(64.W)),
    macA.pad(64)
  )
  val poolLimit = spatialAddress.io.reductionLength
  val poolInBounds = spatialAddress.io.inBounds
  val poolAddress = primaryBase + spatialAddress.io.inputOffset
  val axis = nodeAxisTable(nodeIndex).asUInt
  val axis4 = axis(1, 0)
  val reductionAddress = Module(new ReductionAddressGenerator)
  reductionAddress.suggestName("reduction_address_generator")
  reductionAddress.io.globalAverage := currentOpcode === Gap.S
  reductionAddress.io.inputRank := tensorRankTable(primaryTensor).asUInt(2, 0)
  reductionAddress.io.inputDimensions(0) := tensorDim0Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(1) := tensorDim1Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(2) := tensorDim2Table(primaryTensor).asUInt
  reductionAddress.io.inputDimensions(3) := tensorDim3Table(primaryTensor).asUInt
  reductionAddress.io.axis := axis4
  reductionAddress.io.outputCoordinates := outputCoordinates
  reductionAddress.io.outputIndex := outputIndex
  reductionAddress.io.innerIndex := innerIndex
  val reduceLimit = reductionAddress.io.reductionLength
  val reduceAddress = primaryBase + reductionAddress.io.inputOffset
  val transformAddress = Module(new TensorTransformAddressGenerator)
  transformAddress.suggestName("tensor_transform_address_generator")
  transformAddress.io.opcode := currentOpcode.asUInt
  transformAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt(2, 0)
  transformAddress.io.input1Rank := tensorRankTable(secondaryTensor).asUInt(2, 0)
  transformAddress.io.outputRank := tensorRankTable(outputTensor).asUInt(2, 0)
  transformAddress.io.outputCoordinates := outputCoordinates
  transformAddress.io.outputIndex := outputIndex
  transformAddress.io.axis := axis4
  for (i <- 0 until 4) {
    transformAddress.io.input0Dimensions(i) := Seq(
      tensorDim0Table,
      tensorDim1Table,
      tensorDim2Table,
      tensorDim3Table
    )(i)(primaryTensor).asUInt
    transformAddress.io.input1Dimensions(i) := Seq(
      tensorDim0Table,
      tensorDim1Table,
      tensorDim2Table,
      tensorDim3Table
    )(i)(secondaryTensor).asUInt
    transformAddress.io.permutation(i) := nodePermutationTable(i)(nodeIndex).asUInt(1, 0)
    transformAddress.io.starts(i) := nodeStartsTable(i)(nodeIndex).asUInt
    transformAddress.io.steps(i) := nodeStepsTable(i)(nodeIndex).asUInt
  }
  transformAddress.io.paddingTop := nodePaddingTable(0)(nodeIndex).asUInt
  transformAddress.io.paddingLeft := nodePaddingTable(2)(nodeIndex).asUInt
  transformAddress.io.scaleRows := nodeScaleHeightTable(nodeIndex).asUInt
  transformAddress.io.scaleColumns := nodeScaleWidthTable(nodeIndex).asUInt
  val broadcastAddress = Module(new BroadcastAddressGenerator)
  broadcastAddress.suggestName("broadcast_address_generator")
  broadcastAddress.io.input0Rank := tensorRankTable(primaryTensor).asUInt(2, 0)
  broadcastAddress.io.input1Rank := tensorRankTable(secondaryTensor).asUInt(2, 0)
  broadcastAddress.io.outputRank := tensorRankTable(outputTensor).asUInt(2, 0)
  broadcastAddress.io.outputCoordinates := outputCoordinates
  for (i <- 0 until 4) {
    broadcastAddress.io.input0Dimensions(i) := Seq(
      tensorDim0Table,
      tensorDim1Table,
      tensorDim2Table,
      tensorDim3Table
    )(i)(primaryTensor).asUInt
    broadcastAddress.io.input1Dimensions(i) := Seq(
      tensorDim0Table,
      tensorDim1Table,
      tensorDim2Table,
      tensorDim3Table
    )(i)(secondaryTensor).asUInt
  }
  private val embeddingDim = nodeEmbeddingDimTable(nodeIndex).asUInt
  private val embeddingTokenOffset = outputIndex / Mux(embeddingDim === 0.U, 1.U, embeddingDim)
  val gatherNode = Module(new GatherNode)
  gatherNode.suggestName("u_gather")
  gatherNode.io.outputIndex := outputIndex
  gatherNode.io.indexCount := nodeGatherIndexCountTable(nodeIndex).asUInt
  gatherNode.io.axisDimension := nodeGatherAxisDimensionTable(nodeIndex).asUInt
  gatherNode.io.innerSize := nodeGatherInnerSizeTable(nodeIndex).asUInt
  private val regularCopyAddress = Mux(
    transformAddress.io.useSecondary,
    secondaryBase,
    primaryBase
  ) + transformAddress.io.sourceOffset
  val copyAddress = Mux(
    embedding,
    primaryBase + embeddingTokenOffset,
    Mux(gather, primaryBase + gatherNode.io.sourceOffset, regularCopyAddress)
  )
  val copyA = Mux(
    currentOpcode === Pad2D.S && !transformAddress.io.sourceInBounds,
    nodeConstantTable(nodeIndex),
    arenaRead(
      Mux(
        broadcastElementwise,
        primaryBase + broadcastAddress.io.input0Offset,
        copyAddress
      )
    )
  )
  private val ropePartnerIndex = outputIndex ^ 1.U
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
  private val gatherResult = gatherNode.io.result
  val batchNormChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)

  // The generic DAG path owns one runtime-selected arithmetic node per operator family. CNN
  // structural/shared mappings are implemented by CnnMappedNetwork and never enter this module.
  val activationNode = Module(new ActivationNode(ir.gelu, ir.sigmoid, ir.tanh, ir.silu))
  activationNode.suggestName("u_activation")
  activationNode.io.opcode := currentOpcode.asUInt
  activationNode.io.value := copyA
  activationNode.io.parameter := nodeParameterTable(nodeIndex)
  val activationResult = activationNode.io.result

  private val poolSample = Mux(
    poolInBounds,
    arenaRead(poolAddress),
    Mux(avgPool, 0.S(32.W), -128.S(32.W))
  )
  val poolNode = Module(new PoolNode)
  poolNode.suggestName("u_pool")
  poolNode.io.opcode := currentOpcode.asUInt
  poolNode.io.sample := poolSample
  poolNode.io.accumulator := accumulator
  poolNode.io.first := innerIndex === 0.U
  poolNode.io.divisor := poolLimit.zext.pad(64)
  val poolNext = poolNode.io.next
  val poolResult = poolNode.io.result

  private val reductionSample = arenaRead(reduceAddress)
  val reductionNode = Module(new ReductionNode)
  reductionNode.suggestName("u_reduction")
  reductionNode.io.opcode := currentOpcode.asUInt
  reductionNode.io.sample := reductionSample
  reductionNode.io.accumulator := accumulator
  reductionNode.io.first := innerIndex === 0.U
  reductionNode.io.divisor := reduceLimit.zext.pad(64)
  val reductionNext = reductionNode.io.next
  val reductionResult = reductionNode.io.result

  val linearNode = Module(new LinearNode(ir.matrixWeightWidth))
  linearNode.suggestName("u_linear")
  linearNode.io.activation := macA
  linearNode.io.weight := macB
  linearNode.io.bias := macBias
  linearNode.io.accumulator := accumulator
  linearNode.io.first := innerIndex === 0.U
  val linearNext = linearNode.io.next

  val convNode = Module(new ConvNode)
  convNode.suggestName("u_convolution")
  convNode.io.sample := macA
  convNode.io.weight := macB
  convNode.io.bias := macBias
  convNode.io.accumulator := accumulator
  convNode.io.first := innerIndex === 0.U
  convNode.io.sampleValid := convInBounds
  val matMulNode = Module(new MatMulNode)
  matMulNode.suggestName("u_matmul")
  matMulNode.io.operandA := macA
  matMulNode.io.operandB := macB
  matMulNode.io.accumulator := accumulator
  matMulNode.io.first := innerIndex === 0.U
  val macNext = Mux(linear, linearNext, Mux(conv, convNode.io.next, matMulNode.io.next))

  val tensorNode = Module(new TensorNode)
  tensorNode.suggestName("u_tensor")
  private val tensorShiftBase = nodeRequantShiftTable(nodeIndex)
  tensorNode.io.opcode := currentOpcode.asUInt
  tensorNode.io.input0 := copyA
  tensorNode.io.input1 := copyB
  tensorNode.io.multiplier := nodeRequantMultiplierTable(nodeIndex)
  tensorNode.io.rightShift := nodeRequantRightShiftTable(nodeIndex).asUInt(5, 0)
  tensorNode.io.divisor := nodeRequantDivisorTable(nodeIndex)
  tensorNode.io.hasShift := tensorShiftBase >= 0.S
  tensorNode.io.shift := parameterAt(Mux(tensorShiftBase >= 0.S, tensorShiftBase.asUInt, 0.U))(5, 0)
  val tensorResult = tensorNode.io.result

  private val normalizationRowBase = (outputIndex / lastDim) * lastDim
  private val normalizationSample = Mux(
    state === LayerNormSum || state === LayerNormVariance,
    arenaRead(primaryBase + normalizationRowBase + innerIndex),
    Mux(state === LayerNormOutput, arenaRead(primaryBase + outputIndex), copyA)
  )
  val normalizationNode = Module(new NormalizationNode)
  normalizationNode.suggestName("u_normalization")
  private val gammaBase = nodeGammaTable(nodeIndex)
  private val betaBase = nodeBetaTable(nodeIndex)
  private val cosineBase = nodeCosineTable(nodeIndex)
  private val sineBase = nodeSineTable(nodeIndex)
  private val multiplierBase = nodeMultiplierTable(nodeIndex)
  private val normalizationBiasBase = nodeBiasTable(nodeIndex)
  private val normalizationShiftBase = nodeShiftTable(nodeIndex)
  normalizationNode.io.opcode := currentOpcode.asUInt
  normalizationNode.io.sample := normalizationSample
  normalizationNode.io.accumulator := Mux(state === LayerNormSum, rowSum, variance)
  normalizationNode.io.mean := rowMean
  normalizationNode.io.denominator := denominator
  normalizationNode.io.multiplier := parameterAt(Mux(multiplierBase >= 0.S, multiplierBase.asUInt + batchNormChannel, 0.U))
  normalizationNode.io.bias := parameterAt(Mux(normalizationBiasBase >= 0.S, normalizationBiasBase.asUInt + batchNormChannel, 0.U))
  normalizationNode.io.shift := parameterAt(Mux(normalizationShiftBase >= 0.S, normalizationShiftBase.asUInt + batchNormChannel, 0.U))(5, 0)
  private val coefficientIndex = (outputIndex % lastDim) >> 1
  private val gammaOrCosineBase = Mux(rope, cosineBase, gammaBase)
  private val betaOrSineBase = Mux(rope, sineBase, betaBase)
  private val gammaOrCosine = parameterAt(
    Mux(
      gammaOrCosineBase >= 0.S,
      gammaOrCosineBase.asUInt + Mux(rope, coefficientIndex, outputIndex % lastDim),
      0.U
    )
  )
  private val betaOrSine = parameterAt(
    Mux(
      betaOrSineBase >= 0.S,
      betaOrSineBase.asUInt + Mux(rope, coefficientIndex, outputIndex % lastDim),
      0.U
    )
  )
  normalizationNode.io.gamma := gammaOrCosine
  normalizationNode.io.beta := betaOrSine
  val normalizationSumNext = normalizationNode.io.sumNext
  val normalizationVarianceNext = normalizationNode.io.varianceNext
  val normalizationResult = normalizationNode.io.result

  val rotaryNode = Module(new RotaryNode())
  rotaryNode.suggestName("u_rope")
  rotaryNode.io.inputEven := Mux(outputIndex(0), copyB, copyA)(7, 0).asSInt
  rotaryNode.io.inputOdd := Mux(outputIndex(0), copyA, copyB)(7, 0).asSInt
  rotaryNode.io.inputCos := gammaOrCosine(15, 0).asSInt
  rotaryNode.io.inputSin := betaOrSine(15, 0).asSInt
  private val rotaryResult =
    Mux(outputIndex(0), rotaryNode.io.outputOdd, rotaryNode.io.outputEven).pad(64)

  private val embeddingWeightAddress = nodeWeightTable(nodeIndex).asUInt +
    copyA(7, 0).asUInt * embeddingDim + outputIndex % Mux(embeddingDim === 0.U, 1.U, embeddingDim)
  val embeddingNode = Module(new EmbeddingNode)
  embeddingNode.suggestName("u_embedding")
  embeddingNode.io.tokenId := copyA(7, 0).asUInt
  embeddingNode.io.vocabularySize := nodeVocabularySizeTable(nodeIndex).asUInt(15, 0)
  embeddingNode.io.tableValue := parameterAt(embeddingWeightAddress)(31, 0).asSInt
  private val embeddingResult = embeddingNode.io.result

  private val softmaxRowBase = (outputIndex / lastDim) * lastDim
  private val softmaxSample = Mux(
    state === SoftmaxOutput,
    arenaRead(primaryBase + outputIndex),
    arenaRead(primaryBase + softmaxRowBase + innerIndex)
  )
  private val softmaxDifference =
    Mux(rowMax - softmaxSample > 255.S, 255.U, (rowMax - softmaxSample).asUInt)(7, 0)
  private val softmaxMaskIndex = Mux(
    state === SoftmaxOutput,
    outputIndex,
    softmaxRowBase + innerIndex
  )
  private val softmaxEnabled =
    Mux(currentOpcode === MaskedSoftmax.S, arenaRead(secondaryBase + softmaxMaskIndex) =/= 0.S, true.B)
  val softmaxNode = Module(new SoftmaxNode)
  softmaxNode.suggestName("u_softmax")
  softmaxNode.io.sample := softmaxSample
  softmaxNode.io.rowMaximum := rowMax
  softmaxNode.io.first := innerIndex === 0.U
  softmaxNode.io.enabled := softmaxEnabled
  softmaxNode.io.exponential := softmaxLut(softmaxDifference)
  softmaxNode.io.exponentialSum := exponentialSum
  val softmaxMaximumNext = softmaxNode.io.maximumNext
  val softmaxSumNext = softmaxNode.io.sumNext
  val softmaxProbability = softmaxNode.io.probability

  val executionCounter = Module(new ExecutionCounter)
  executionCounter.suggestName("execution_counter")
  executionCounter.io.outputIndex := outputIndex
  executionCounter.io.innerIndex := innerIndex
  executionCounter.io.outputLimit := Mux(state === Score, ir.scoreCount.U, outputElements)
  executionCounter.io.innerLimit := Mux(
    state === Mac,
    macLimit,
    Mux(state === Pool, poolLimit, Mux(state === Reduce, reduceLimit, lastDim))
  )
  executionCounter.io.rowLength := lastDim

  // Parameter traffic has priority over image traffic, avoiding ambiguous same-cycle transfers.
  // Score and class state advance only when their consumers assert ready.
  io.paramReady := parameterStore.io.paramReady
  io.inputReady := state === Input && parameterStore.io.full && io.enable && !io.paramValid
  val argMax = Module(new ArgMax(dataWidth = 32, elements = ir.scoreCount, indexWidth = 16))
  argMax.suggestName("u_argmax")
  val scoreSample = arenaRead(ir.tensors(ir.outputTensor).offset.U + outputIndex)
  io.scoreValid := state === Score && argMax.io.input_ready
  io.scoreIndex := outputIndex(15, 0)
  io.scoreData := scoreSample
  argMax.io.input_valid := io.scoreValid && io.scoreReady
  argMax.io.input_data := scoreSample
  io.classValid := state === Classification && argMax.io.output_valid
  io.classData := argMax.io.output_index
  argMax.io.output_ready := state === Classification && io.classReady

  // Common completion and requantization helpers keep every operator family bit-exact.
  def finishNode(): Unit = {
    outputIndex := 0.U
    innerIndex := 0.U
    accumulator := 0.S
    rowSum := 0.S
    when(nodeIndex === (ir.nodes.size - 1).U) {
      state := Score
    }
      .otherwise {
        nodeIndex := nodeIndex + 1.U
        state := Dispatch
      }
  }
  def writeResult(value: SInt): Unit =
    arenaWrite(
      outputBase + outputIndex,
      Mux(tensorInt32Table(outputTensor), value(31, 0).asSInt, sat8(value))
    )
  def requant(value: SInt): SInt = {
    val shiftBase = nodeRequantShiftTable(nodeIndex)
    val shiftAddress = Mux(shiftBase >= 0.S, shiftBase.asUInt, 0.U)
    val shifted = roundDiv(value, (1.S(64.W) << parameterAt(shiftAddress)(5, 0)).asSInt)
    val channelMultiplierBase = nodeRequantChannelMultiplierTable(nodeIndex)
    val channelShiftBase = nodeRequantChannelShiftTable(nodeIndex)
    val requantOutputIndex = Mux(state === MatrixOutput, matrixOutputIndex, outputIndex)
    val channelCount = nodeRequantChannelCountTable(nodeIndex).asUInt
    val channelInner = nodeRequantChannelInnerTable(nodeIndex).asUInt
    val channelIndex = Mux(
      channelCount > 0.U,
      (requantOutputIndex / channelInner) % channelCount,
      0.U
    )
    val channelMultiplier = parameterAt(
      Mux(channelMultiplierBase >= 0.S, channelMultiplierBase.asUInt + channelIndex, 0.U)
    )
    val channelShift = parameterAt(
      Mux(channelShiftBase >= 0.S, channelShiftBase.asUInt + channelIndex, 0.U)
    )
    val perChannel = Module(new PerChannelRequantize(dataWidth = 8, accWidth = 64))
    perChannel.suggestName("u_per_channel_requantize")
    perChannel.value := value.pad(64)
    perChannel.multiplier := channelMultiplier(31, 0).asSInt
    perChannel.shift := channelShift(5, 0)
    val multiplied =
      roundDiv(
        value * nodeRequantMultiplierTable(nodeIndex),
        (1.S(64.W) << nodeRequantRightShiftTable(nodeIndex).asUInt(5, 0)).asSInt
      )
    val divided = roundDiv(value, nodeRequantDivisorTable(nodeIndex).pad(64))
    Mux(
      shiftBase >= 0.S,
      shifted,
      Mux(
        channelMultiplierBase >= 0.S,
        perChannel.result.pad(64),
        Mux(
          nodeRequantMultiplierTable(nodeIndex) > 0.S,
          multiplied,
          Mux(nodeRequantDivisorTable(nodeIndex) > 0.S, divided, value)
        )
      )
    )
  }
  private val executionValue = Mux(state === MatrixOutput, matrixAccumulated, macNext)
  private val requantSource = Mux(state === Copy, s64(copyA), executionValue)
  private val requantizedExecutionValue = requant(requantSource)

  // Exactly one phase is active per cycle: load, dispatch, execute, or stream results.
  when(state === Input) {
    when(io.inputValid && io.inputReady) {
      arenaWrite(ir.tensors.head.offset.U + inputIndex, io.inputData.pad(32))
      when(inputIndex === (ir.inputElements - 1).U) {
        inputIndex := 0.U
        nodeIndex := 0.U
        state := Dispatch
      }.otherwise(inputIndex := inputIndex + 1.U)
    }
  }.elsewhen(state === Dispatch) {
    outputIndex := 0.U
    innerIndex := 0.U
    accumulator := 0.S
    rowSum := 0.S
    rowMean := 0.S
    variance := 0.S
    matrixBatch := 0.U
    matrixRowBase := 0.U
    matrixColumnBase := 0.U
    matrixReductionBase := 0.U
    matrixLoadCount := 0.U
    matrixOutputCount := 0.U
    when(linear || matrix)(state := MatrixConfig)
      .elsewhen(conv)(state := Mac)
      .elsewhen(dispatcher.io.pooling)(state := Pool)
      .elsewhen(reduction)(state := Reduce)
      .elsewhen(layerNorm)(state := Mux(rmsNorm, LayerNormVariance, LayerNormSum))
      .elsewhen(dispatcher.io.softmax)(state := SoftmaxMax)
      .elsewhen(gather)(state := GatherIndex)
      .elsewhen(zeroCopyView)(finishNode())
      .otherwise(state := Copy)
  }.elsewhen(state === GatherIndex) {
    gatherIndexValue := copyB
    state := Copy
  }.elsewhen(state === MatrixConfig) {
    when(matrixEngine.cfg_ready) {
      matrixLoadCount := 0.U
      state := MatrixLoadA
    }
  }.elsewhen(state === MatrixLoadA) {
    when(matrixEngine.a_ready) {
      when(matrixLoadCount === matrixActiveRows * matrixActiveReduction - 1.U) {
        matrixLoadCount := 0.U
        state := MatrixLoadB
      }.otherwise(matrixLoadCount := matrixLoadCount + 1.U)
    }
  }.elsewhen(state === MatrixLoadB) {
    when(matrixEngine.b_ready) {
      val matrixBElements =
        if (ir.matrixSparse2of4) (matrixActiveReduction >> 2) * matrixActiveColumns
        else matrixActiveReduction * matrixActiveColumns
      when(matrixLoadCount === matrixBElements - 1.U) {
        matrixLoadCount := 0.U
        state := MatrixStart
      }.otherwise(matrixLoadCount := matrixLoadCount + 1.U)
    }
  }.elsewhen(state === MatrixStart) {
    when(matrixEngine.start_ready) {
      matrixOutputCount := 0.U
      state := MatrixOutput
    }
  }.elsewhen(state === MatrixOutput) {
    when(matrixEngine.c_valid) {
      val finalReductionBlock =
        matrixReductionBase + matrixActiveReduction === matrixReductionLength
      arenaWrite(
        outputBase + matrixOutputIndex,
        Mux(
          finalReductionBlock,
          Mux(
            tensorInt32Table(outputTensor),
            requantizedExecutionValue(31, 0).asSInt,
            sat8(requantizedExecutionValue)
          ),
          matrixAccumulated(31, 0).asSInt
        )
      )
      when(matrixOutputCount === matrixActiveRows * matrixActiveColumns - 1.U) {
        matrixOutputCount := 0.U
        when(matrixReductionBase + matrixActiveReduction < matrixReductionLength) {
          matrixReductionBase := matrixReductionBase + matrixActiveReduction
          state := MatrixConfig
        }.elsewhen(matrixColumnBase + matrixActiveColumns < matrixTotalColumns) {
          matrixReductionBase := 0.U
          matrixColumnBase := matrixColumnBase + matrixActiveColumns
          state := MatrixConfig
        }.elsewhen(matrixRowBase + matrixActiveRows < matrixTotalRows) {
          matrixReductionBase := 0.U
          matrixColumnBase := 0.U
          matrixRowBase := matrixRowBase + matrixActiveRows
          state := MatrixConfig
        }.elsewhen(matrixBatch + 1.U < matrixBatches) {
          matrixReductionBase := 0.U
          matrixColumnBase := 0.U
          matrixRowBase := 0.U
          matrixBatch := matrixBatch + 1.U
          state := MatrixConfig
        }.otherwise(finishNode())
      }.otherwise(matrixOutputCount := matrixOutputCount + 1.U)
    }
  }.elsewhen(state === Mac) {
    when(executionCounter.io.innerLast) {
      writeResult(requantizedExecutionValue)
      innerIndex := 0.U
      accumulator := 0.S
      when(executionCounter.io.outputLast)(finishNode()).otherwise(
        outputIndex := executionCounter.io.nextOutput
      )
    }.otherwise {
      accumulator := macNext
      innerIndex := executionCounter.io.nextInner
    }
  }.elsewhen(state === Copy) {
    val transformed = WireDefault(tensorResult)
    when(
      currentOpcode === Relu.S || currentOpcode === Relu6.S || currentOpcode === Leaky.S ||
        currentOpcode === HardSwish.S || currentOpcode === Gelu.S || currentOpcode === Sigmoid.S ||
        currentOpcode === Tanh.S || currentOpcode === Silu.S
    )(transformed := activationResult)
    switch(currentOpcode) {
      is(ParameterAdd.S) {
        transformed := s64(copyA) + s64(parameterAt(nodeValueTable(nodeIndex).asUInt + outputIndex))
      }
      is(BatchNorm.S) {
        transformed := normalizationResult
      }
      is(RoPE.S) {
        transformed := rotaryResult
      }
      is(Embedding.S) {
        transformed := embeddingResult
      }
      is(Gather.S) {
        transformed := gatherResult
      }
    }
    when(nodeRequantChannelMultiplierTable(nodeIndex) >= 0.S) {
      transformed := requantizedExecutionValue
    }
    writeResult(transformed)
    when(executionCounter.io.outputLast)(finishNode()).otherwise {
      outputIndex := executionCounter.io.nextOutput
      when(gather)(state := GatherIndex)
    }
  }.elsewhen(state === Pool) {
    when(executionCounter.io.innerLast) {
      writeResult(poolResult)
      innerIndex := 0.U
      accumulator := 0.S
      when(executionCounter.io.outputLast)(finishNode()).otherwise(
        outputIndex := executionCounter.io.nextOutput
      )
    }.otherwise {
      accumulator := poolNext
      innerIndex := executionCounter.io.nextInner
    }
  }.elsewhen(state === Reduce) {
    when(executionCounter.io.innerLast) {
      writeResult(reductionResult)
      innerIndex := 0.U
      accumulator := 0.S
      when(executionCounter.io.outputLast)(finishNode()).otherwise(
        outputIndex := executionCounter.io.nextOutput
      )
    }.otherwise {
      accumulator := reductionNext
      innerIndex := executionCounter.io.nextInner
    }
  }.elsewhen(state === LayerNormSum) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val next = normalizationSumNext
    when(executionCounter.io.innerLast) {
      rowMean := next / lastDim.zext
      rowSum := 0.S
      variance := 0.S
      innerIndex := 0.U
      state := LayerNormVariance
    }
      .otherwise {
        rowSum := next
        innerIndex := executionCounter.io.nextInner
      }
  }.elsewhen(state === LayerNormVariance) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val next = normalizationVarianceNext
    when(executionCounter.io.innerLast) {
      val root = isqrt((next / lastDim.zext).asUInt)
      denominator := Mux(root === 0.U, 1.U, root)
      innerIndex := 0.U
      state := LayerNormOutput
    }
      .otherwise {
        variance := next
        innerIndex := executionCounter.io.nextInner
      }
  }.elsewhen(state === LayerNormOutput) {
    writeResult(normalizationResult)
    when(executionCounter.io.outputLast)(finishNode())
      .elsewhen(executionCounter.io.rowLast) {
        outputIndex := executionCounter.io.nextOutput
        innerIndex := 0.U
        rowSum := 0.S
        rowMean := 0.S
        variance := 0.S
        state := Mux(rmsNorm, LayerNormVariance, LayerNormSum)
      }
      .otherwise(outputIndex := executionCounter.io.nextOutput)
  }.elsewhen(state === SoftmaxMax) {
    rowMax := softmaxMaximumNext
    when(executionCounter.io.innerLast) {
      innerIndex := 0.U
      exponentialSum := 0.U
      state := SoftmaxSum
    }.otherwise {
      innerIndex := executionCounter.io.nextInner
    }
  }.elsewhen(state === SoftmaxSum) {
    exponentialSum := softmaxSumNext
    when(executionCounter.io.innerLast) {
      innerIndex := 0.U
      state := SoftmaxOutput
    }.otherwise {
      innerIndex := executionCounter.io.nextInner
    }
  }.elsewhen(state === SoftmaxOutput) {
    arenaWrite(outputBase + outputIndex, softmaxProbability)
    when(executionCounter.io.outputLast)(finishNode())
      .elsewhen(executionCounter.io.rowLast) {
        outputIndex := executionCounter.io.nextOutput
        innerIndex := 0.U
        state := SoftmaxMax
      }
      .otherwise(outputIndex := executionCounter.io.nextOutput)
  }.elsewhen(state === Score) {
    when(io.scoreValid && io.scoreReady) {
      when(executionCounter.io.outputLast) {
        state := Classification
      }.otherwise(outputIndex := executionCounter.io.nextOutput)
    }
  }.elsewhen(state === Classification)(when(io.classValid && io.classReady) {
    state := Input
    inputIndex := 0.U
  })

  require(nextArenaReadPort == arenaReadPorts, "TensorArena read-port budget is stale")
  require(nextArenaWritePort == arenaWritePorts, "TensorArena write-port budget is stale")

}

/** Flat ABI wrapper used by the runtime and Verilator.
  *
  * Behavioral logic belongs in [[OpenAccelNetworkCore]]; this wrapper only preserves public port
  * names and the synchronous active-high reset contract.
  */
final class OpenAccelNetwork(
    ir: NetworkIr,
    arrayRows: Int,
    arrayCols: Int,
    arrayMaxK: Int,
    activationBanks: Int,
    parameterBanks: Int
) extends RawModule {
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
      new OpenAccelNetworkCore(
        ir,
        arrayRows,
        arrayCols,
        arrayMaxK,
        activationBanks,
        parameterBanks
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
object OpenAccelNetworkElaborate {
  def main(args: Array[String]): Unit = {
    require(
      args.length >= 8,
      "usage: OpenAccelNetworkElaborate target-dir network-ir.json backend-root array-m array-n array-max-k activation-banks parameter-banks"
    )
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val ir = NetworkIr.load(Paths.get(args(1)).toAbsolutePath)
    val arrayRows = args(3).toInt
    val arrayCols = args(4).toInt
    val arrayMaxK = args(5).toInt
    val activationBanks = args(6).toInt
    val parameterBanks = args(7).toInt
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new OpenAccelNetwork(
        ir,
        arrayRows,
        arrayCols,
        arrayMaxK,
        activationBanks,
        parameterBanks
      ),
      Array("--target-dir", target.toString),
      Array("--disable-all-randomization")
    )
  }
}
