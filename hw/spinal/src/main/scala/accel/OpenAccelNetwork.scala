package accel

import java.nio.file.{Files, Paths}
import spinal.core._

/** Native SpinalHDL implementation of the IR-v4 network controller.
  *
  * The compiler resolves graph topology, tensor lifetimes, shapes, and parameter bindings before
  * elaboration. This module therefore executes a compact table of immutable descriptors. It owns
  * only run-time state: parameter loading, one input transaction, node execution, and result
  * streaming.
  */
final class OpenAccelNetwork(ir: NetworkIr) extends Component {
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
  val nodeRequantMultiplierTable = nodes(_.requantMultiplier)
  val nodeRequantRightShiftTable = nodes(_.requantRightShift)
  val nodeRequantDivisorTable = nodes(_.requantDivisor)
  val nodePaddingTable = Vector.tabulate(4)(i => nodes(_.padding(i)))
  val nodePermutationTable = Vector.tabulate(4)(i => nodes(_.permutation(i)))
  val nodeStartsTable = Vector.tabulate(4)(i => nodes(_.starts(i)))
  val nodeStepsTable = Vector.tabulate(4)(i => nodes(_.steps(i)))
  val gelu = Vec(ir.gelu.map(v => S(v, 8 bits)))
  val softmaxLut = Vec(ir.softmax.map(v => U(v, 16 bits)))
  val sigmoid = Vec(ir.sigmoid.map(v => S(v, 8 bits)))
  val tanh = Vec(ir.tanh.map(v => S(v, 8 bits)))
  val silu = Vec(ir.silu.map(v => S(v, 8 bits)))

  // Activations share one compiler-allocated arena. Independent parameter counters allow IDs to
  // be loaded in an interleaved order without changing their final addresses.
  val arena = Mem(SInt(32 bits), ir.arenaWords)
  val params = Mem(SInt(32 bits), ir.parameterElements)
  val parameterCount = Vec(Reg(UInt(32 bits)) init 0, math.max(1, ir.parameters.size))
  val parameterBaseTable = ints(if (ir.parameters.nonEmpty) ir.parameters.map(_.base) else Seq(0))
  val parameterLimitTable =
    ints(if (ir.parameters.nonEmpty) ir.parameters.map(_.count) else Seq(0))
  val parameterWidthTable = ints(
    if (ir.parameters.nonEmpty) ir.parameters.map(_.byteWidth) else Seq(1)
  )
  val parameterSignedTable = bools(
    if (ir.parameters.nonEmpty) ir.parameters.map(_.signed) else Seq(true)
  )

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
  val highestScore = Reg(SInt(32 bits)) init (S(Int.MinValue, 32 bits))
  val winningClass = Reg(UInt(16 bits)) init 0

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
  def tensorDimension(t: UInt, a: UInt) = {
    val result = UInt(32 bits)
    result := tensorDim3Table(t).asUInt
    switch(a) {
      is(U(0))(result := tensorDim0Table(t).asUInt)
      is(U(1))(result := tensorDim1Table(t).asUInt)
      is(U(2))(result := tensorDim2Table(t).asUInt)
    }
    result
  }
  def decodeCoordinates(t: UInt, index: UInt) = {
    val c = Vec(UInt(32 bits), 4)
    c.foreach { x =>
      x := 0
      x.allowOverride
    }
    switch(tensorRankTable(t).asUInt) {
      is(U(1))(c(0) := index)
      is(U(2)) {
        c(0) := index / tensorDim1Table(t).asUInt
        c(1) := index % tensorDim1Table(t).asUInt
      }
      is(U(3)) {
        c(0) := index / (tensorDim1Table(t).asUInt * tensorDim2Table(t).asUInt)
        c(1) := (index / tensorDim2Table(t).asUInt) % tensorDim1Table(t).asUInt
        c(2) := index % tensorDim2Table(t).asUInt
      }
      default {
        c(0) := index / (tensorDim1Table(t).asUInt * tensorDim2Table(t).asUInt * tensorDim3Table(
          t
        ).asUInt)
        c(1) := (index / (tensorDim2Table(t).asUInt * tensorDim3Table(t).asUInt)) % tensorDim1Table(
          t
        ).asUInt
        c(2) := (index / tensorDim3Table(t).asUInt) % tensorDim2Table(t).asUInt
        c(3) := index % tensorDim3Table(t).asUInt
      }
    }
    c
  }
  def flattenCoordinates(t: UInt, c: Vec[UInt]) = {
    val result = UInt(32 bits)
    result := c(0)
    switch(tensorRankTable(t).asUInt) {
      is(U(2))(result := (c(0) * tensorDim1Table(t).asUInt + c(1)).resize(32))
      is(U(3))(
        result := ((c(0) * tensorDim1Table(t).asUInt + c(1)) * tensorDim2Table(t).asUInt + c(2))
          .resize(32)
      )
      is(U(4)) {
        result := (((c(0) * tensorDim1Table(t).asUInt + c(1)) * tensorDim2Table(t).asUInt + c(
          2
        )) * tensorDim3Table(t).asUInt + c(3))
          .resize(32)
      }
    }
    result
  }
  val outputCoordinates = decodeCoordinates(outputTensor, outputIndex)
  val sourceCoordinates = Vec(UInt(32 bits), 4)
  sourceCoordinates := outputCoordinates

  // Operators in one family share a scalar datapath and differ in address generation or the final
  // transform. The compiler has already established a legal topological execution order.
  val linear = currentOpcode === Linear
  val conv = currentOpcode === Conv || currentOpcode === Depthwise || currentOpcode === Pointwise
  val matrix = currentOpcode === MatMul
  val maxPool = currentOpcode === MaxPool
  val avgPool = currentOpcode === AvgPool
  val reduction =
    currentOpcode === Gap || currentOpcode === Mean || currentOpcode === ReduceSum || currentOpcode === ReduceMax
  val layerNorm = currentOpcode === LayerNorm || currentOpcode === AffineLayerNorm
  val lastDim = UInt(32 bits)
  lastDim := tensorDim0Table(primaryTensor).asUInt
  switch(tensorRankTable(primaryTensor).asUInt) {
    is(U(2))(lastDim := tensorDim1Table(primaryTensor).asUInt)
    is(U(3))(lastDim := tensorDim2Table(primaryTensor).asUInt)
    is(U(4))(lastDim := tensorDim3Table(primaryTensor).asUInt)
  }
  val groupIn = tensorDim0Table(primaryTensor).asUInt / nodeGroupsTable(nodeIndex).asUInt
  val groupOut = tensorDim0Table(outputTensor).asUInt / nodeGroupsTable(nodeIndex).asUInt
  val convolutionLimit =
    groupIn * nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt
  val outputChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)
  val outputRow =
    (outputIndex / tensorDim2Table(outputTensor).asUInt) % tensorDim1Table(outputTensor).asUInt
  val outputColumn = outputIndex % tensorDim2Table(outputTensor).asUInt
  val localInputChannel =
    innerIndex / (nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt)
  val kernelRow =
    (innerIndex / nodeKernelWidthTable(nodeIndex).asUInt) % nodeKernelHeightTable(nodeIndex).asUInt
  val kernelColumn = innerIndex % nodeKernelWidthTable(nodeIndex).asUInt
  val inputChannel = (outputChannel / groupOut) * groupIn + localInputChannel
  val sourceRow =
    (outputRow * nodeStrideHeightTable(nodeIndex).asUInt + kernelRow * nodeDilationHeightTable(
      nodeIndex
    ).asUInt).asSInt
      .resize(64) - nodePaddingHeightTable(nodeIndex).resize(64)
  val sourceCol =
    (outputColumn * nodeStrideWidthTable(nodeIndex).asUInt + kernelColumn * nodeDilationWidthTable(
      nodeIndex
    ).asUInt).asSInt
      .resize(64) - nodePaddingWidthTable(nodeIndex).resize(64)
  val convolutionInputValid = sourceRow >= 0 && sourceRow < tensorDim1Table(
    primaryTensor
  ) && sourceCol >= 0 && sourceCol < tensorDim2Table(primaryTensor)
  val convAddress =
    primaryBase + inputChannel * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + sourceRow.asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + sourceCol.asUInt
  val matrixBatch = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt),
    U(0)
  )
  val m = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    (outputIndex / tensorDim2Table(outputTensor).asUInt) % tensorDim1Table(outputTensor).asUInt,
    outputIndex / tensorDim1Table(outputTensor).asUInt
  )
  val n = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    outputIndex % tensorDim2Table(outputTensor).asUInt,
    outputIndex % tensorDim1Table(outputTensor).asUInt
  )
  val k = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    Mux(
      nodeTransposeATable(nodeIndex),
      tensorDim1Table(primaryTensor).asUInt,
      tensorDim2Table(primaryTensor).asUInt
    ),
    Mux(
      nodeTransposeATable(nodeIndex),
      tensorDim0Table(primaryTensor).asUInt,
      tensorDim1Table(primaryTensor).asUInt
    )
  )
  val matrixA = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    primaryBase + matrixBatch * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + Mux(
      nodeTransposeATable(nodeIndex),
      innerIndex * tensorDim2Table(primaryTensor).asUInt + m,
      m * tensorDim2Table(primaryTensor).asUInt + innerIndex
    ),
    primaryBase + Mux(
      nodeTransposeATable(nodeIndex),
      innerIndex * tensorDim1Table(primaryTensor).asUInt + m,
      m * tensorDim1Table(primaryTensor).asUInt + innerIndex
    )
  )
  val matrixB = Mux(
    tensorRankTable(outputTensor).asUInt === 3,
    secondaryBase + matrixBatch * tensorDim1Table(secondaryTensor).asUInt * tensorDim2Table(
      secondaryTensor
    ).asUInt + Mux(
      nodeTransposeBTable(nodeIndex),
      n * tensorDim2Table(secondaryTensor).asUInt + innerIndex,
      innerIndex * tensorDim2Table(secondaryTensor).asUInt + n
    ),
    secondaryBase + Mux(
      nodeTransposeBTable(nodeIndex),
      n * tensorDim1Table(secondaryTensor).asUInt + innerIndex,
      innerIndex * tensorDim1Table(secondaryTensor).asUInt + n
    )
  )
  val linearA =
    primaryBase + (outputIndex / nodeOutputFeaturesTable(nodeIndex).asUInt) * lastDim + innerIndex
  val linearW = nodeWeightTable(nodeIndex).asUInt + (outputIndex % nodeOutputFeaturesTable(
    nodeIndex
  ).asUInt) * lastDim + innerIndex
  val linearB =
    nodeBiasTable(nodeIndex).asUInt + outputIndex % nodeOutputFeaturesTable(nodeIndex).asUInt
  val convW = nodeWeightTable(nodeIndex).asUInt + outputChannel * convolutionLimit + innerIndex
  val convB = nodeBiasTable(nodeIndex).asUInt + outputChannel
  val macLimit = Mux(linear, lastDim, Mux(conv, convolutionLimit, k))
  val macAAddress = Mux(linear, linearA, Mux(conv, convAddress, matrixA))
  val macBAddress = Mux(linear, linearW, Mux(conv, convW, matrixB))
  val macA =
    Mux(!conv || convolutionInputValid, arena.readAsync(macAAddress.resized), S(0, 32 bits))
  val macB =
    Mux(matrix, arena.readAsync(macBAddress.resized), params.readAsync(macBAddress.resized))
  val macBias = Mux(matrix, S(0, 32 bits), params.readAsync(Mux(linear, linearB, convB).resized))
  val macNext = Mux(innerIndex === 0, macBias.resize(64), accumulator) + (macA * macB).resize(64)
  val poolLimit = nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt
  val poolKernelRow = innerIndex / nodeKernelWidthTable(nodeIndex).asUInt
  val poolKernelColumn = innerIndex % nodeKernelWidthTable(nodeIndex).asUInt
  val poolInputRow =
    (outputRow * nodeStrideHeightTable(nodeIndex).asUInt + poolKernelRow).asSInt
      .resize(64) - nodePaddingHeightTable(
      nodeIndex
    ).resize(64)
  val poolInputColumn =
    (outputColumn * nodeStrideWidthTable(nodeIndex).asUInt + poolKernelColumn).asSInt
      .resize(64) - nodePaddingWidthTable(nodeIndex).resize(64)
  val poolValid =
    poolInputRow >= 0 && poolInputRow < tensorDim1Table(
      primaryTensor
    ) && poolInputColumn >= 0 && poolInputColumn < tensorDim2Table(primaryTensor)
  val poolAddress =
    primaryBase + outputChannel * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + poolInputRow.asUInt * tensorDim2Table(primaryTensor).asUInt + poolInputColumn.asUInt
  val axis = nodeAxisTable(nodeIndex).asUInt.resize(2)
  val reduceLimit =
    Mux(
      currentOpcode === Gap,
      tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(primaryTensor).asUInt,
      tensorDimension(primaryTensor, axis)
    )
  for (i <- 0 until 4) if (i < 3) {
    when(U(i) < axis)(sourceCoordinates(i) := outputCoordinates(i))
      .elsewhen(U(i) === axis)(sourceCoordinates(i) := innerIndex)
      .otherwise(
        if (i > 0) sourceCoordinates(i) := outputCoordinates(i - 1) else sourceCoordinates(i) := 0
      )
  } else {
    when(axis === 3)(sourceCoordinates(i) := innerIndex)
      .otherwise(sourceCoordinates(i) := outputCoordinates(i - 1))
  }
  val reduceAddress =
    Mux(
      currentOpcode === Gap,
      primaryBase + outputIndex * reduceLimit + innerIndex,
      primaryBase + flattenCoordinates(primaryTensor, sourceCoordinates)
    )
  val copyCoord = Vec(UInt(32 bits), 4)
  copyCoord := outputCoordinates
  when(currentOpcode === Permute) {
    copyCoord.foreach(_ := 0)
    for (i <- 0 until 4) when(U(i) < tensorRankTable(outputTensor).asUInt) {
      switch(nodePermutationTable(i)(nodeIndex).asUInt) {
        is(U(0))(copyCoord(0) := outputCoordinates(i))
        is(U(1))(copyCoord(1) := outputCoordinates(i))
        is(U(2))(copyCoord(2) := outputCoordinates(i))
        default(copyCoord(3) := outputCoordinates(i))
      }
    }
  }.elsewhen(currentOpcode === Slice) {
    for (i <- 0 until 4)
      copyCoord(i) := (nodeStartsTable(i)(nodeIndex).asUInt + outputCoordinates(i) * nodeStepsTable(
        i
      )(
        nodeIndex
      ).asUInt).resize(32)
  }.elsewhen(currentOpcode === Resize) {
    copyCoord(1) := outputCoordinates(1) / nodeScaleHeightTable(nodeIndex).asUInt
    copyCoord(2) := outputCoordinates(2) / nodeScaleWidthTable(nodeIndex).asUInt
  }
  val padRow = outputCoordinates(1).asSInt.resize(64) - nodePaddingTable(0)(nodeIndex).resize(64)
  val padCol = outputCoordinates(2).asSInt.resize(64) - nodePaddingTable(2)(nodeIndex).resize(64)
  val padValid =
    padRow >= 0 && padRow < tensorDim1Table(
      primaryTensor
    ) && padCol >= 0 && padCol < tensorDim2Table(primaryTensor)
  val padAddress =
    primaryBase + outputCoordinates(0) * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + padRow.asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + padCol.asUInt
  val concatFirst = outputCoordinates(axis) < tensorDimension(primaryTensor, axis)
  val concatCoord = Vec(UInt(32 bits), 4)
  concatCoord := outputCoordinates
  concatCoord(axis) := Mux(
    concatFirst,
    outputCoordinates(axis),
    outputCoordinates(axis) - tensorDimension(primaryTensor, axis)
  )
  val copyAddress = Mux(
    currentOpcode === Permute || currentOpcode === Slice || currentOpcode === Resize,
    primaryBase + flattenCoordinates(primaryTensor, copyCoord),
    Mux(
      currentOpcode === Pad2D,
      padAddress,
      Mux(
        currentOpcode === Concat,
        Mux(
          concatFirst,
          primaryBase + flattenCoordinates(primaryTensor, concatCoord),
          secondaryBase + flattenCoordinates(secondaryTensor, concatCoord)
        ),
        primaryBase + outputIndex
      )
    )
  )
  val copyA =
    Mux(
      currentOpcode === Pad2D && !padValid,
      nodeConstantTable(nodeIndex),
      arena.readAsync(copyAddress.resized)
    )
  val copyB = arena.readAsync((secondaryBase + outputIndex).resized)
  val batchNormChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)

  // Parameter traffic has priority over image traffic, avoiding ambiguous same-cycle transfers.
  // Score and class state advance only when their consumers assert ready.
  val parametersFull =
    if (ir.parameters.isEmpty) True
    else
      ir.parameters.indices.map(i => parameterCount(i) === ir.parameters(i).count).reduce(_ && _)
  val validParameterId = if (ir.parameters.isEmpty) False else io.paramId < ir.parameters.size
  val selectedParameter =
    if (ir.parameters.size <= 1) U(0) else io.paramId(log2Up(ir.parameters.size) - 1 downto 0)
  io.paramReady := state === NetworkState.Input && inputIndex === 0 && validParameterId && parameterCount(
    selectedParameter
  ) < parameterLimitTable(selectedParameter).asUInt
  io.inputReady := state === NetworkState.Input && parametersFull && io.enable && !io.paramValid
  io.scoreValid := state === NetworkState.Score
  io.scoreIndex := outputIndex.resized
  io.scoreData := arena.readAsync((ir.tensors(ir.outputTensor).offset + outputIndex).resized)
  io.classValid := state === NetworkState.Classification
  io.classData := winningClass

  // Common completion and requantization helpers keep every operator family bit-exact.
  def finishNode() = {
    outputIndex := 0
    innerIndex := 0
    accumulator := 0
    rowSum := 0
    when(nodeIndex === ir.nodes.size - 1) {
      state := NetworkState.Score
      highestScore := Int.MinValue
      winningClass := 0
    }.otherwise {
      nodeIndex := nodeIndex + 1
      state := NetworkState.Dispatch
    }
  }
  def writeResult(x: SInt) =
    arena.write(
      (outputBase + outputIndex).resized,
      Mux(tensorInt32Table(outputTensor), x.resize(32), sat8(x))
    )
  def requant(x: SInt) = {
    val shift = nodeRequantShiftTable(nodeIndex)
    val a = roundDiv(
      x,
      (U(1, 64 bits) << params.readAsync(shift.asUInt.resized)(5 downto 0).asUInt).asSInt
    )
    val b = roundDiv(
      (x * nodeRequantMultiplierTable(nodeIndex)).resize(64),
      (U(1, 64 bits) << nodeRequantRightShiftTable(nodeIndex).asUInt(5 downto 0)).asSInt
    )
    val c = roundDiv(x, nodeRequantDivisorTable(nodeIndex).resize(64))
    Mux(
      shift >= 0,
      a,
      Mux(
        nodeRequantMultiplierTable(nodeIndex) > 0,
        b,
        Mux(nodeRequantDivisorTable(nodeIndex) > 0, c, x)
      )
    )
  }

  // Exactly one phase is active per cycle: load, dispatch, execute, or stream results.
  when(state === NetworkState.Input) {
    when(io.paramValid && io.paramReady) {
      val byte = Mux(
        parameterSignedTable(selectedParameter),
        io.paramData(7 downto 0).resize(32),
        io.paramData(7 downto 0).asUInt.resize(32).asSInt
      )
      params.write(
        (parameterBaseTable(selectedParameter).asUInt + parameterCount(selectedParameter)).resized,
        Mux(parameterWidthTable(selectedParameter) === 1, byte, io.paramData)
      )
      parameterCount(selectedParameter) := parameterCount(selectedParameter) + 1
    }.elsewhen(io.inputValid && io.inputReady) {
      arena.write((ir.tensors.head.offset + inputIndex).resized, io.inputData.resize(32))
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
      variance := 0
      when(linear || conv || matrix)(state := NetworkState.Mac)
        .elsewhen(maxPool || avgPool)(state := NetworkState.Pool)
        .elsewhen(reduction)(state := NetworkState.Reduce)
        .elsewhen(layerNorm)(state := NetworkState.LayerNormSum)
        .elsewhen(currentOpcode === Softmax)(state := NetworkState.SoftmaxMax)
        .otherwise(state := NetworkState.Copy)
    }
    .elsewhen(state === NetworkState.Mac) {
      when(innerIndex === macLimit - 1) {
        writeResult(requant(macNext))
        innerIndex := 0
        accumulator := 0
        when(outputIndex === outputElements - 1)(finishNode()).otherwise(
          outputIndex := outputIndex + 1
        )
      }.otherwise {
        accumulator := macNext
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.Copy) {
      val transformed = SInt(64 bits)
      transformed := copyA.resize(64)
      switch(currentOpcode) {
        is(Relu)(transformed := Mux(copyA < 0, S(0, 64 bits), copyA.resize(64)))
        is(Relu6) {
          transformed := Mux(
            copyA < 0,
            S(0, 64 bits),
            Mux(
              copyA > nodeParameterTable(nodeIndex),
              nodeParameterTable(nodeIndex).resize(64),
              copyA.resize(64)
            )
          )
        }
        is(Leaky) {
          transformed := Mux(
            copyA < 0,
            roundDiv(copyA.resize(64) * nodeParameterTable(nodeIndex), S(128, 64 bits)),
            copyA.resize(64)
          )
        }
        is(HardSwish) {
          transformed := Mux(
            copyA <= -48,
            S(0, 64 bits),
            Mux(
              copyA >= 48,
              copyA.resize(64),
              roundDiv((copyA.resize(64) * (copyA + 48)).resize(64), S(96, 64 bits))
            )
          )
        }
        is(Gelu)(transformed := gelu((copyA(7 downto 0).asUInt + 128).resized).resize(64))
        is(Sigmoid)(transformed := sigmoid((copyA(7 downto 0).asUInt + 128).resized).resize(64))
        is(Tanh)(transformed := tanh((copyA(7 downto 0).asUInt + 128).resized).resize(64))
        is(Silu)(transformed := silu((copyA(7 downto 0).asUInt + 128).resized).resize(64))
        is(Add)(transformed := copyA.resize(64) + copyB.resize(64))
        is(Multiply)(transformed := requant((copyA * copyB).resize(64)))
        is(Maximum)(transformed := Mux(copyA > copyB, copyA, copyB).resize(64))
        is(Minimum)(transformed := Mux(copyA < copyB, copyA, copyB).resize(64))
        is(ParameterAdd) {
          transformed := copyA
            .resize(64) + params
            .readAsync((nodeValueTable(nodeIndex).asUInt + outputIndex).resized)
            .resize(64)
        }
        is(BatchNorm) {
          transformed := roundDiv(
            (copyA.resize(64) * params
              .readAsync((nodeMultiplierTable(nodeIndex).asUInt + batchNormChannel).resized)
              .resize(64) + params
              .readAsync((nodeBiasTable(nodeIndex).asUInt + batchNormChannel).resized)
              .resize(64))
              .resize(64),
            (U(1, 64 bits) << params
              .readAsync((nodeShiftTable(nodeIndex).asUInt + batchNormChannel).resized)(5 downto 0)
              .asUInt).asSInt
          )
        }
        is(Requantize)(transformed := requant(copyA.resize(64)))
      }
      writeResult(transformed)
      when(outputIndex === outputElements - 1)(finishNode()).otherwise(
        outputIndex := outputIndex + 1
      )
    }
    .elsewhen(state === NetworkState.Pool) {
      val sample = Mux(
        poolValid,
        arena.readAsync(poolAddress.resized),
        Mux(avgPool, S(0, 32 bits), S(-128, 32 bits))
      )
      val next = Mux(
        maxPool,
        Mux(innerIndex === 0 || sample > accumulator, sample.resize(64), accumulator),
        accumulator + sample.resize(64)
      )
      when(innerIndex === poolLimit - 1) {
        writeResult(Mux(avgPool, roundDiv(next, poolLimit.asSInt.resize(64)), next))
        innerIndex := 0
        accumulator := 0
        when(outputIndex === outputElements - 1)(finishNode()).otherwise(
          outputIndex := outputIndex + 1
        )
      }.otherwise {
        accumulator := next
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.Reduce) {
      val sample = arena.readAsync(reduceAddress.resized)
      val next = Mux(
        currentOpcode === ReduceMax,
        Mux(innerIndex === 0 || sample > accumulator, sample.resize(64), accumulator),
        accumulator + sample.resize(64)
      )
      when(innerIndex === reduceLimit - 1) {
        writeResult(
          Mux(
            currentOpcode === Gap || currentOpcode === Mean,
            roundDiv(next, reduceLimit.asSInt.resize(64)),
            next
          )
        )
        innerIndex := 0
        accumulator := 0
        when(outputIndex === outputElements - 1)(finishNode()).otherwise(
          outputIndex := outputIndex + 1
        )
      }.otherwise {
        accumulator := next
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.LayerNormSum) {
      val base = (outputIndex / lastDim) * lastDim
      val next = rowSum + arena.readAsync((primaryBase + base + innerIndex).resized).resize(64)
      when(innerIndex === lastDim - 1) {
        rowMean := next / lastDim.asSInt.resize(64)
        rowSum := 0
        variance := 0
        innerIndex := 0
        state := NetworkState.LayerNormVariance
      }.otherwise {
        rowSum := next
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.LayerNormVariance) {
      val base = (outputIndex / lastDim) * lastDim
      val difference =
        arena.readAsync((primaryBase + base + innerIndex).resized).resize(64) - rowMean
      val next = (variance + difference * difference).resize(64)
      when(innerIndex === lastDim - 1) {
        val root = isqrt((next / lastDim.asSInt.resize(64)).asUInt)
        denominator := Mux(root === 0, U(1, 32 bits), root).resize(32)
        innerIndex := 0
        state := NetworkState.LayerNormOutput
      }.otherwise {
        variance := next
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.LayerNormOutput) {
      val difference = arena.readAsync((primaryBase + outputIndex).resized).resize(64) - rowMean
      val normalized = (difference * 16 / denominator.asSInt).resize(64)
      val affine = roundDiv(
        (normalized * params.readAsync(
          (nodeGammaTable(nodeIndex).asUInt + outputIndex % lastDim).resized
        ))
          .resize(64),
        S(64, 64 bits)
      ) + params
        .readAsync((nodeBetaTable(nodeIndex).asUInt + outputIndex % lastDim).resized)
        .resize(64)
      writeResult(Mux(currentOpcode === AffineLayerNorm, affine, normalized))
      when(outputIndex === outputElements - 1)(finishNode())
        .elsewhen(outputIndex % lastDim === lastDim - 1) {
          outputIndex := outputIndex + 1
          innerIndex := 0
          rowSum := 0
          state := NetworkState.LayerNormSum
        }
        .otherwise(outputIndex := outputIndex + 1)
    }
    .elsewhen(state === NetworkState.SoftmaxMax) {
      val base = (outputIndex / lastDim) * lastDim
      val sample = arena.readAsync((primaryBase + base + innerIndex).resized)
      when(innerIndex === 0 || sample > rowMax)(rowMax := sample)
      when(innerIndex === lastDim - 1) {
        innerIndex := 0
        exponentialSum := 0
        state := NetworkState.SoftmaxSum
      }
        .otherwise(innerIndex := innerIndex + 1)
    }
    .elsewhen(state === NetworkState.SoftmaxSum) {
      val base = (outputIndex / lastDim) * lastDim
      val sample = arena.readAsync((primaryBase + base + innerIndex).resized)
      val difference = Mux(rowMax - sample > 255, U(255), (rowMax - sample).asUInt).resize(8)
      val next = exponentialSum + softmaxLut(difference)
      exponentialSum := next
      when(innerIndex === lastDim - 1) {
        innerIndex := 0
        state := NetworkState.SoftmaxOutput
      }.otherwise {
        innerIndex := innerIndex + 1
      }
    }
    .elsewhen(state === NetworkState.SoftmaxOutput) {
      val sample = arena.readAsync((primaryBase + outputIndex).resized)
      val difference = Mux(rowMax - sample > 255, U(255), (rowMax - sample).asUInt).resize(8)
      val probability = (softmaxLut(difference) * 128 + exponentialSum / 2) / exponentialSum
      arena.write(
        (outputBase + outputIndex).resized,
        Mux(probability > 127, S(127, 32 bits), probability.asSInt.resize(32))
      )
      when(outputIndex === outputElements - 1)(finishNode())
        .elsewhen(outputIndex % lastDim === lastDim - 1) {
          outputIndex := outputIndex + 1
          innerIndex := 0
          state := NetworkState.SoftmaxMax
        }
        .otherwise(outputIndex := outputIndex + 1)
    }
    .elsewhen(state === NetworkState.Score) {
      when(io.scoreReady) {
        val sample = arena.readAsync((ir.tensors(ir.outputTensor).offset + outputIndex).resized)
        when(sample > highestScore) {
          highestScore := sample
          winningClass := outputIndex.resized
        }
        when(outputIndex === ir.scoreCount - 1) {
          when(sample > highestScore)(winningClass := outputIndex.resized)
          state := NetworkState.Classification
        }.otherwise(outputIndex := outputIndex + 1)
      }
    }
    .elsewhen(state === NetworkState.Classification) {
      when(io.classReady) {
        state := NetworkState.Input
        inputIndex := 0
      }
    }
}
object OpenAccelNetworkGen {
  def main(args: Array[String]): Unit = {
    require(args.length >= 6)
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val ir = NetworkIr.load(Paths.get(args(1)).toAbsolutePath)
    SpinalConfig(
      targetDirectory = target.toString,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(new OpenAccelNetwork(ir))
  }
}
