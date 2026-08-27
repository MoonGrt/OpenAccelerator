package accel

import chisel3._
import chisel3.util._
import java.nio.file.{Files, Paths}

/** Native Chisel implementation of the IR-v4 network controller.
  *
  * The compiler resolves graph topology, tensor lifetimes, shapes, and parameter bindings before
  * elaboration. This module therefore executes a compact table of immutable descriptors. It owns
  * only run-time state: parameter loading, one input transaction, node execution, and result
  * streaming.
  */
private final class OpenAccelNetworkCore(ir: NetworkIr) extends Module {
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
  val gelu = VecInit(ir.gelu.map(_.S(8.W)))
  val softmaxLut = VecInit(ir.softmax.map(_.U(16.W)))
  val sigmoid = VecInit(ir.sigmoid.map(_.S(8.W)))
  val tanh = VecInit(ir.tanh.map(_.S(8.W)))
  val silu = VecInit(ir.silu.map(_.S(8.W)))

  // Activations share one compiler-allocated arena. Independent parameter counters allow IDs to
  // be loaded in an interleaved order without changing their final addresses.
  val arena = Mem(ir.arenaWords, SInt(32.W))
  val params = Mem(ir.parameterElements, SInt(32.W))
  val parameterCount = RegInit(VecInit(Seq.fill(math.max(1, ir.parameters.size))(0.U(32.W))))
  val parameterBaseTable = ints(if (ir.parameters.nonEmpty) ir.parameters.map(_.base) else Seq(0))
  val parameterLimitTable = ints(if (ir.parameters.nonEmpty) ir.parameters.map(_.count) else Seq(0))
  val parameterWidthTable = ints(
    if (ir.parameters.nonEmpty) ir.parameters.map(_.byteWidth) else Seq(1)
  )
  val parameterSignedTable = bools(
    if (ir.parameters.nonEmpty) ir.parameters.map(_.signed) else Seq(true)
  )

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
  val highestScore = RegInit("h80000000".U(32.W).asSInt)
  val winningClass = RegInit(0.U(16.W))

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
  def tensorDimension(t: UInt, a: UInt) = MuxLookup(a, tensorDim3Table(t).asUInt)(
    Seq(
      0.U -> tensorDim0Table(t).asUInt,
      1.U -> tensorDim1Table(t).asUInt,
      2.U -> tensorDim2Table(t).asUInt
    )
  )
  def decodeCoordinates(t: UInt, index: UInt): Vec[UInt] = {
    val c = Wire(Vec(4, UInt(32.W)))
    c.foreach(_ := 0.U)
    switch(tensorRankTable(t).asUInt) {
      is(1.U)(c(0) := index)
      is(2.U) {
        c(0) := index / tensorDim1Table(t).asUInt
        c(1) := index % tensorDim1Table(t).asUInt
      }
      is(3.U) {
        c(0) := index / (tensorDim1Table(t).asUInt * tensorDim2Table(t).asUInt)
        c(1) := (index / tensorDim2Table(t).asUInt) % tensorDim1Table(t).asUInt
        c(2) := index % tensorDim2Table(t).asUInt
      }
      is(4.U) {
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
  def flattenCoordinates(t: UInt, c: Vec[UInt]) = MuxLookup(tensorRankTable(t).asUInt, c(0))(
    Seq(
      2.U -> (c(0) * tensorDim1Table(t).asUInt + c(1)),
      3.U -> ((c(0) * tensorDim1Table(t).asUInt + c(1)) * tensorDim2Table(t).asUInt + c(2)),
      4.U -> (((c(0) * tensorDim1Table(t).asUInt + c(1)) * tensorDim2Table(t).asUInt + c(
        2
      )) * tensorDim3Table(t).asUInt + c(3))
    )
  )
  val outputCoordinates = decodeCoordinates(outputTensor, outputIndex)
  val sourceCoordinates = Wire(Vec(4, UInt(32.W)))
  sourceCoordinates := outputCoordinates

  // Operators in one family share a scalar datapath and differ in address generation or the final
  // transform. The compiler has already established a legal topological execution order.
  val linear = currentOpcode === Linear.S
  val conv =
    currentOpcode === Conv.S || currentOpcode === Depthwise.S || currentOpcode === Pointwise.S
  val matrix = currentOpcode === MatMul.S
  val maxPool = currentOpcode === MaxPool.S
  val avgPool = currentOpcode === AvgPool.S
  val reduction =
    currentOpcode === Gap.S || currentOpcode === Mean.S || currentOpcode === ReduceSum.S || currentOpcode === ReduceMax.S
  val layerNorm = currentOpcode === LayerNorm.S || currentOpcode === AffineLayerNorm.S
  val lastDim =
    MuxLookup(tensorRankTable(primaryTensor).asUInt, tensorDim0Table(primaryTensor).asUInt)(
      Seq(
        2.U -> tensorDim1Table(primaryTensor).asUInt,
        3.U -> tensorDim2Table(primaryTensor).asUInt,
        4.U -> tensorDim3Table(primaryTensor).asUInt
      )
    )
  val groupIn = tensorDim0Table(primaryTensor).asUInt / nodeGroupsTable(nodeIndex).asUInt
  val groupOut = tensorDim0Table(outputTensor).asUInt / nodeGroupsTable(nodeIndex).asUInt
  val convInner =
    groupIn * nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt
  val outputChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)
  val outputRow =
    (outputIndex / tensorDim2Table(outputTensor).asUInt) % tensorDim1Table(outputTensor).asUInt
  val outputColumn = outputIndex % tensorDim2Table(outputTensor).asUInt
  val localChannel =
    innerIndex / (nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt)
  val kernelRow =
    (innerIndex / nodeKernelWidthTable(nodeIndex).asUInt) % nodeKernelHeightTable(nodeIndex).asUInt
  val kernelColumn = innerIndex % nodeKernelWidthTable(nodeIndex).asUInt
  val inputChannel = (outputChannel / groupOut) * groupIn + localChannel
  val sourceRow =
    (outputRow * nodeStrideHeightTable(nodeIndex).asUInt + kernelRow * nodeDilationHeightTable(
      nodeIndex
    ).asUInt).zext - nodePaddingHeightTable(nodeIndex)
  val sourceCol =
    (outputColumn * nodeStrideWidthTable(nodeIndex).asUInt + kernelColumn * nodeDilationWidthTable(
      nodeIndex
    ).asUInt).zext - nodePaddingWidthTable(nodeIndex)
  val convInBounds =
    sourceRow >= 0.S && sourceRow < tensorDim1Table(
      primaryTensor
    ) && sourceCol >= 0.S && sourceCol < tensorDim2Table(primaryTensor)
  val convAddress =
    primaryBase + inputChannel * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + sourceRow.asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + sourceCol.asUInt
  val matrixBatch =
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt),
      0.U
    )
  val matrixM = Mux(
    tensorRankTable(outputTensor).asUInt === 3.U,
    (outputIndex / tensorDim2Table(outputTensor).asUInt) % tensorDim1Table(outputTensor).asUInt,
    outputIndex / tensorDim1Table(outputTensor).asUInt
  )
  val matrixN =
    Mux(
      tensorRankTable(outputTensor).asUInt === 3.U,
      outputIndex % tensorDim2Table(outputTensor).asUInt,
      outputIndex % tensorDim1Table(outputTensor).asUInt
    )
  val matrixK = Mux(
    tensorRankTable(outputTensor).asUInt === 3.U,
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
    tensorRankTable(outputTensor).asUInt === 3.U,
    primaryBase + matrixBatch * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + Mux(
      nodeTransposeATable(nodeIndex),
      innerIndex * tensorDim2Table(primaryTensor).asUInt + matrixM,
      matrixM * tensorDim2Table(primaryTensor).asUInt + innerIndex
    ),
    primaryBase + Mux(
      nodeTransposeATable(nodeIndex),
      innerIndex * tensorDim1Table(primaryTensor).asUInt + matrixM,
      matrixM * tensorDim1Table(primaryTensor).asUInt + innerIndex
    )
  )
  val matrixB = Mux(
    tensorRankTable(outputTensor).asUInt === 3.U,
    secondaryBase + matrixBatch * tensorDim1Table(secondaryTensor).asUInt * tensorDim2Table(
      secondaryTensor
    ).asUInt + Mux(
      nodeTransposeBTable(nodeIndex),
      matrixN * tensorDim2Table(secondaryTensor).asUInt + innerIndex,
      innerIndex * tensorDim2Table(secondaryTensor).asUInt + matrixN
    ),
    secondaryBase + Mux(
      nodeTransposeBTable(nodeIndex),
      matrixN * tensorDim1Table(secondaryTensor).asUInt + innerIndex,
      innerIndex * tensorDim1Table(secondaryTensor).asUInt + matrixN
    )
  )
  val linearA =
    primaryBase + (outputIndex / nodeOutputFeaturesTable(nodeIndex).asUInt) * lastDim + innerIndex
  val linearW = nodeWeightTable(nodeIndex).asUInt + (outputIndex % nodeOutputFeaturesTable(
    nodeIndex
  ).asUInt) * lastDim + innerIndex
  val linearB =
    nodeBiasTable(nodeIndex).asUInt + outputIndex % nodeOutputFeaturesTable(nodeIndex).asUInt
  val convW = nodeWeightTable(nodeIndex).asUInt + outputChannel * convInner + innerIndex
  val convB = nodeBiasTable(nodeIndex).asUInt + outputChannel
  val macLimit = Mux(linear, lastDim, Mux(conv, convInner, matrixK))
  val macAAddress = Mux(linear, linearA, Mux(conv, convAddress, matrixA))
  val macBAddress = Mux(linear, linearW, Mux(conv, convW, matrixB))
  val macA = Mux(!conv || convInBounds, arena.read(macAAddress), 0.S)
  val macB = Mux(matrix, arena.read(macBAddress), params.read(macBAddress))
  val macBias = Mux(matrix, 0.S, params.read(Mux(linear, linearB, convB)))
  val macNext =
    Mux(innerIndex === 0.U, s64(macBias), accumulator) + (s64(macA) * s64(macB))(63, 0).asSInt
  val poolLimit = nodeKernelHeightTable(nodeIndex).asUInt * nodeKernelWidthTable(nodeIndex).asUInt
  val poolKernelRow = innerIndex / nodeKernelWidthTable(nodeIndex).asUInt
  val poolKernelColumn = innerIndex % nodeKernelWidthTable(nodeIndex).asUInt
  val poolInputRow = (outputRow * nodeStrideHeightTable(
    nodeIndex
  ).asUInt + poolKernelRow).zext - nodePaddingHeightTable(nodeIndex)
  val poolInputColumn = (outputColumn * nodeStrideWidthTable(
    nodeIndex
  ).asUInt + poolKernelColumn).zext - nodePaddingWidthTable(nodeIndex)
  val poolInBounds =
    poolInputRow >= 0.S && poolInputRow < tensorDim1Table(
      primaryTensor
    ) && poolInputColumn >= 0.S && poolInputColumn < tensorDim2Table(primaryTensor)
  val poolAddress =
    primaryBase + outputChannel * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + poolInputRow.asUInt * tensorDim2Table(primaryTensor).asUInt + poolInputColumn.asUInt
  val axis = nodeAxisTable(nodeIndex).asUInt
  val axis4 = axis(1, 0)
  val reduceLimit =
    Mux(
      currentOpcode === Gap.S,
      tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(primaryTensor).asUInt,
      tensorDimension(primaryTensor, axis4)
    )
  for (i <- 0 until 4)
    when(i.U < axis)(sourceCoordinates(i) := outputCoordinates(i))
      .elsewhen(i.U === axis)(sourceCoordinates(i) := innerIndex)
      .otherwise {
        if (i > 0) sourceCoordinates(i) := outputCoordinates(i - 1) else sourceCoordinates(i) := 0.U
      }
  val reduceAddress =
    Mux(
      currentOpcode === Gap.S,
      primaryBase + outputIndex * reduceLimit + innerIndex,
      primaryBase + flattenCoordinates(primaryTensor, sourceCoordinates)
    )
  val copyCoord = Wire(Vec(4, UInt(32.W)))
  copyCoord := outputCoordinates
  when(currentOpcode === Permute.S) {
    copyCoord.foreach(_ := 0.U)
    for (i <- 0 until 4) when(i.U < tensorRankTable(outputTensor).asUInt) {
      switch(nodePermutationTable(i)(nodeIndex).asUInt) {
        is(0.U)(copyCoord(0) := outputCoordinates(i))
        is(1.U)(copyCoord(1) := outputCoordinates(i))
        is(2.U)(copyCoord(2) := outputCoordinates(i))
        is(3.U)(copyCoord(3) := outputCoordinates(i))
      }
    }
  }.elsewhen(currentOpcode === Slice.S) {
    for (i <- 0 until 4)
      copyCoord(i) := nodeStartsTable(i)(nodeIndex).asUInt + outputCoordinates(i) * nodeStepsTable(
        i
      )(nodeIndex).asUInt
  }.elsewhen(currentOpcode === Resize.S) {
    copyCoord(1) := outputCoordinates(1) / nodeScaleHeightTable(nodeIndex).asUInt
    copyCoord(2) := outputCoordinates(2) / nodeScaleWidthTable(nodeIndex).asUInt
  }
  val padRow = outputCoordinates(1).zext - nodePaddingTable(0)(nodeIndex)
  val padCol = outputCoordinates(2).zext - nodePaddingTable(2)(nodeIndex)
  val padValid =
    padRow >= 0.S && padRow < tensorDim1Table(
      primaryTensor
    ) && padCol >= 0.S && padCol < tensorDim2Table(primaryTensor)
  val padAddress =
    primaryBase + outputCoordinates(0) * tensorDim1Table(primaryTensor).asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + padRow.asUInt * tensorDim2Table(
      primaryTensor
    ).asUInt + padCol.asUInt
  val concatFirst = outputCoordinates(axis4) < tensorDimension(primaryTensor, axis4)
  val concatCoord = Wire(Vec(4, UInt(32.W)))
  concatCoord := outputCoordinates
  concatCoord(axis4) := Mux(
    concatFirst,
    outputCoordinates(axis4),
    outputCoordinates(axis4) - tensorDimension(primaryTensor, axis4)
  )
  val copyAddress = Mux(
    currentOpcode === Permute.S || currentOpcode === Slice.S || currentOpcode === Resize.S,
    primaryBase + flattenCoordinates(primaryTensor, copyCoord),
    Mux(
      currentOpcode === Pad2D.S,
      padAddress,
      Mux(
        currentOpcode === Concat.S,
        Mux(
          concatFirst,
          primaryBase + flattenCoordinates(primaryTensor, concatCoord),
          secondaryBase + flattenCoordinates(secondaryTensor, concatCoord)
        ),
        primaryBase + outputIndex
      )
    )
  )
  val copyA = Mux(
    currentOpcode === Pad2D.S && !padValid,
    nodeConstantTable(nodeIndex),
    arena.read(copyAddress)
  )
  val copyB = arena.read(secondaryBase + outputIndex)
  val batchNormChannel =
    outputIndex / (tensorDim1Table(outputTensor).asUInt * tensorDim2Table(outputTensor).asUInt)

  // Parameter traffic has priority over image traffic, avoiding ambiguous same-cycle transfers.
  // Score and class state advance only when their consumers assert ready.
  val parametersFull =
    if (ir.parameters.isEmpty) true.B
    else
      ir.parameters.indices.map(i => parameterCount(i) === ir.parameters(i).count.U).reduce(_ && _)
  val validParameterId = if (ir.parameters.isEmpty) false.B else io.paramId < ir.parameters.size.U
  val selectedParameter =
    if (ir.parameters.size <= 1) 0.U else io.paramId(log2Ceil(ir.parameters.size) - 1, 0)
  io.paramReady := state === Input && inputIndex === 0.U && validParameterId && parameterCount(
    selectedParameter
  ) < parameterLimitTable(selectedParameter).asUInt
  io.inputReady := state === Input && parametersFull && io.enable && !io.paramValid
  io.scoreValid := state === Score
  io.scoreIndex := outputIndex(15, 0)
  io.scoreData := arena.read(ir.tensors(ir.outputTensor).offset.U + outputIndex)
  io.classValid := state === Classification
  io.classData := winningClass

  // Common completion and requantization helpers keep every operator family bit-exact.
  def finishNode(): Unit = {
    outputIndex := 0.U
    innerIndex := 0.U
    accumulator := 0.S
    rowSum := 0.S
    when(nodeIndex === (ir.nodes.size - 1).U) {
      state := Score
      highestScore := "h80000000".U(32.W).asSInt
      winningClass := 0.U
    }
      .otherwise {
        nodeIndex := nodeIndex + 1.U
        state := Dispatch
      }
  }
  def writeResult(value: SInt): Unit =
    arena.write(
      outputBase + outputIndex,
      Mux(tensorInt32Table(outputTensor), value(31, 0).asSInt, sat8(value))
    )
  def requant(value: SInt): SInt = {
    val shiftBase = nodeRequantShiftTable(nodeIndex)
    val shifted = roundDiv(value, (1.S(64.W) << params.read(shiftBase.asUInt)(5, 0)).asSInt)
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
        nodeRequantMultiplierTable(nodeIndex) > 0.S,
        multiplied,
        Mux(nodeRequantDivisorTable(nodeIndex) > 0.S, divided, value)
      )
    )
  }

  // Exactly one phase is active per cycle: load, dispatch, execute, or stream results.
  when(state === Input) {
    when(io.paramValid && io.paramReady) {
      val byte =
        Mux(
          parameterSignedTable(selectedParameter),
          io.paramData(7, 0).asSInt.pad(32),
          io.paramData(7, 0).zext
        )
      params.write(
        parameterBaseTable(selectedParameter).asUInt + parameterCount(selectedParameter),
        Mux(parameterWidthTable(selectedParameter) === 1.S, byte, io.paramData)
      )
      parameterCount(selectedParameter) := parameterCount(selectedParameter) + 1.U
    }.elsewhen(io.inputValid && io.inputReady) {
      arena.write(ir.tensors.head.offset.U + inputIndex, io.inputData.pad(32))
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
    variance := 0.S
    when(linear || conv || matrix)(state := Mac)
      .elsewhen(maxPool || avgPool)(state := Pool)
      .elsewhen(reduction)(state := Reduce)
      .elsewhen(layerNorm)(state := LayerNormSum)
      .elsewhen(currentOpcode === Softmax.S)(state := SoftmaxMax)
      .otherwise(state := Copy)
  }.elsewhen(state === Mac) {
    when(innerIndex === macLimit - 1.U) {
      writeResult(requant(macNext))
      innerIndex := 0.U
      accumulator := 0.S
      when(outputIndex === outputElements - 1.U)(finishNode()).otherwise(
        outputIndex := outputIndex + 1.U
      )
    }.otherwise {
      accumulator := macNext
      innerIndex := innerIndex + 1.U
    }
  }.elsewhen(state === Copy) {
    val transformed = WireDefault(s64(copyA))
    switch(currentOpcode) {
      is(Relu.S)(transformed := Mux(copyA < 0.S, 0.S, s64(copyA)))
      is(Relu6.S) {
        transformed := Mux(
          copyA < 0.S,
          0.S,
          Mux(copyA > nodeParameterTable(nodeIndex), s64(nodeParameterTable(nodeIndex)), s64(copyA))
        )
      }
      is(Leaky.S) {
        transformed := Mux(
          copyA < 0.S,
          roundDiv(s64(copyA) * nodeParameterTable(nodeIndex), 128.S),
          s64(copyA)
        )
      }
      is(HardSwish.S) {
        transformed := Mux(
          copyA <= -48.S,
          0.S,
          Mux(copyA >= 48.S, s64(copyA), roundDiv(s64(copyA) * (copyA + 48.S), 96.S))
        )
      }
      is(Gelu.S)(transformed := gelu((copyA(7, 0).asUInt + 128.U)(7, 0)).pad(64))
      is(Sigmoid.S)(transformed := sigmoid((copyA(7, 0).asUInt + 128.U)(7, 0)).pad(64))
      is(Tanh.S)(transformed := tanh((copyA(7, 0).asUInt + 128.U)(7, 0)).pad(64))
      is(Silu.S)(transformed := silu((copyA(7, 0).asUInt + 128.U)(7, 0)).pad(64))
      is(Add.S)(transformed := s64(copyA) + s64(copyB))
      is(Multiply.S)(transformed := requant((s64(copyA) * s64(copyB))(63, 0).asSInt))
      is(Maximum.S)(transformed := Mux(copyA > copyB, s64(copyA), s64(copyB)))
      is(Minimum.S)(transformed := Mux(copyA < copyB, s64(copyA), s64(copyB)))
      is(ParameterAdd.S) {
        transformed := s64(copyA) + s64(params.read(nodeValueTable(nodeIndex).asUInt + outputIndex))
      }
      is(BatchNorm.S) {
        transformed := roundDiv(
          s64(copyA) * s64(
            params.read(nodeMultiplierTable(nodeIndex).asUInt + batchNormChannel)
          ) + s64(
            params.read(nodeBiasTable(nodeIndex).asUInt + batchNormChannel)
          ),
          (1.S(64.W) << params.read(nodeShiftTable(nodeIndex).asUInt + batchNormChannel)(
            5,
            0
          )).asSInt
        )
      }
      is(Requantize.S)(transformed := requant(s64(copyA)))
    }
    writeResult(transformed)
    when(outputIndex === outputElements - 1.U)(finishNode()).otherwise(
      outputIndex := outputIndex + 1.U
    )
  }.elsewhen(state === Pool) {
    val sample = Mux(poolInBounds, arena.read(poolAddress), Mux(avgPool, 0.S, -128.S))
    val next = Mux(
      maxPool,
      Mux(innerIndex === 0.U || sample > accumulator, s64(sample), accumulator),
      accumulator + s64(sample)
    )
    when(innerIndex === poolLimit - 1.U) {
      writeResult(Mux(avgPool, roundDiv(next, poolLimit.zext), next))
      innerIndex := 0.U
      accumulator := 0.S
      when(outputIndex === outputElements - 1.U)(finishNode()).otherwise(
        outputIndex := outputIndex + 1.U
      )
    }.otherwise {
      accumulator := next
      innerIndex := innerIndex + 1.U
    }
  }.elsewhen(state === Reduce) {
    val sample = arena.read(reduceAddress)
    val next = Mux(
      currentOpcode === ReduceMax.S,
      Mux(innerIndex === 0.U || sample > accumulator, s64(sample), accumulator),
      accumulator + s64(sample)
    )
    when(innerIndex === reduceLimit - 1.U) {
      writeResult(
        Mux(
          currentOpcode === Gap.S || currentOpcode === Mean.S,
          roundDiv(next, reduceLimit.zext),
          next
        )
      )
      innerIndex := 0.U
      accumulator := 0.S
      when(outputIndex === outputElements - 1.U)(finishNode()).otherwise(
        outputIndex := outputIndex + 1.U
      )
    }.otherwise {
      accumulator := next
      innerIndex := innerIndex + 1.U
    }
  }.elsewhen(state === LayerNormSum) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val next = rowSum + s64(arena.read(primaryBase + rowBase + innerIndex))
    when(innerIndex === lastDim - 1.U) {
      rowMean := next / lastDim.zext
      rowSum := 0.S
      variance := 0.S
      innerIndex := 0.U
      state := LayerNormVariance
    }
      .otherwise {
        rowSum := next
        innerIndex := innerIndex + 1.U
      }
  }.elsewhen(state === LayerNormVariance) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val difference = s64(arena.read(primaryBase + rowBase + innerIndex)) - rowMean
    val next = variance + difference * difference
    when(innerIndex === lastDim - 1.U) {
      val root = isqrt((next / lastDim.zext).asUInt)
      denominator := Mux(root === 0.U, 1.U, root)
      innerIndex := 0.U
      state := LayerNormOutput
    }
      .otherwise {
        variance := next
        innerIndex := innerIndex + 1.U
      }
  }.elsewhen(state === LayerNormOutput) {
    val difference = s64(arena.read(primaryBase + outputIndex)) - rowMean
    val normalized = difference * 16.S / denominator.zext
    val affine =
      roundDiv(
        normalized * s64(params.read(nodeGammaTable(nodeIndex).asUInt + outputIndex % lastDim)),
        64.S
      ) + s64(
        params.read(nodeBetaTable(nodeIndex).asUInt + outputIndex % lastDim)
      )
    writeResult(Mux(currentOpcode === AffineLayerNorm.S, affine, normalized))
    when(outputIndex === outputElements - 1.U)(finishNode())
      .elsewhen(outputIndex % lastDim === lastDim - 1.U) {
        outputIndex := outputIndex + 1.U
        innerIndex := 0.U
        rowSum := 0.S
        state := LayerNormSum
      }
      .otherwise(outputIndex := outputIndex + 1.U)
  }.elsewhen(state === SoftmaxMax) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val sample = arena.read(primaryBase + rowBase + innerIndex)
    when(innerIndex === 0.U || sample > rowMax)(rowMax := sample)
    when(innerIndex === lastDim - 1.U) {
      innerIndex := 0.U
      exponentialSum := 0.U
      state := SoftmaxSum
    }.otherwise {
      innerIndex := innerIndex + 1.U
    }
  }.elsewhen(state === SoftmaxSum) {
    val rowBase = (outputIndex / lastDim) * lastDim
    val sample = arena.read(primaryBase + rowBase + innerIndex)
    val d = Mux(rowMax - sample > 255.S, 255.U, (rowMax - sample).asUInt)(7, 0)
    val next = exponentialSum + softmaxLut(d)
    exponentialSum := next
    when(innerIndex === lastDim - 1.U) {
      innerIndex := 0.U
      state := SoftmaxOutput
    }.otherwise {
      innerIndex := innerIndex + 1.U
    }
  }.elsewhen(state === SoftmaxOutput) {
    val sample = arena.read(primaryBase + outputIndex)
    val d = Mux(rowMax - sample > 255.S, 255.U, (rowMax - sample).asUInt)(7, 0)
    val probability = (softmaxLut(d) * 128.U + exponentialSum / 2.U) / exponentialSum
    arena.write(outputBase + outputIndex, Mux(probability > 127.U, 127.S, probability.asSInt))
    when(outputIndex === outputElements - 1.U)(finishNode())
      .elsewhen(outputIndex % lastDim === lastDim - 1.U) {
        outputIndex := outputIndex + 1.U
        innerIndex := 0.U
        state := SoftmaxMax
      }
      .otherwise(outputIndex := outputIndex + 1.U)
  }.elsewhen(state === Score) {
    when(io.scoreReady) {
      val sample = arena.read(ir.tensors(ir.outputTensor).offset.U + outputIndex)
      when(sample > highestScore) {
        highestScore := sample
        winningClass := outputIndex(15, 0)
      }
      when(outputIndex === (ir.scoreCount - 1).U) {
        when(sample > highestScore)(winningClass := outputIndex(15, 0))
        state := Classification
      }.otherwise(outputIndex := outputIndex + 1.U)
    }
  }.elsewhen(state === Classification)(when(io.classReady) {
    state := Input
    inputIndex := 0.U
  })
}

/** Flat ABI wrapper used by the runtime and Verilator.
  *
  * Behavioral logic belongs in [[OpenAccelNetworkCore]]; this wrapper only preserves public port
  * names and the synchronous active-high reset contract.
  */
final class OpenAccelNetwork(ir: NetworkIr) extends RawModule {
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
    val core = Module(new OpenAccelNetworkCore(ir))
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
      args.length >= 6,
      "usage: OpenAccelNetworkElaborate target-dir network-ir.json backend-root array-m array-n array-max-k"
    )
    val target = Paths.get(args(0)).toAbsolutePath
    Files.createDirectories(target)
    val ir = NetworkIr.load(Paths.get(args(1)).toAbsolutePath)
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new OpenAccelNetwork(ir),
      Array("--target-dir", target.toString),
      Array("--disable-all-randomization")
    )
  }
}
