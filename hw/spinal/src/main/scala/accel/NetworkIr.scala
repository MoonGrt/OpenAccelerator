package accel

import java.nio.file.{Files, Path}
import ujson.{Null, Value}

/** Immutable, backend-local view of the neutral OpenAccel IR.
  *
  * JSON is consumed only while SpinalHDL elaborates the design. The generated circuit contains
  * constant descriptor tables; it never parses JSON at run time and does not depend on another HDL
  * backend.
  */
private[accel] final case class TensorDescriptor(
    offset: Int,
    elements: Int,
    shape: Vector[Int],
    int32: Boolean
) {
  val rank: Int = shape.length
  val dimensions: Vector[Int] = shape.padTo(4, 1)
}

private[accel] final case class ParameterDescriptor(
    id: Int,
    base: Int,
    count: Int,
    byteWidth: Int,
    signed: Boolean,
    encoding: Int
)

private[accel] object ParameterEncoding {
  val Dense = 0
  val Int32 = 1
  val Int4 = 2
  val Sparse2of4 = 3
}

private[accel] final case class NodeDescriptor(
    opcode: Int,
    input0: Int,
    input1: Int,
    output: Int,
    transposeA: Boolean,
    transposeB: Boolean,
    weight: Int,
    bias: Int,
    gamma: Int,
    beta: Int,
    cosine: Int,
    sine: Int,
    vocabularySize: Int,
    embeddingDim: Int,
    gatherAxisDimension: Int,
    gatherInnerSize: Int,
    gatherIndexCount: Int,
    value: Int,
    multiplier: Int,
    shift: Int,
    kernelH: Int,
    kernelW: Int,
    strideH: Int,
    strideW: Int,
    dilationH: Int,
    dilationW: Int,
    paddingH: Int,
    paddingW: Int,
    padding: Vector[Int],
    constant: Int,
    groups: Int,
    outFeatures: Int,
    parameter: Int,
    axis: Int,
    permutation: Vector[Int],
    starts: Vector[Int],
    steps: Vector[Int],
    scaleH: Int,
    scaleW: Int,
    requantShift: Int,
    requantChannelMultiplier: Int,
    requantChannelShift: Int,
    requantChannelCount: Int,
    requantChannelInner: Int,
    requantMultiplier: Int,
    requantRightShift: Int,
    requantDivisor: Int
)

private[accel] final case class NetworkIr(
    tensors: Vector[TensorDescriptor],
    parameters: Vector[ParameterDescriptor],
    nodes: Vector[NodeDescriptor],
    inputElements: Int,
    scoreCount: Int,
    arenaWords: Int,
    parameterElements: Int,
    matrixWeightWidth: Int,
    matrixSparse2of4: Boolean,
    outputTensor: Int,
    gelu: Vector[Int],
    softmax: Vector[Int],
    sigmoid: Vector[Int],
    tanh: Vector[Int],
    silu: Vector[Int]
) {
  private val parametersByBase = parameters.map(parameter => parameter.base -> parameter).toMap

  def parameterEncodingAt(base: Int): Int =
    parametersByBase.get(base).map(_.encoding).getOrElse(ParameterEncoding.Dense)
}

private[accel] object NetworkIr {
  private def integer(value: Value): Int = value.num.toInt

  /** Parse the validated compiler output used during hardware elaboration.
    *
    * The software compiler owns schema validation and shape inference. This backend-local parser
    * deliberately performs only representation conversion plus basic non-empty checks.
    */
  def load(path: Path): NetworkIr = {
    val root = ujson.read(Files.readString(path))
    val parameterJson = root("parameter_tensors").arr.toVector
    val parameterBases =
      parameterJson.map(item => integer(item("id")) -> integer(item("element_offset"))).toMap

    def attribute(node: Value, key: String, default: Int = 0): Int =
      node.obj.get("attrs").flatMap(_.obj.get(key)).map(integer).getOrElse(default)
    def attributeArray(node: Value, key: String, default: Vector[Int]): Vector[Int] =
      node.obj
        .get("attrs")
        .flatMap(_.obj.get(key))
        .map(_.arr.map(integer).toVector)
        .getOrElse(default)
    def pair(node: Value, key: String, index: Int, default: Int = 1): Int =
      attributeArray(node, key, Vector(default, default)).padTo(2, default)(index)
    def binding(node: Value, key: String): Int =
      node.obj
        .get("parameters")
        .flatMap(_.obj.get(key))
        .map(value => parameterBases(integer(value)))
        .getOrElse(-1)
    def requant(node: Value, key: String, default: Int = -1): Int = {
      val explicit = node.obj.get("requantize").filter(_ != Null)
      val source =
        explicit.orElse(if (node("op").str == "requantize") node.obj.get("attrs") else None)
      source.flatMap(_.obj.get(key)).map(integer).getOrElse(default)
    }
    def lut(name: String): Vector[Int] = root(name).arr.map(integer).toVector

    // Tensor offsets refer to the statically reused activation arena.
    val tensors = root("tensors").arr.map { tensor =>
      TensorDescriptor(
        integer(tensor("arena_offset")),
        integer(tensor("elements")),
        tensor("shape").arr.map(integer).toVector,
        tensor("dtype").str == "int32"
      )
    }.toVector
    // Parameter offsets are element offsets, not byte offsets in parameters.bin.
    val parameters = parameterJson.map { parameter =>
      ParameterDescriptor(
        integer(parameter("id")),
        integer(parameter("element_offset")),
        integer(parameter("count")),
        if (parameter("dtype").str == "int32-le") 4 else 1,
        parameter("dtype").str != "uint8",
        integer(parameter("encoding"))
      )
    }
    // Bind parameter tensor IDs to physical parameter-memory bases at elaboration time.
    val nodes = root("nodes").arr.map { node =>
      val inputs = node("inputs").arr
      val input0 = integer(inputs(0))
      val input1 = if (inputs.size > 1) integer(inputs(1)) else -1
      val axis = attribute(node, "axis", -1)
      val gather = node("op").str == "gather"
      val gatherAxisDimension = if (gather) tensors(input0).shape(axis) else 0
      val gatherInnerSize = if (gather) tensors(input0).shape.drop(axis + 1).product else 0
      val gatherIndexCount = if (gather) tensors(input1).elements else 0
      val output = integer(node("output"))
      val requantAxis = requant(node, "axis", -1)
      val requantChannelCount =
        if (requantAxis >= 0) tensors(output).shape(requantAxis) else 0
      val requantChannelInner =
        if (requantAxis >= 0) tensors(output).shape.drop(requantAxis + 1).product else 1
      val padding = attributeArray(node, "padding", Vector(0, 0, 0, 0)).padTo(4, 0)
      val permutation = attributeArray(node, "order", Vector(0, 1, 2, 3)).padTo(4, 0)
      val starts = attributeArray(node, "starts", Vector(0, 0, 0, 0)).padTo(4, 0)
      val steps = attributeArray(node, "steps", Vector(1, 1, 1, 1)).padTo(4, 1)
      NodeDescriptor(
        integer(node("opcode")),
        input0,
        input1,
        output,
        node.obj.get("attrs").flatMap(_.obj.get("transpose_a")).exists(_.bool),
        node.obj.get("attrs").flatMap(_.obj.get("transpose_b")).exists(_.bool),
        binding(node, "weight"),
        binding(node, "bias"),
        binding(node, "gamma"),
        binding(node, "beta"),
        binding(node, "cosine"),
        binding(node, "sine"),
        attribute(node, "vocab_size"),
        attribute(node, "embedding_dim"),
        gatherAxisDimension,
        gatherInnerSize,
        gatherIndexCount,
        binding(node, "value"),
        binding(node, "multiplier"),
        binding(node, "shift"),
        pair(node, "kernel", 0),
        pair(node, "kernel", 1),
        pair(node, "stride", 0),
        pair(node, "stride", 1),
        pair(node, "dilation", 0),
        pair(node, "dilation", 1),
        pair(node, "padding", 0, 0),
        pair(node, "padding", 1, 0),
        padding,
        attribute(node, "value", 0),
        attribute(node, "groups", 1),
        attribute(node, "out_features"),
        attribute(node, "parameter", attribute(node, "output_scale")),
        axis,
        permutation,
        starts,
        steps,
        pair(node, "scale", 0),
        pair(node, "scale", 1),
        parameterBases.getOrElse(requant(node, "shift"), -1),
        parameterBases.getOrElse(requant(node, "multipliers"), -1),
        parameterBases.getOrElse(requant(node, "shifts"), -1),
        requantChannelCount,
        requantChannelInner,
        requant(node, "multiplier", 0),
        requant(node, "right_shift", 0),
        requant(node, "divisor", 0)
      )
    }.toVector

    require(tensors.nonEmpty, "network IR must contain at least one tensor")
    require(nodes.nonEmpty, "network IR must contain at least one node")
    NetworkIr(
      tensors,
      parameters,
      nodes,
      integer(root("input_elements")),
      integer(root("score_count")),
      integer(root("activation_arena_words")),
      math.max(1, integer(root("parameter_elements"))),
      integer(root("matrix_weight_width")),
      root("matrix_sparse_2_of_4").bool,
      integer(root("output_tensor")),
      lut("gelu_q4_lut"),
      lut("softmax_q7_lut"),
      lut("sigmoid_q7_lut"),
      lut("tanh_q7_lut"),
      lut("silu_q4_lut")
    )
  }
}
