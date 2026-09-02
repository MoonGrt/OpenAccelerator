package accel

import java.nio.file.{Files, Path}
import ujson.Value

/** One physical activation buffer in a compiler-generated CNN mapping. */
private[accel] final case class CnnBuffer(
    tensor: Int,
    offset: Int,
    elements: Int,
    width: Int,
    readers: Vector[Int],
    readPorts: Int
)

/** One graph node and its fixed structural-routing metadata.
  *
  * Arithmetic attributes remain in [[NodeDescriptor]]. This contract owns only information that
  * differs from the sequential IR arena: dependency edges, alias-resolved storage IDs, and the
  * non-overlapping physical addresses required when independent branches run concurrently.
  */
private[accel] final case class CnnMappedNode(
    index: Int,
    instance: String,
    family: String,
    component: String,
    inputs: Vector[Int],
    inputStorage: Vector[Int],
    inputBases: Vector[Int],
    output: Int,
    outputStorage: Int,
    outputBase: Int,
    dependencies: Vector[Int],
    executionOpcode: Int,
    fusedActivation: Int,
    fusedParameter: Int,
    fusedChild: Int
)

private[accel] final case class CnnStructure(
    abiVersion: Int,
    mapping: String,
    inputTensor: Int,
    outputTensor: Int,
    storageWords: Int,
    convMacLanes: Int,
    depthwiseChannelLanes: Int,
    buffers: Vector[CnnBuffer],
    tensorStorage: Map[Int, Int],
    nodes: Vector[CnnMappedNode],
    sharedEngines: Vector[CnnMappedNode]
) {
  def structural: Boolean = mapping == "structural"

  /** Reject a stale or internally inconsistent structure before RTL elaboration starts. */
  def validate(ir: NetworkIr): Unit = {
    require(nodes.size == ir.nodes.size, "structure and network IR node counts differ")
    require(inputTensor == 0, s"unexpected CNN input tensor $inputTensor")
    require(outputTensor == ir.outputTensor, "structure and network IR outputs differ")
    require(storageWords > 0, "CNN structure must allocate activation storage")
    require(Set(1, 2, 4, 8).contains(convMacLanes), "invalid convolution MAC lane count")
    require(Set(1, 2, 4, 8).contains(depthwiseChannelLanes), "invalid depthwise channel lane count")
    require(buffers.map(_.tensor).distinct.size == buffers.size, "duplicate physical buffer")
    require(buffers.forall(buffer => buffer.offset >= 0 && buffer.elements > 0))
    require(buffers.forall(buffer => buffer.offset + buffer.elements <= storageWords))
    require(buffers.forall(buffer => buffer.width == 8 || buffer.width == 32))
    require(buffers.forall(buffer => buffer.readPorts == math.max(1, buffer.readers.distinct.size)))
    require(tensorStorage.keySet == ir.tensors.indices.toSet, "tensor-storage map is incomplete")

    val producer = nodes.map(node => node.output -> node.index).toMap
    nodes.foreach { node =>
      val descriptor = ir.nodes(node.index)
      require(node.inputs == Vector(descriptor.input0, descriptor.input1).filter(_ >= 0))
      require(node.output == descriptor.output)
      require(node.inputStorage.size == node.inputs.size)
      require(node.inputBases.size == node.inputs.size)
      require(node.dependencies == node.dependencies.distinct.sorted)
      require(node.dependencies.forall(_ < node.index), s"node ${node.index} has a forward dependency")
      val expectedDependencies = node.inputs.flatMap(producer.get).distinct.sorted
      require(node.dependencies == expectedDependencies, s"node ${node.index} dependencies are stale")
      require(node.inputStorage == node.inputs.map(tensorStorage))
      val expectedOutputStorage =
        if (node.fusedChild >= 0) tensorStorage(nodes(node.fusedChild).output)
        else tensorStorage(node.output)
      require(node.outputStorage == expectedOutputStorage)
      require(node.inputBases == node.inputStorage.map(storageBase))
      require(node.outputBase == storageBase(node.outputStorage))
      require(node.executionOpcode > 0, s"node ${node.index} has an invalid execution opcode")
      require(node.fusedActivation >= -1)
      require(node.fusedChild >= -1 && node.fusedChild < nodes.size)
      if (node.fusedChild >= 0) {
        require(node.fusedActivation > 0, s"node ${node.index} fusion has no activation opcode")
        require(nodes(node.fusedChild).family == "view")
      }
    }
  }

  private def storageBase(storage: Int): Int =
    buffers.find(_.tensor == storage).map(_.offset).getOrElse(
      throw new IllegalArgumentException(s"missing physical buffer for storage tensor $storage")
    )
}

private[accel] object CnnStructure {
  val AbiVersion = 9
  private val componentTypes = Set(
    "ConvNode",
    "ActivationNode",
    "PoolNode",
    "LinearNode",
    "NormalizationNode",
    "ReductionNode",
    "TensorNode",
    "TensorView"
  )

  private def integer(value: Value): Int = value.num.toInt
  private def integers(value: Value): Vector[Int] = value.arr.map(integer).toVector

  private def mappedNode(value: Value, shared: Boolean = false): CnnMappedNode =
    CnnMappedNode(
      if (shared) -1 else integer(value("index")),
      value("instance").str,
      value("family").str,
      value("component").str,
      if (shared) Vector.empty else integers(value("inputs")),
      if (shared) Vector.empty else integers(value("input_storage")),
      if (shared) Vector.empty else integers(value("input_bases")),
      if (shared) -1 else integer(value("output")),
      if (shared) -1 else integer(value("output_storage")),
      if (shared) 0 else integer(value("output_base")),
      if (shared) Vector.empty else integers(value("dependencies")),
      if (shared) 1 else integer(value("execution_opcode")),
      if (shared) -1 else integer(value("fused_activation")),
      if (shared) 0 else integer(value("fused_parameter")),
      if (shared) -1 else integer(value("fused_child"))
    )

  def load(path: Path, ir: NetworkIr): CnnStructure = {
    val root = ujson.read(Files.readString(path))
    val structure = CnnStructure(
      integer(root("structure_abi_version")),
      root("mapping").str,
      integer(root("input_tensor")),
      integer(root("output_tensor")),
      integer(root("storage_words")),
      integer(root("conv_mac_lanes")),
      integer(root("depthwise_channel_lanes")),
      root("buffers").arr.map { value =>
        CnnBuffer(
          integer(value("tensor")),
          integer(value("storage_offset")),
          integer(value("elements")),
          integer(value("width")),
          integers(value("readers")),
          integer(value("read_ports"))
        )
      }.toVector,
      root("tensor_storage").obj.map { case (tensor, storage) => tensor.toInt -> integer(storage) }.toMap,
      root("nodes").arr.map(mappedNode(_)).toVector,
      root("shared_engines").arr.map(mappedNode(_, shared = true)).toVector
    )
    require(structure.abiVersion == AbiVersion, s"unsupported structure ABI ${structure.abiVersion}")
    require(Set("structural", "shared")(structure.mapping), s"invalid mapping ${structure.mapping}")
    require(
      (structure.nodes ++ structure.sharedEngines).forall(node => componentTypes(node.component)),
      "structure contains an unknown component type"
    )
    require(structure.nodes.map(_.index) == structure.nodes.indices)
    require(structure.nodes.map(_.instance).distinct.size == structure.nodes.size)
    structure.validate(ir)
    structure
  }
}
