package operators

import chisel3.RawModule
import compute.primitive.{
  DotProduct,
  Int4DotProduct,
  MixedPrecisionDotProduct,
  PerChannelRequantize,
  Sparse2of4DotProduct
}
import memory.ParameterStore
import memory.local.{BroadcastAddressGenerator, KvTensorBuffer, ReferenceCountBuffer, TensorBuffer}
import memory.local.StreamFIFO
import memory.stream.{RoundRobinArbiter, SkidBuffer, StreamArbiter, StreamFork}
import operators.activation.ActivationLut
import operators.cnn.{ConvolutionEngine, DepthwiseChannelEngine, PoolingEngine}
import operators.norm.{AffineLayerNorm, BatchNorm, MaskedSoftmax, RMSNorm, Softmax}
import operators.reduction.{ArgMax, ReduceEngine}
import operators.tensor.{ElementwiseEngine, Pad2D, Permute, ResizeNearest2D, Slice, Split}
import operators.transformer.{EmbeddingLookup, RotaryPositionEmbedding}

/** Elaborate one public component with small, deterministic demonstration parameters. */
object ComponentElaborate {
  private def component(name: String, dataWidth: Int, accWidth: Int): RawModule = name match {
    case "DotProduct" => new DotProduct(dataWidth, accWidth)
    case "Int4DotProduct" => new Int4DotProduct(dataWidth = dataWidth, accWidth = accWidth)
    case "MixedPrecisionDotProduct" =>
      new MixedPrecisionDotProduct(dataWidth = dataWidth, accWidth = accWidth)
    case "Sparse2of4DotProduct" => new Sparse2of4DotProduct(dataWidth, accWidth)
    case "PerChannelRequantize" => new PerChannelRequantize(dataWidth, accWidth)
    case "ActivationLut" => new ActivationLut(dataWidth)
    case "ConvolutionEngine" => new ConvolutionEngine(dataWidth = dataWidth, accWidth = accWidth)
    case "DepthwiseChannelEngine" =>
      new DepthwiseChannelEngine(dataWidth = dataWidth, accWidth = accWidth)
    case "PoolingEngine" => new PoolingEngine(dataWidth = dataWidth, accWidth = accWidth)
    case "BatchNorm" => new BatchNorm(dataWidth, accWidth)
    case "AffineLayerNorm" => new AffineLayerNorm(dataWidth = dataWidth, accWidth = accWidth)
    case "RMSNorm" => new RMSNorm(dataWidth = dataWidth, accWidth = accWidth)
    case "Softmax" => new Softmax(dataWidth = dataWidth, accWidth = accWidth)
    case "MaskedSoftmax" => new MaskedSoftmax(dataWidth = dataWidth, accWidth = accWidth)
    case "RotaryPositionEmbedding" =>
      new RotaryPositionEmbedding(dataWidth = dataWidth, accWidth = accWidth)
    case "EmbeddingLookup" => new EmbeddingLookup(dataWidth = dataWidth)
    case "KvTensorBuffer" => new KvTensorBuffer(dataWidth = dataWidth)
    case "ReduceEngine" => new ReduceEngine(dataWidth, accWidth)
    case "ArgMax" => new ArgMax(accWidth)
    case "ElementwiseEngine" => new ElementwiseEngine(dataWidth, accWidth)
    case "Pad2D" => new Pad2D(padding = Seq(1, 1, 1, 1), dataWidth = dataWidth)
    case "Slice" => new Slice(Seq(2, 4), Seq(0, 0), Seq(2, 4), Seq(1, 2), dataWidth)
    case "Split" => new Split(dataWidth = dataWidth)
    case "Permute" => new Permute(Seq(2, 3), Seq(1, 0), dataWidth)
    case "ResizeNearest2D" => new ResizeNearest2D(dataWidth = dataWidth)
    case "TensorBuffer" => new TensorBuffer(dataWidth)
    case "BroadcastAddressGenerator" => new BroadcastAddressGenerator
    case "ReferenceCountBuffer" => new ReferenceCountBuffer(dataWidth = dataWidth)
    case "StreamFIFO" => new StreamFIFO(dataWidth = dataWidth)
    case "ParameterStore" => new ParameterStore(Seq(4, 2), Seq(1, 4), Seq(true, true))
    case "SkidBuffer" => new SkidBuffer(dataWidth)
    case "StreamFork" => new StreamFork(dataWidth)
    case "StreamArbiter" => new StreamArbiter(dataWidth)
    case "RoundRobinArbiter" => new RoundRobinArbiter(dataWidth)
    case other => throw new IllegalArgumentException(s"unsupported component $other")
  }

  def main(args: Array[String]): Unit = {
    require(
      args.length >= 2,
      "usage: ComponentElaborate <target-directory> <component> [data-width] [acc-width]"
    )
    val dataWidth = if (args.length > 2) args(2).toInt else 8
    val accWidth = if (args.length > 3) args(3).toInt else 32
    require(dataWidth >= 4 && dataWidth <= 16 && accWidth >= 16 && accWidth <= 64)
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      component(args(1), dataWidth, accWidth),
      Array("--target-dir", args(0)),
      Array("--disable-all-randomization")
    )
  }
}
