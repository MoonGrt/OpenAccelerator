package accel

import spinal.core._

/** Classifies an IR opcode for the generic network scheduler.
  *
  * The decoder is deliberately stateless. Each backend can therefore choose
  * how a family is scheduled without duplicating the stable opcode grouping in
  * its main controller.
  */
private[accel] final class NetworkDispatcher extends Component {
  import NetworkOpcode._

  val io = new Bundle {
    val opcode = in UInt (32 bits)
    val linear = out Bool ()
    val matrix = out Bool ()
    val convolution = out Bool ()
    val pooling = out Bool ()
    val reduction = out Bool ()
    val normalization = out Bool ()
    val softmax = out Bool ()
    val zeroCopy = out Bool ()
  }

  io.linear := io.opcode === Linear
  io.matrix := io.opcode === MatMul
  io.convolution := io.opcode === Conv || io.opcode === Depthwise || io.opcode === Pointwise
  io.pooling := io.opcode === MaxPool || io.opcode === AvgPool
  io.reduction :=
    io.opcode === Gap || io.opcode === Mean || io.opcode === ReduceSum || io.opcode === ReduceMax
  io.normalization :=
    io.opcode === LayerNorm || io.opcode === AffineLayerNorm || io.opcode === RMSNorm
  io.softmax := io.opcode === Softmax || io.opcode === MaskedSoftmax
  io.zeroCopy := io.opcode === Identity || io.opcode === Flatten || io.opcode === Reshape
}
