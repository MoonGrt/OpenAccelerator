package accel

import chisel3._
import chisel3.util._

/** Classifies an IR opcode for the generic network scheduler.
  *
  * The decoder is deliberately stateless. Each backend can therefore choose
  * how a family is scheduled without duplicating the stable opcode grouping in
  * its main controller.
  */
private[accel] final class NetworkDispatcher extends Module {
  import NetworkOpcode._

  val io = IO(new Bundle {
    val opcode = Input(UInt(32.W))
    val linear = Output(Bool())
    val matrix = Output(Bool())
    val convolution = Output(Bool())
    val pooling = Output(Bool())
    val reduction = Output(Bool())
    val normalization = Output(Bool())
    val softmax = Output(Bool())
    val zeroCopy = Output(Bool())
  })

  io.linear := io.opcode === Linear.U
  io.matrix := io.opcode === MatMul.U
  io.convolution := Seq(Conv, Depthwise, Pointwise).map(op => io.opcode === op.U).reduce(_ || _)
  io.pooling := io.opcode === MaxPool.U || io.opcode === AvgPool.U
  io.reduction := Seq(Gap, Mean, ReduceSum, ReduceMax).map(op => io.opcode === op.U).reduce(_ || _)
  io.normalization :=
    io.opcode === LayerNorm.U || io.opcode === AffineLayerNorm.U || io.opcode === RMSNorm.U
  io.softmax := io.opcode === Softmax.U || io.opcode === MaskedSoftmax.U
  io.zeroCopy := Seq(Identity, Flatten, Reshape).map(op => io.opcode === op.U).reduce(_ || _)
}
