package operators.norm

import chisel3._
import chisel3.util._

/** Fixed-length integer LayerNorm without affine gamma/beta. */
class LayerNorm(elements: Int = 4, outputScale: Int = 32) extends Module {
  require(elements >= 1 && outputScale >= 1)
  private val indexWidth = math.max(1, log2Ceil(elements))
  val io = IO(new Bundle {
    val input_valid = Input(Bool())
    val input_ready = Output(Bool())
    val input_data = Input(SInt(8.W))
    val output_valid = Output(Bool())
    val output_ready = Input(Bool())
    val output_data = Output(SInt(8.W))
  })

  val sLoad :: sVariance :: sOutput :: Nil = Enum(3)
  val state = RegInit(sLoad)
  val memory = Reg(Vec(elements, SInt(8.W)))
  val index = RegInit(0.U(indexWidth.W))
  val sum = RegInit(0.S(32.W))
  val mean = RegInit(0.S(32.W))
  val varianceSum = RegInit(0.U(32.W))
  val denominator = RegInit(1.U(16.W))
  val sumNext = sum + io.input_data.pad(32)
  val difference = memory(index).pad(32) - mean
  val square = (difference * difference)(31, 0).asUInt
  val varianceNext = varianceSum + square
  val variance = varianceNext / elements.U

  def integerSqrt(value: UInt): UInt = {
    var root = 0.U(16.W)
    for (bit <- 15 to 0 by -1) {
      val trial = root | (1.U(16.W) << bit)
      root = Mux(trial * trial <= value, trial, root)
    }
    root
  }

  val normalized = difference * outputScale.S / denominator.zext
  io.input_ready := state === sLoad
  io.output_valid := state === sOutput
  io.output_data := Mux(
    normalized > 127.S,
    127.S(8.W),
    Mux(normalized < -128.S, -128.S(8.W), normalized(7, 0).asSInt)
  )

  switch(state) {
    is(sLoad) {
      when(io.input_valid && io.input_ready) {
        memory(index) := io.input_data
        when(index === (elements - 1).U) {
          mean := sumNext / elements.S
          sum := 0.S; index := 0.U; varianceSum := 0.U; state := sVariance
        }.otherwise { sum := sumNext; index := index + 1.U }
      }
    }
    is(sVariance) {
      when(index === (elements - 1).U) {
        val root = integerSqrt(variance)
        denominator := Mux(root === 0.U, 1.U, root)
        varianceSum := 0.U; index := 0.U; state := sOutput
      }.otherwise { varianceSum := varianceNext; index := index + 1.U }
    }
    is(sOutput) {
      when(io.output_valid && io.output_ready) {
        when(index === (elements - 1).U) { index := 0.U; state := sLoad }
          .otherwise(index := index + 1.U)
      }
    }
  }
}
