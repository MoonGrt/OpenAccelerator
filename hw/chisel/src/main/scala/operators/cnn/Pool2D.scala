package operators.cnn

import chisel3._

/** One combinational signed-int8 2x2 max/average pooling cell. */
class NNPool2x2 extends RawModule {
  val a = IO(Input(SInt(8.W)))
  val b = IO(Input(SInt(8.W)))
  val c = IO(Input(SInt(8.W)))
  val d = IO(Input(SInt(8.W)))
  val mode = IO(Input(Bool()))
  val result = IO(Output(SInt(8.W)))

  val ab = Mux(a > b, a, b)
  val cd = Mux(c > d, c, d)
  val maximum = Mux(ab > cd, ab, cd)
  val sum = a.pad(32) + b.pad(32) + c.pad(32) + d.pad(32)
  val average = sum / 4.S
  result := Mux(mode, average(7, 0).asSInt, maximum)
}
