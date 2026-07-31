package accel

// Modern 28x28 MNIST LeNet-5 with bit-exact streamed int8 parameters.

import chisel3._
import chisel3.util._

class LeNet5 extends RawModule {
  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val EN = IO(Input(Bool()))
  val kernel_valid = IO(Input(Bool()))
  val kernel_ready = IO(Output(Bool()))
  val kernel_data = IO(Input(SInt(8.W)))
  val weight_valid = IO(Input(Bool()))
  val weight_ready = IO(Output(Bool()))
  val weight_data = IO(Input(SInt(8.W)))
  val bias_valid = IO(Input(Bool()))
  val bias_ready = IO(Output(Bool()))
  val bias_data = IO(Input(SInt(32.W)))
  val shift_valid = IO(Input(Bool()))
  val shift_ready = IO(Output(Bool()))
  val shift_data = IO(Input(UInt(6.W)))
  val input_valid = IO(Input(Bool()))
  val input_ready = IO(Output(Bool()))
  val input_data = IO(Input(SInt(8.W)))
  val score_valid = IO(Output(Bool()))
  val score_ready = IO(Input(Bool()))
  val score_index = IO(Output(UInt(4.W)))
  val score_data = IO(Output(SInt(32.W)))
  val output_valid = IO(Output(Bool()))
  val output_ready = IO(Input(Bool()))
  val output_payload = IO(Output(UInt(4.W)))

  withClockAndReset(clk, reset) {
    val sLoad :: sConv1 :: sPool1 :: sConv2 :: sPool2 :: sFc1 :: sFc2 :: sFc3 :: sScore :: sOutput :: Nil = Enum(10)
    val state = RegInit(sLoad)
    val image = Mem(784, SInt(8.W))
    val kernels = Mem(2550, SInt(8.W))
    val weights = Mem(41640, SInt(8.W))
    val biases = Mem(236, SInt(32.W))
    val shifts = Reg(Vec(4, UInt(6.W)))
    val conv1 = Mem(3456, SInt(8.W))
    val pool1 = Mem(864, SInt(8.W))
    val conv2 = Mem(1024, SInt(8.W))
    val pool2 = Mem(256, SInt(8.W))
    val fc1 = Mem(120, SInt(8.W))
    val fc2 = Mem(84, SInt(8.W))
    val scores = Mem(10, SInt(32.W))

    val kernelCount = RegInit(0.U(12.W))
    val weightCount = RegInit(0.U(16.W))
    val biasCount = RegInit(0.U(8.W))
    val shiftCount = RegInit(0.U(3.W))
    val imageCount = RegInit(0.U(10.W))
    val oc = RegInit(0.U(5.W))
    val row = RegInit(0.U(5.W))
    val col = RegInit(0.U(5.W))
    val tap = RegInit(0.U(9.W))
    val neuron = RegInit(0.U(7.W))
    val scoreCount = RegInit(0.U(4.W))
    val accumulator = RegInit(0.S(32.W))
    val bestScore = RegInit(0.S(32.W))
    val bestClass = RegInit(0.U(4.W))

    val parametersLoaded = kernelCount === 2550.U && weightCount === 41640.U &&
      biasCount === 236.U && shiftCount === 4.U
    kernel_ready := state === sLoad && imageCount === 0.U && kernelCount < 2550.U
    weight_ready := state === sLoad && imageCount === 0.U && weightCount < 41640.U
    bias_ready := state === sLoad && imageCount === 0.U && biasCount < 236.U
    shift_ready := state === sLoad && imageCount === 0.U && shiftCount < 4.U
    input_ready := state === sLoad && parametersLoaded && EN && imageCount < 784.U
    score_valid := state === sScore
    score_index := scoreCount
    score_data := scores(scoreCount)
    output_valid := state === sOutput
    output_payload := bestClass

    when(kernel_valid && kernel_ready) {
      kernels.write(kernelCount, kernel_data); kernelCount := kernelCount + 1.U
    }
    when(weight_valid && weight_ready) {
      weights.write(weightCount, weight_data); weightCount := weightCount + 1.U
    }
    when(bias_valid && bias_ready) {
      biases.write(biasCount, bias_data); biasCount := biasCount + 1.U
    }
    when(shift_valid && shift_ready) {
      shifts(shiftCount(1, 0)) := shift_data; shiftCount := shiftCount + 1.U
    }

    val macLhs = WireDefault(0.S(8.W))
    val macRhs = WireDefault(0.S(8.W))
    when(state === sConv1) {
      macLhs := image((row + tap / 5.U) * 28.U + col + tap % 5.U)
      macRhs := kernels(oc * 25.U + tap)
    }.elsewhen(state === sConv2) {
      val channel = tap / 25.U
      val kernelIndex = tap % 25.U
      macLhs := pool1(channel * 144.U + (row + kernelIndex / 5.U) * 12.U +
        col + kernelIndex % 5.U)
      macRhs := kernels(150.U + oc * 150.U + tap)
    }.elsewhen(state === sFc1) {
      macLhs := pool2(tap); macRhs := weights(neuron * 256.U + tap)
    }.elsewhen(state === sFc2) {
      val address = 30720.U(16.W) + neuron.pad(16) * 120.U(16.W) + tap.pad(16)
      macLhs := fc1(tap); macRhs := weights(address)
    }.elsewhen(state === sFc3) {
      macLhs := fc2(tap); macRhs := weights(40800.U + neuron * 84.U + tap)
    }
    val macNext = Wire(SInt(32.W))
    macNext := accumulator + macLhs * macRhs

    def activate(value: SInt, shift: UInt): SInt = {
      val halves = VecInit((0 until 64).map { amount =>
        (if (amount == 0) BigInt(0) else BigInt(1) << (amount - 1)).U(64.W)
      })
      val rounded = value.pad(64).asUInt + halves(shift)
      val shifted = rounded >> shift
      Mux(value <= 0.S, 0.S(8.W),
        Mux(shifted > 127.U, 127.S(8.W), shifted(7, 0).asSInt))
    }
    def max4(a: SInt, b: SInt, c: SInt, d: SInt): SInt = {
      val ab = Mux(a > b, a, b); val cd = Mux(c > d, c, d)
      Mux(ab > cd, ab, cd)
    }

    when(input_valid && input_ready) {
      image.write(imageCount, input_data); imageCount := imageCount + 1.U
      when(imageCount === 783.U) {
        state := sConv1; oc := 0.U; row := 0.U; col := 0.U; tap := 0.U
        accumulator := biases(0.U)
      }
    }

    switch(state) {
      is(sConv1) {
        when(tap === 24.U) {
          conv1.write(oc * 576.U + row * 24.U + col, activate(macNext, shifts(0)))
          tap := 0.U
          when(col === 23.U) { col := 0.U
            when(row === 23.U) { row := 0.U
              when(oc === 5.U) { oc := 0.U; state := sPool1; accumulator := 0.S }
                .otherwise { oc := oc + 1.U; accumulator := biases(oc + 1.U) }
            }.otherwise { row := row + 1.U; accumulator := biases(oc) }
          }.otherwise { col := col + 1.U; accumulator := biases(oc) }
        }.otherwise { accumulator := macNext; tap := tap + 1.U }
      }
      is(sPool1) {
        val base = oc * 576.U + row * 48.U + col * 2.U
        pool1.write(oc * 144.U + row * 12.U + col,
          max4(conv1(base), conv1(base + 1.U), conv1(base + 24.U), conv1(base + 25.U)))
        when(col === 11.U) { col := 0.U
          when(row === 11.U) { row := 0.U
            when(oc === 5.U) { oc := 0.U; tap := 0.U; state := sConv2; accumulator := biases(6.U) }
              .otherwise { oc := oc + 1.U }
          }.otherwise { row := row + 1.U }
        }.otherwise { col := col + 1.U }
      }
      is(sConv2) {
        when(tap === 149.U) {
          conv2.write(oc * 64.U + row * 8.U + col, activate(macNext, shifts(1)))
          tap := 0.U
          when(col === 7.U) { col := 0.U
            when(row === 7.U) { row := 0.U
              when(oc === 15.U) { oc := 0.U; state := sPool2; accumulator := 0.S }
                .otherwise { oc := oc + 1.U; accumulator := biases(7.U + oc) }
            }.otherwise { row := row + 1.U; accumulator := biases(6.U + oc) }
          }.otherwise { col := col + 1.U; accumulator := biases(6.U + oc) }
        }.otherwise { accumulator := macNext; tap := tap + 1.U }
      }
      is(sPool2) {
        val base = oc * 64.U + row * 16.U + col * 2.U
        pool2.write(oc * 16.U + row * 4.U + col,
          max4(conv2(base), conv2(base + 1.U), conv2(base + 8.U), conv2(base + 9.U)))
        when(col === 3.U) { col := 0.U
          when(row === 3.U) { row := 0.U
            when(oc === 15.U) { neuron := 0.U; tap := 0.U; state := sFc1; accumulator := biases(22.U) }
              .otherwise { oc := oc + 1.U }
          }.otherwise { row := row + 1.U }
        }.otherwise { col := col + 1.U }
      }
      is(sFc1) {
        when(tap === 255.U) {
          fc1.write(neuron, activate(macNext, shifts(2))); tap := 0.U
          when(neuron === 119.U) { neuron := 0.U; state := sFc2; accumulator := biases(142.U) }
            .otherwise { neuron := neuron + 1.U; accumulator := biases(neuron.pad(8) + 23.U(8.W)) }
        }.otherwise { accumulator := macNext; tap := tap + 1.U }
      }
      is(sFc2) {
        when(tap === 119.U) {
          fc2.write(neuron, activate(macNext, shifts(3))); tap := 0.U
          when(neuron === 83.U) { neuron := 0.U; state := sFc3; accumulator := biases(226.U) }
            .otherwise { neuron := neuron + 1.U; accumulator := biases(143.U + neuron) }
        }.otherwise { accumulator := macNext; tap := tap + 1.U }
      }
      is(sFc3) {
        when(tap === 83.U) {
          scores.write(neuron, macNext); tap := 0.U
          when(neuron === 0.U || macNext > bestScore) { bestScore := macNext; bestClass := neuron }
          when(neuron === 9.U) { scoreCount := 0.U; state := sScore }
            .otherwise { neuron := neuron + 1.U; accumulator := biases(227.U + neuron) }
        }.otherwise { accumulator := macNext; tap := tap + 1.U }
      }
      is(sScore) {
        when(score_valid && score_ready) {
          when(scoreCount === 9.U) { state := sOutput }
            .otherwise { scoreCount := scoreCount + 1.U }
        }
      }
      is(sOutput) {
        when(output_ready) {
          state := sLoad; imageCount := 0.U; oc := 0.U; row := 0.U; col := 0.U
          tap := 0.U; neuron := 0.U; bestScore := 0.S; bestClass := 0.U
        }
      }
    }
  }
}

object LeNet5Elaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/chisel"
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new LeNet5, Array("--target-dir", target), Array("--disable-all-randomization"))
  }
}
