package accel

// Modern 28x28 MNIST LeNet-5 with bit-exact streamed int8 parameters.

import spinal.core._

class LeNet5 extends Component {
  val io = new Bundle {
    val EN = in Bool()
    val kernelValid = in Bool()
    val kernelReady = out Bool()
    val kernelData = in SInt(8 bits)
    val weightValid = in Bool()
    val weightReady = out Bool()
    val weightData = in SInt(8 bits)
    val biasValid = in Bool()
    val biasReady = out Bool()
    val biasData = in SInt(32 bits)
    val shiftValid = in Bool()
    val shiftReady = out Bool()
    val shiftData = in UInt(6 bits)
    val inputValid = in Bool()
    val inputReady = out Bool()
    val inputData = in SInt(8 bits)
    val scoreValid = out Bool()
    val scoreReady = in Bool()
    val scoreIndex = out UInt(4 bits)
    val scoreData = out SInt(32 bits)
    val outputValid = out Bool()
    val outputReady = in Bool()
    val outputPayload = out UInt(4 bits)
  }
  noIoPrefix()
  io.kernelValid.setName("kernel_valid"); io.kernelReady.setName("kernel_ready")
  io.kernelData.setName("kernel_data"); io.weightValid.setName("weight_valid")
  io.weightReady.setName("weight_ready"); io.weightData.setName("weight_data")
  io.biasValid.setName("bias_valid"); io.biasReady.setName("bias_ready")
  io.biasData.setName("bias_data"); io.shiftValid.setName("shift_valid")
  io.shiftReady.setName("shift_ready"); io.shiftData.setName("shift_data")
  io.inputValid.setName("input_valid"); io.inputReady.setName("input_ready")
  io.inputData.setName("input_data"); io.scoreValid.setName("score_valid")
  io.scoreReady.setName("score_ready"); io.scoreIndex.setName("score_index")
  io.scoreData.setName("score_data"); io.outputValid.setName("output_valid")
  io.outputReady.setName("output_ready"); io.outputPayload.setName("output_payload")

  object State extends SpinalEnum {
    val load, conv1State, pool1State, conv2State, pool2State,
      fc1State, fc2State, fc3State, scoreState, outputState = newElement()
  }
  val state = Reg(State()) init(State.load)
  val image = Mem(SInt(8 bits), 784)
  val kernels = Mem(SInt(8 bits), 2550)
  val weights = Mem(SInt(8 bits), 41640)
  val biases = Mem(SInt(32 bits), 236)
  val shifts = Vec(Reg(UInt(6 bits)) init(0), 4)
  val conv1 = Mem(SInt(8 bits), 3456)
  val pool1 = Mem(SInt(8 bits), 864)
  val conv2 = Mem(SInt(8 bits), 1024)
  val pool2 = Mem(SInt(8 bits), 256)
  val fc1 = Mem(SInt(8 bits), 120)
  val fc2 = Mem(SInt(8 bits), 84)
  val scores = Mem(SInt(32 bits), 10)

  val kernelCount = Reg(UInt(12 bits)) init(0)
  val weightCount = Reg(UInt(16 bits)) init(0)
  val biasCount = Reg(UInt(8 bits)) init(0)
  val shiftCount = Reg(UInt(3 bits)) init(0)
  val imageCount = Reg(UInt(10 bits)) init(0)
  val oc = Reg(UInt(5 bits)) init(0)
  val row = Reg(UInt(5 bits)) init(0)
  val col = Reg(UInt(5 bits)) init(0)
  val tap = Reg(UInt(9 bits)) init(0)
  val neuron = Reg(UInt(7 bits)) init(0)
  val scoreCount = Reg(UInt(4 bits)) init(0)
  val accumulator = Reg(SInt(32 bits)) init(0)
  val bestScore = Reg(SInt(32 bits)) init(0)
  val bestClass = Reg(UInt(4 bits)) init(0)

  val parametersLoaded = kernelCount === 2550 && weightCount === 41640 &&
    biasCount === 236 && shiftCount === 4
  io.kernelReady := state === State.load && imageCount === 0 && kernelCount < 2550
  io.weightReady := state === State.load && imageCount === 0 && weightCount < 41640
  io.biasReady := state === State.load && imageCount === 0 && biasCount < 236
  io.shiftReady := state === State.load && imageCount === 0 && shiftCount < 4
  io.inputReady := state === State.load && parametersLoaded && io.EN && imageCount < 784
  io.scoreValid := state === State.scoreState
  io.scoreIndex := scoreCount
  io.scoreData := scores.readAsync(scoreCount.resized)
  io.outputValid := state === State.outputState
  io.outputPayload := bestClass

  when(io.kernelValid && io.kernelReady) {
    kernels.write(kernelCount.resized, io.kernelData); kernelCount := kernelCount + 1
  }
  when(io.weightValid && io.weightReady) {
    weights.write(weightCount.resized, io.weightData); weightCount := weightCount + 1
  }
  when(io.biasValid && io.biasReady) {
    biases.write(biasCount.resized, io.biasData); biasCount := biasCount + 1
  }
  when(io.shiftValid && io.shiftReady) {
    shifts(shiftCount.resized) := io.shiftData; shiftCount := shiftCount + 1
  }

  val macLhs = SInt(8 bits); val macRhs = SInt(8 bits)
  macLhs := 0; macRhs := 0
  switch(state) {
    is(State.conv1State) {
      macLhs := image.readAsync(((row + tap / 5) * 28 + col + tap % 5).resized)
      macRhs := kernels.readAsync((oc * 25 + tap).resized)
    }
    is(State.conv2State) {
      val channel = tap / 25
      val kernelIndex = tap % 25
      macLhs := pool1.readAsync((channel * 144 + (row + kernelIndex / 5) * 12 +
        col + kernelIndex % 5).resized)
      macRhs := kernels.readAsync((150 + oc * 150 + tap).resized)
    }
    is(State.fc1State) {
      macLhs := pool2.readAsync(tap.resized)
      macRhs := weights.readAsync((neuron * 256 + tap).resized)
    }
    is(State.fc2State) {
      macLhs := fc1.readAsync(tap.resized)
      val address = U(30720, 16 bits) + neuron.resize(16) * U(120, 16 bits) + tap.resize(16)
      macRhs := weights.readAsync(address.resized)
    }
    is(State.fc3State) {
      macLhs := fc2.readAsync(tap.resized)
      macRhs := weights.readAsync((40800 + neuron * 84 + tap).resized)
    }
    default { }
  }
  val macNext = (accumulator + (macLhs * macRhs).resize(32)).resize(32)

  def activate(value: SInt, shift: UInt): SInt = {
    val rounding = UInt(64 bits)
    rounding := 0
    when(shift =/= 0) { rounding := (U(1, 64 bits) |<< (shift - 1)).resize(64) }
    val scaled = ((value.resize(64).asUInt + rounding) |>> shift).resize(64)
    val result = SInt(8 bits)
    result := 0
    when(value > 0) {
      when(scaled > 127) { result := 127 } otherwise { result := scaled(7 downto 0).asSInt }
    }
    result
  }
  def max4(a: SInt, b: SInt, c: SInt, d: SInt): SInt = {
    val ab = Mux(a > b, a, b); val cd = Mux(c > d, c, d)
    Mux(ab > cd, ab, cd)
  }

  when(io.inputValid && io.inputReady) {
    image.write(imageCount.resized, io.inputData); imageCount := imageCount + 1
    when(imageCount === 783) {
      state := State.conv1State; oc := 0; row := 0; col := 0; tap := 0
      accumulator := biases.readAsync(U(0, 8 bits))
    }
  }
  switch(state) {
    is(State.conv1State) {
      when(tap === 24) {
        conv1.write((oc * 576 + row * 24 + col).resized, activate(macNext, shifts(0))); tap := 0
        when(col === 23) { col := 0
          when(row === 23) { row := 0
            when(oc === 5) {
              oc := 0
              state := State.pool1State
              accumulator := 0
            } otherwise {
              oc := oc + 1
              accumulator := biases.readAsync((oc + 1).resized)
            }
          } otherwise { row := row + 1; accumulator := biases.readAsync(oc.resized) }
        } otherwise { col := col + 1; accumulator := biases.readAsync(oc.resized) }
      } otherwise { accumulator := macNext; tap := tap + 1 }
    }
    is(State.pool1State) {
      val base = oc * 576 + row * 48 + col * 2
      pool1.write((oc * 144 + row * 12 + col).resized, max4(
        conv1.readAsync(base.resized), conv1.readAsync((base + 1).resized),
        conv1.readAsync((base + 24).resized), conv1.readAsync((base + 25).resized)))
      when(col === 11) { col := 0
        when(row === 11) { row := 0
          when(oc === 5) { oc := 0; tap := 0; state := State.conv2State
            accumulator := biases.readAsync(U(6, 8 bits))
          } otherwise { oc := oc + 1 }
        } otherwise { row := row + 1 }
      } otherwise { col := col + 1 }
    }
    is(State.conv2State) {
      when(tap === 149) {
        conv2.write((oc * 64 + row * 8 + col).resized, activate(macNext, shifts(1))); tap := 0
        when(col === 7) { col := 0
          when(row === 7) { row := 0
            when(oc === 15) {
              oc := 0
              state := State.pool2State
              accumulator := 0
            } otherwise {
              oc := oc + 1
              accumulator := biases.readAsync((7 + oc).resized)
            }
          } otherwise { row := row + 1; accumulator := biases.readAsync((6 + oc).resized) }
        } otherwise { col := col + 1; accumulator := biases.readAsync((6 + oc).resized) }
      } otherwise { accumulator := macNext; tap := tap + 1 }
    }
    is(State.pool2State) {
      val base = oc * 64 + row * 16 + col * 2
      pool2.write((oc * 16 + row * 4 + col).resized, max4(
        conv2.readAsync(base.resized), conv2.readAsync((base + 1).resized),
        conv2.readAsync((base + 8).resized), conv2.readAsync((base + 9).resized)))
      when(col === 3) { col := 0
        when(row === 3) { row := 0
          when(oc === 15) { neuron := 0; tap := 0; state := State.fc1State
            accumulator := biases.readAsync(U(22, 8 bits))
          } otherwise { oc := oc + 1 }
        } otherwise { row := row + 1 }
      } otherwise { col := col + 1 }
    }
    is(State.fc1State) {
      when(tap === 255) {
        fc1.write(neuron.resized, activate(macNext, shifts(2))); tap := 0
        when(neuron === 119) { neuron := 0; state := State.fc2State
          accumulator := biases.readAsync(U(142, 8 bits))
        } otherwise { neuron := neuron + 1; accumulator := biases.readAsync((U(23, 8 bits) + neuron.resize(8)).resized) }
      } otherwise { accumulator := macNext; tap := tap + 1 }
    }
    is(State.fc2State) {
      when(tap === 119) {
        fc2.write(neuron.resized, activate(macNext, shifts(3))); tap := 0
        when(neuron === 83) { neuron := 0; state := State.fc3State
          accumulator := biases.readAsync(U(226, 8 bits))
        } otherwise { neuron := neuron + 1; accumulator := biases.readAsync((143 + neuron).resized) }
      } otherwise { accumulator := macNext; tap := tap + 1 }
    }
    is(State.fc3State) {
      when(tap === 83) {
        scores.write(neuron.resized, macNext); tap := 0
        when(neuron === 0 || macNext > bestScore) { bestScore := macNext; bestClass := neuron.resized }
        when(neuron === 9) {
          scoreCount := 0
          state := State.scoreState
        } otherwise {
          neuron := neuron + 1
          accumulator := biases.readAsync((227 + neuron).resized)
        }
      } otherwise { accumulator := macNext; tap := tap + 1 }
    }
    is(State.scoreState) {
      when(io.scoreValid && io.scoreReady) {
        when(scoreCount === 9) { state := State.outputState } otherwise { scoreCount := scoreCount + 1 }
      }
    }
    is(State.outputState) {
      when(io.outputReady) {
        state := State.load; imageCount := 0; oc := 0; row := 0; col := 0
        tap := 0; neuron := 0; bestScore := 0; bestClass := 0
      }
    }
    default { }
  }
}

object LeNet5Gen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "rtl"
    SpinalConfig(targetDirectory = target, oneFilePerComponent = true)
      .generateVerilog(new LeNet5)
  }
}
