package accel

import compute.tile._
import compute.primitive._
import operators.cnn._

import misc._
import spinal.core._
import spinal.lib._
import spinal.lib.bus.amba3.apb._

/**
 * LeNet-5 CNN Network Configuration
 *
 * Network Architecture:
 * Input: 28×28 grayscale image
 * Conv1: 6 filters of 5×5 -> Output: 6×24×24
 * Pool1: 2×2 max pooling -> Output: 6×12×12
 * Conv2: 12 filters of 5×5 -> Output: 12×8×8
 * Pool2: 2×2 max pooling -> Output: 12×4×4
 * Flatten: 12×4×4 -> 192
 * FC1: 192 -> 10 (output classes)
 */
case class LeNet5Config(
  dataWidth    : Int = 8,          // bits per pixel
  weightWidth  : Int = 8,          // bits per weight
  biasWidth    : Int = 8,          // bits per bias
  inputSize    : Int = 28,         // input image size
  numClasses   : Int = 10,         // number of output classes
  useBias      : Boolean = true,   // whether to use bias
  quantization : Boolean = false   // whether to use quantization
)

/**
 * Simplified LeNet-5 for demonstration (single channel processing)
 */
class SimpleLeNet5(config: LeNet5Config) extends Component {
  import config._
  val io = new Bundle {
    val EN = in Bool()
    val kernel1 = slave(Stream(SInt(dataWidth bits)))
    val kernel2 = slave(Stream(SInt(dataWidth bits)))
    val weight = slave(Stream(SInt(weightWidth bits)))
    val bias = useBias generate in SInt(biasWidth bits)
    val input = slave(Stream(SInt(dataWidth bits)))
    val output = master(Stream(SInt(dataWidth bits)))
  }
  noIoPrefix()

  // ============================================================================
  // Convolution Layer 1: 5×5 -> Output: 24×24
  // ============================================================================
  val conv1_config = ConvConfig(
    dataWidth = 8,
    convWidth = 8,
    rowNum = 28,
    colNum = 28,
    kernelWidth = 8,
    kernelSize = 5,
    kernelShift = 4,
    rowNumDyn = false,
    padding = 0,
    stride = 1)
  val conv1 = new Conv2D(conv1_config)
  conv1.io.EN := io.EN
  conv1.io.pre <> io.input
  conv1.io.kernel <> io.kernel1

  // ============================================================================
  // ReLU Activation after Conv1
  // ============================================================================
  val relu1 = new ReLU(ReLUConfig(dataWidth, dataWidth, 0, "relu"))
  relu1.io.pre <> conv1.io.post

  // ============================================================================
  // Max Pooling Layer 1: 2×2 max pooling -> Output: 12×12
  // ============================================================================
  val pool1_config = MaxPoolConfig(
    dataWidth = dataWidth,
    rowNum = 24,
    kernelSize = 2,
    padding = 0,
    stride = 2,
    rowNumDyn = false
  )
  val pool1 = new MaxPool(pool1_config)
  pool1.io.EN := io.EN
  pool1.io.pre <> relu1.io.post

  // ============================================================================
  // Convolution Layer 2: 5×5 -> Output: 8×8
  // ============================================================================
  val conv2_config = ConvConfig(
    dataWidth = dataWidth,
    convWidth = dataWidth,
    rowNum = 12,
    colNum = 12,
    kernelWidth = 8,
    kernelSize = 5,
    kernelShift = 4,
    rowNumDyn = false,
    padding = 0,
    stride = 1)
  val conv2 = new Conv2D(conv2_config)
  conv2.io.EN := io.EN
  conv2.io.pre <> pool1.io.post
  conv2.io.kernel <> io.kernel2

  // ============================================================================
  // ReLU Activation after Conv2
  // ============================================================================
  val relu2 = new ReLU(ReLUConfig(dataWidth, dataWidth, 0, "relu"))
  relu2.io.pre <> conv2.io.post

  // ============================================================================
  // Max Pooling Layer 2: 2×2 max pooling -> Output: 4×4
  // ============================================================================
  val pool2_config = MaxPoolConfig(
    dataWidth = dataWidth,
    rowNum = 8,
    kernelSize = 2,
    padding = 0,
    stride = 2,
    rowNumDyn = false
  )
  val pool2 = new MaxPool(pool2_config)
  pool2.io.EN := io.EN
  pool2.io.pre <> relu2.io.post

  // ============================================================================
  // Fully Connected Layer: 4×4 -> 10
  // ============================================================================
  val fc_config = FullConnectConfig(
    inputWidth = dataWidth,
    outputWidth = dataWidth,
    weightWidth = weightWidth,
    biasWidth = biasWidth,
    inputSize = 4*4,
    useBias = useBias,
    quantization = quantization
  )
  val fcLayer = new FullConnect(fc_config)
  fcLayer.io.EN := io.EN
  fcLayer.io.pre <> pool2.io.post
  fcLayer.io.weight <> io.weight
  if (useBias) { fcLayer.io.bias <> io.bias }

  // ============================================================================
  // Output
  // ============================================================================
  io.output <> fcLayer.io.post
}

/**
 * LeNet-5 CNN Network
 */
class LeNet5(config: LeNet5Config) extends Component {
  import config._
  val io = new Bundle {
    val EN = in Bool()
    val kernel = slave(Stream(SInt(dataWidth bits)))
    val weight = slave(Stream(SInt(weightWidth bits)))
    val bias = if (useBias) slave(Stream(SInt(biasWidth bits))) else null
    val input = slave(Stream(SInt(dataWidth bits)))
    val output = master(Stream(UInt(log2Up(numClasses) bits)))
  }
  noIoPrefix()

  // ============================================================================
  // Convolution Layer Steam Map
  // ============================================================================
  val kernelMapCfg = StreamMapConfig(
    dataWidth = 8,
    streamSize = Seq(
      6 * 5 * 5,
      6 * 5 * 5 * 12
    )
  )
  val kernelMap = new StreamMap(kernelMapCfg)
  kernelMap.io.streamIn <> io.kernel

  // ============================================================================
  // Convolution Layer 1: 6 kernels of 5×5 -> Output: 6×24×24
  // ============================================================================
  val convLayer1_config = Conv2DLayerConfig(
    convNum = 6,
    convConfig = ConvConfig(
      dataWidth = 8,
      convWidth = 32,
      rowNum = 28,
      colNum = 28,
      kernelSize = 5,
      kernelShift = 0,
      // insigned = false, // imagetype is unsigned
      rowNumDyn = false,
      padding = 0,
      stride = 1))
  val convLayer1 = new Conv2DLayer(convLayer1_config)
  convLayer1.io.EN := io.EN
  convLayer1.io.pre <> io.input
  convLayer1.io.kernel <> kernelMap.io.streamOut(0)

  // ============================================================================
  // ReLU Activation after Conv1
  // ============================================================================
  val reluLayer1_config = ReLULayerConfig(
    reluNum = 6,
    reluConfig = ReLUConfig(
      indataWidth = 32,
      outdataWidth = 8,
      reluShift = 10,
      activationType = "relu"))
  val reluLayer1 = new ReLULayer(reluLayer1_config)
  reluLayer1.io.pre <> convLayer1.io.post

  // ============================================================================
  // Max Pooling Layer 1: 2×2 max pooling -> Output: 6×12×12
  // ============================================================================
  val poolLayer1_config = MaxPoolLayerConfig(
    maxpoolNum = 6,
    maxpoolConfig = MaxPoolConfig(
      dataWidth = 8,
      rowNum = 24,
      colNum = 24,
      kernelSize = 2,
      padding = 0,
      stride = 2,
      rowNumDyn = false))
  val poolLayer1 = new MaxPoolLayer(poolLayer1_config)
  poolLayer1.io.EN := io.EN
  poolLayer1.io.pre <> reluLayer1.io.post

  // ============================================================================
  // Convolution Layer 2: 12×6 kernels of 5×5 -> Output: 12×8×8
  // ============================================================================
  val convLayer2_config = Conv2DLayerConfig(
    convNum = 12,
    convConfig = ConvConfig(
      channelNum = 6,
      dataWidth = 8,
      convWidth = 32,
      rowNum = 12,
      colNum = 12,
      shiftType = "none",
      kernelSize = 5,
      kernelShift = 0,
      rowNumDyn = false,
      padding = 0,
      stride = 1))
  val convLayer2 = new Conv3DLayer(convLayer2_config)
  convLayer2.io.EN := io.EN
  convLayer2.io.kernel <> kernelMap.io.streamOut(1)
  convLayer2.io.pre <> poolLayer1.io.post

  // ============================================================================
  // ReLU Activation after Conv2
  // ============================================================================
  val reluLayer2_config = ReLULayerConfig(
    reluNum = 12,
    reluConfig = ReLUConfig(
      indataWidth = 32,
      outdataWidth = 8,
      reluShift = 10,
      activationType = "relu"))
  val reluLayer2 = new ReLULayer(reluLayer2_config)
  reluLayer2.io.pre <> convLayer2.io.post

  // ============================================================================
  // Max Pooling Layer 2: 2×2 max pooling -> Output: 12×4×4
  // ============================================================================
  val poolLayer2_config = MaxPoolLayerConfig(
    maxpoolNum = 12,
    maxpoolConfig = MaxPoolConfig(
      dataWidth = 8,
      rowNum = 8,
      colNum = 8,
      shiftType = "none",
      kernelSize = 2,
      padding = 0,
      stride = 2,
      rowNumDyn = false))
  val poolLayer2 = new MaxPoolLayer(poolLayer2_config)
  poolLayer2.io.EN := io.EN
  poolLayer2.io.pre <> reluLayer2.io.post

  // ============================================================================
  // Fully Connected Layer: 12×4×4 -> 10
  // ============================================================================
  val fc_config = FullConnectLayerConfig(
    fullconnectNum = numClasses,
    fullconnectConfig = FullConnectConfig(
      kernelNum = 12,
      inputWidth = 8,
      outputWidth = 32,
      weightWidth = weightWidth,
      biasWidth = biasWidth,
      inputSize = 4*4*12,
      useBias = useBias,
      quantization = quantization))
  val fcLayer = new FullConnect2DLayer(fc_config)
  fcLayer.io.EN := io.EN
  fcLayer.io.weight <> io.weight
  if (useBias) { fcLayer.io.bias <> io.bias }
  fcLayer.io.pre <> poolLayer2.io.post
  fcLayer.io.post.ready := io.output.ready

  // ============================================================================
  // Output
  // ============================================================================
  // Max Result
  val max = new Max(32, numClasses, false, true)
  max.io.data := fcLayer.io.post.payload
  // Output Stream
  io.output.valid := fcLayer.io.post.valid
  io.output.payload := max.io.idx
}

class LeNet5BlackBox(clk: ClockDomain, config: LeNet5Config) extends BlackBox {
  import config._
  setDefinitionName("LeNet5")
  val io = new Bundle {
    val clk = in Bool()
    val reset = in Bool()
    val EN = in Bool()
    val kernel = slave(Stream(SInt(dataWidth bits)))
    val weight = slave(Stream(SInt(weightWidth bits)))
    val bias = if (useBias) slave(Stream(SInt(biasWidth bits))) else null
    val input = slave(Stream(SInt(dataWidth bits)))
    val output = master(Stream(UInt(log2Up(numClasses) bits)))
  }
  noIoPrefix()
  mapClockDomain(clk, clock = io.clk, reset = io.reset)
}


/**
 * LeNet-5 CNN Network with APB3 Interface
 */
case class Apb3LeNet5Config(addressWidth: Int = 8, dataWidth: Int = 32)
class Apb3LeNet5(apbCfg: Apb3LeNet5Config, lenet5Cfg: LeNet5Config) extends Component {
  import lenet5Cfg._
  val io = new Bundle {
    val apb = slave(Apb3(apbCfg.addressWidth, apbCfg.dataWidth))
    val kernel = slave(Stream(SInt(dataWidth bits)))
    val weight = slave(Stream(SInt(weightWidth bits)))
    val bias = if (useBias) slave(Stream(SInt(biasWidth bits))) else null
    val input = slave(Stream(SInt(dataWidth bits)))
    val interrupt = out Bool()
  }
  noIoPrefix()

  //---------------------------
  // 寄存器定义
  //---------------------------
  val CR = Reg(UInt(32 bits)) init(0)  // Control Register
  val SR = Reg(UInt(32 bits)) init(0)  // Status Register
  val DR = Reg(UInt(32 bits)) init(0)  // Data Register

  // EN信号来自CR bit 0
  val en = CR(0)

  //---------------------------
  // LeNet5 核心实例化
  //---------------------------
  val lenet5 = new LeNet5(lenet5Cfg)

  lenet5.io.EN := en
  lenet5.io.kernel << io.kernel
  lenet5.io.weight << io.weight
  if (useBias) lenet5.io.bias << io.bias
  lenet5.io.input << io.input

  //---------------------------
  // 读取推理结果
  //---------------------------
  // 当lenet5输出有效时，捕获结果
  when(lenet5.io.output.valid) {
    DR := lenet5.io.output.payload.resize(32)
    SR(0) := True // 推理完成标志
  }

  //---------------------------
  // 中断输出
  //---------------------------
  io.interrupt := SR(0) // 当完成时拉高

  //---------------------------
  // APB3 寄存器映射
  //---------------------------
  val apbCtrl = Apb3SlaveFactory(io.apb)
  // CR 写
  apbCtrl.write(CR, 0x00)
  // SR 读（只读）
  apbCtrl.read(SR, 0x04)
  // DR 读
  apbCtrl.read(DR, 0x08)
  // 可选：写SR清除完成标志
  apbCtrl.onWrite(0x04){
    SR(0) := False
  }

  //---------------------------
  // TODO: 可以根据需要扩展更多控制位，比如启动、复位、模式选择等
  //---------------------------
}

/* ----------------------------------------------------------------------------- */
/* ---------------------------------- Demo Gen --------------------------------- */
/* ----------------------------------------------------------------------------- */
// object SimpleLeNet5Gen {
//   def main(args: Array[String]): Unit = {
//     val config = LeNet5Config(
//       dataWidth = 8,
//       weightWidth = 8,
//       biasWidth = 8,
//       inputSize = 28,
//       numClasses = 10,
//       useBias = true,
//       quantization = false
//     )
//     // Generate simplified LeNet-5
//     SpinalConfig(targetDirectory = "rtl").generateVerilog(
//       new SimpleLeNet5(config)
//     )
//   }
// }

// object LeNet5Gen {
//   def main(args: Array[String]): Unit = {
//     val config = LeNet5Config(
//       dataWidth = 8,
//       weightWidth = 8,
//       biasWidth = 8,
//       inputSize = 28,
//       numClasses = 10,
//       useBias = true,
//       quantization = false
//     )
//     // Generate Complete LeNet-5
//     SpinalConfig(targetDirectory = "rtl").generateVerilog(
//       new LeNet5(config)
//     )
//   }
// }

// object Apb3LeNet5Gen {
//   def main(args: Array[String]): Unit = {
//     val apbCfg = Apb3LeNet5Config()
//     val lenet5Cfg = LeNet5Config(
//       dataWidth = 8,
//       weightWidth = 8,
//       biasWidth = 8,
//       numClasses = 10,
//       useBias = false,
//       quantization = false
//     )
//     SpinalConfig(targetDirectory = "rtl").generateVerilog(new Apb3LeNet5(apbCfg, lenet5Cfg))
//   }
// }


/* ---------------------------------------------------------------------------- */
/* --------------------------------- TestBench -------------------------------- */
/* ---------------------------------------------------------------------------- */
/**
 * Test bench for LeNet-5
 */
class LeNet5TestBench(config: LeNet5Config) extends Component {
  val cnn = new LeNet5BlackBox(ClockDomain.current, config)

  // ----------------------------
  // Initialize input data Mem
  // ----------------------------
  val inputMem = Mem(SInt(8 bits), wordCount = 28*28)
  val convWMem = Mem(SInt(8 bits), wordCount = 6*5*5 + 6*5*5*12)
  val fcWMem = Mem(SInt(8 bits), wordCount = 4*4*12*10)
  // Basic calculation test
  // // MemTools.initMem(inputMem, "nets/LeNet5/dataset/png2txt/output/test_bin.txt", "bin")
  // MemTools.initMem(inputMem, "nets/LeNet5/weight/0.txt", "bin")
  // MemTools.initMem(convWMem, "nets/LeNet5/weight/cw.txt", "sdec")
  // MemTools.initMem(fcWMem, "nets/LeNet5/weight/fcw.txt", "sdec")
  // LeNet-5 calculation test
  MemTools.initMem(inputMem, "nets/LeNet5/test/bar.txt", "bin")
  MemTools.initMem(convWMem, "nets/LeNet5/test/sobel.txt", "sdec")
  MemTools.initMem(fcWMem, "nets/LeNet5/test/fcw.txt", "sdec")

  // ----------------------------
  // Drive logic
  // ----------------------------
  // Enable
  cnn.io.EN := ~cnn.io.kernel.ready && ~cnn.io.weight.ready
  cnn.io.output.ready := True

  // Kernel driver
  val kernelWCnt = Reg(UInt(log2Up(6*5*5+6*5*5*12) bits)) init(0)
  cnn.io.kernel.valid := kernelWCnt < convWMem.wordCount
  cnn.io.kernel.payload := convWMem.readAsync(kernelWCnt)
  when(cnn.io.kernel.fire) { kernelWCnt := kernelWCnt + 1 }
  // FC Weight driver
  val fcWCnt = Reg(UInt(log2Up(4*4*12*10) bits)) init(0)
  cnn.io.weight.valid := fcWCnt < fcWMem.wordCount
  cnn.io.weight.payload := fcWMem.readAsync(fcWCnt)
  when(cnn.io.weight.fire) { fcWCnt := fcWCnt + 1 }
  // Input driver
  val inputCnt = Reg(UInt(log2Up(28*28) bits)) init(0)
  cnn.io.input.valid := (inputCnt < inputMem.wordCount) && cnn.io.EN
  cnn.io.input.payload := inputMem.readAsync(inputCnt)
  when(cnn.io.input.fire) { inputCnt := inputCnt + 1 }

  // Print output results
  when(cnn.io.output.valid){ report(s"LeNet5 Output = ${cnn.io.output.payload}") }
}

object LeNet5TBGen {
  def main(args: Array[String]): Unit = {
    val apbCfg = Apb3LeNet5Config()
    val lenet5Cfg = LeNet5Config(
      dataWidth = 8,
      weightWidth = 8,
      biasWidth = 8,
      numClasses = 10,
      useBias = false,
      quantization = false
    )
    SpinalConfig(targetDirectory = "rtl").generateVerilog(new Apb3LeNet5(apbCfg, lenet5Cfg))
    SpinalConfig(targetDirectory = "rtl").generateVerilog(new LeNet5TestBench(lenet5Cfg))
  }
}
