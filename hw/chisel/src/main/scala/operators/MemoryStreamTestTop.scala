package operators

import chisel3._
import memory.local.{
  KvTensorBuffer,
  ReferenceCountBuffer,
  StreamFIFO,
  TensorBuffer,
  TensorWindowBuffer
}
import memory.stream.RoundRobinArbiter
import operators.transformer.EmbeddingLookup

/** Local-memory and stream-control family used by the component regression. */
class MemoryStreamTestTop extends Module {
  val io = IO(new Bundle {
    val windowInputValid = Input(Bool()); val windowInputReady = Output(Bool())
    val windowInputData = Input(SInt(8.W)); val windowOutputValid = Output(Bool())
    val windowOutputReady = Input(Bool()); val windows = Output(Vec(9, SInt(8.W)))
    val fifoInputValid = Input(Bool()); val fifoInputReady = Output(Bool())
    val fifoInputData = Input(SInt(8.W)); val fifoOutputValid = Output(Bool())
    val fifoOutputReady = Input(Bool()); val fifoOutputData = Output(SInt(8.W))
    val arbiterInputValid = Input(UInt(3.W)); val arbiterInputReady = Output(UInt(3.W))
    val arbiterInputData = Input(UInt(24.W)); val arbiterOutputValid = Output(Bool())
    val arbiterOutputReady = Input(Bool()); val arbiterOutputData = Output(UInt(8.W))
    val arbiterOutputIndex = Output(UInt(2.W))
    val tensorClear = Input(Bool()); val tensorWriteValid = Input(UInt(4.W))
    val tensorWriteReady = Output(UInt(4.W)); val tensorWriteAddress = Input(UInt(16.W))
    val tensorWriteData = Input(UInt(32.W)); val tensorWriteConflict = Output(Bool())
    val tensorReadAddress = Input(UInt(8.W)); val tensorReadData = Output(UInt(16.W))
    val tensorTransactionValid = Output(Bool())
    val referenceWriteValid = Input(Bool()); val referenceWriteReady = Output(Bool())
    val referenceWriteAddress = Input(UInt(2.W)); val referenceWriteData = Input(SInt(8.W))
    val referenceReadAddress = Input(UInt(6.W)); val referenceReadData = Output(UInt(24.W))
    val referenceConsumerValid = Output(UInt(3.W)); val referenceConsumerRelease = Input(UInt(3.W))
    val embeddingParameterValid = Input(Bool()); val embeddingParameterReady = Output(Bool())
    val embeddingParameterData = Input(SInt(8.W)); val embeddingTableLoaded = Output(Bool())
    val embeddingTokenValid = Input(Bool()); val embeddingTokenReady = Output(Bool())
    val embeddingTokenId = Input(UInt(16.W)); val embeddingTokenError = Output(Bool())
    val embeddingOutputValid = Output(Bool()); val embeddingOutputReady = Input(Bool())
    val embeddingOutputData = Output(SInt(8.W)); val embeddingOutputIndex = Output(UInt(2.W))
    val embeddingOutputLast = Output(Bool())
    val kvClear = Input(Bool()); val kvAppendValid = Input(Bool())
    val kvAppendReady = Output(Bool()); val kvAppendKey = Input(SInt(8.W))
    val kvAppendValue = Input(SInt(8.W)); val kvVisibleTokens = Output(UInt(3.W))
    val kvFull = Output(Bool()); val kvReadValid = Input(Bool())
    val kvReadReady = Output(Bool()); val kvReadIsValue = Input(Bool())
    val kvReadToken = Input(UInt(2.W)); val kvReadElement = Input(UInt(2.W))
    val kvReadError = Output(Bool()); val kvResponseValid = Output(Bool())
    val kvResponseReady = Input(Bool()); val kvResponseData = Output(SInt(8.W))
  })
  val window = Module(new TensorWindowBuffer(5, 4, 3, 1))
  window.io.input_valid := io.windowInputValid; io.windowInputReady := window.io.input_ready
  window.io.input_data := io.windowInputData; io.windowOutputValid := window.io.output_valid
  window.io.output_ready := io.windowOutputReady
  for (index <- 0 until 9)
    io.windows(index) := window.io.output_window(index * 8 + 7, index * 8).asSInt
  val fifo = Module(new StreamFIFO(4))
  fifo.io.input_valid := io.fifoInputValid; io.fifoInputReady := fifo.io.input_ready
  fifo.io.input_data := io.fifoInputData; io.fifoOutputValid := fifo.io.output_valid
  fifo.io.output_ready := io.fifoOutputReady; io.fifoOutputData := fifo.io.output_data

  val arbiter = Module(new RoundRobinArbiter(dataWidth = 8, inputs = 3))
  arbiter.io.inputValid := VecInit((0 until 3).map(io.arbiterInputValid(_)))
  arbiter.io.inputData := VecInit((0 until 3).map(index => io.arbiterInputData(8 * index + 7, 8 * index)))
  io.arbiterInputReady := arbiter.io.inputReady.asUInt
  io.arbiterOutputValid := arbiter.io.outputValid
  arbiter.io.outputReady := io.arbiterOutputReady
  io.arbiterOutputData := arbiter.io.outputData
  io.arbiterOutputIndex := arbiter.io.outputIndex

  val tensor = Module(new TensorBuffer(elements = 16, readPorts = 2, writePorts = 4, banks = 4))
  tensor.io.clear := io.tensorClear
  tensor.io.writeValid := VecInit((0 until 4).map(io.tensorWriteValid(_)))
  tensor.io.writeAddress :=
    VecInit((0 until 4).map(index => io.tensorWriteAddress(4 * index + 3, 4 * index)))
  tensor.io.writeData :=
    VecInit((0 until 4).map(index => io.tensorWriteData(8 * index + 7, 8 * index).asSInt))
  io.tensorWriteReady := tensor.io.writeReady.asUInt
  io.tensorWriteConflict := tensor.io.writeConflict
  tensor.io.readAddress :=
    VecInit((0 until 2).map(index => io.tensorReadAddress(4 * index + 3, 4 * index)))
  io.tensorReadData := tensor.io.readData.asUInt
  io.tensorTransactionValid := tensor.io.transactionValid

  val reference = Module(new ReferenceCountBuffer(dataWidth = 8, elements = 4, consumers = 3))
  reference.io.writeValid := io.referenceWriteValid
  io.referenceWriteReady := reference.io.writeReady
  reference.io.writeAddress := io.referenceWriteAddress
  reference.io.writeData := io.referenceWriteData
  reference.io.readAddress := VecInit((0 until 3).map(index => io.referenceReadAddress(2 * index + 1, 2 * index)))
  io.referenceReadData := reference.io.readData.asUInt
  io.referenceConsumerValid := reference.io.consumerValid.asUInt
  reference.io.consumerRelease := VecInit((0 until 3).map(io.referenceConsumerRelease(_)))

  val embedding = Module(new EmbeddingLookup())
  embedding.io.parameterValid := io.embeddingParameterValid
  io.embeddingParameterReady := embedding.io.parameterReady
  embedding.io.parameterData := io.embeddingParameterData
  io.embeddingTableLoaded := embedding.io.tableLoaded
  embedding.io.tokenValid := io.embeddingTokenValid
  io.embeddingTokenReady := embedding.io.tokenReady
  embedding.io.tokenId := io.embeddingTokenId
  io.embeddingTokenError := embedding.io.tokenError
  io.embeddingOutputValid := embedding.io.outputValid
  embedding.io.outputReady := io.embeddingOutputReady
  io.embeddingOutputData := embedding.io.outputData
  io.embeddingOutputIndex := embedding.io.outputIndex
  io.embeddingOutputLast := embedding.io.outputLast

  val kv = Module(new KvTensorBuffer())
  kv.io.clear := io.kvClear
  kv.io.appendValid := io.kvAppendValid
  io.kvAppendReady := kv.io.appendReady
  kv.io.appendKey := io.kvAppendKey
  kv.io.appendValue := io.kvAppendValue
  io.kvVisibleTokens := kv.io.visibleTokens
  io.kvFull := kv.io.full
  kv.io.readValid := io.kvReadValid
  io.kvReadReady := kv.io.readReady
  kv.io.readIsValue := io.kvReadIsValue
  kv.io.readToken := io.kvReadToken
  kv.io.readElement := io.kvReadElement
  io.kvReadError := kv.io.readError
  io.kvResponseValid := kv.io.responseValid
  kv.io.responseReady := io.kvResponseReady
  io.kvResponseData := kv.io.responseData
}
