package operators

import spinal.core._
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
class MemoryStreamTestTop extends Component {
  val io = new Bundle {
    val windowInputValid = in Bool (); val windowInputReady = out Bool ()
    val windowInputData = in SInt (8 bits); val windowOutputValid = out Bool ()
    val windowOutputReady = in Bool (); val windows = out Vec (SInt(8 bits), 9)
    val fifoInputValid = in Bool (); val fifoInputReady = out Bool ()
    val fifoInputData = in SInt (8 bits); val fifoOutputValid = out Bool ()
    val fifoOutputReady = in Bool (); val fifoOutputData = out SInt (8 bits)
    val arbiterInputValid = in Bits (3 bits); val arbiterInputReady = out Bits (3 bits)
    val arbiterInputData = in Bits (24 bits); val arbiterOutputValid = out Bool ()
    val arbiterOutputReady = in Bool (); val arbiterOutputData = out Bits (8 bits)
    val arbiterOutputIndex = out UInt (2 bits)
    val tensorClear = in Bool (); val tensorWriteValid = in Bits (4 bits)
    val tensorWriteReady = out Bits (4 bits); val tensorWriteAddress = in Bits (16 bits)
    val tensorWriteData = in Bits (32 bits); val tensorWriteConflict = out Bool ()
    val tensorReadAddress = in Bits (8 bits); val tensorReadData = out Bits (16 bits)
    val tensorTransactionValid = out Bool ()
    val referenceWriteValid = in Bool (); val referenceWriteReady = out Bool ()
    val referenceWriteAddress = in UInt (2 bits); val referenceWriteData = in SInt (8 bits)
    val referenceReadAddress = in Bits (6 bits); val referenceReadData = out Bits (24 bits)
    val referenceConsumerValid = out Bits (3 bits); val referenceConsumerRelease = in Bits (3 bits)
    val embeddingParameterValid = in Bool (); val embeddingParameterReady = out Bool ()
    val embeddingParameterData = in SInt (8 bits); val embeddingTableLoaded = out Bool ()
    val embeddingTokenValid = in Bool (); val embeddingTokenReady = out Bool ()
    val embeddingTokenId = in UInt (16 bits); val embeddingTokenError = out Bool ()
    val embeddingOutputValid = out Bool (); val embeddingOutputReady = in Bool ()
    val embeddingOutputData = out SInt (8 bits); val embeddingOutputIndex = out UInt (2 bits)
    val embeddingOutputLast = out Bool ()
    val kvClear = in Bool (); val kvAppendValid = in Bool (); val kvAppendReady = out Bool ()
    val kvAppendKey = in SInt (8 bits); val kvAppendValue = in SInt (8 bits)
    val kvVisibleTokens = out UInt (3 bits); val kvFull = out Bool ()
    val kvReadValid = in Bool (); val kvReadReady = out Bool (); val kvReadIsValue = in Bool ()
    val kvReadToken = in UInt (2 bits); val kvReadElement = in UInt (2 bits)
    val kvReadError = out Bool (); val kvResponseValid = out Bool ()
    val kvResponseReady = in Bool (); val kvResponseData = out SInt (8 bits)
  }
  val window = new TensorWindowBuffer(5, 4, 3, 1)
  window.io.inputValid := io.windowInputValid; io.windowInputReady := window.io.inputReady
  window.io.inputData := io.windowInputData; io.windowOutputValid := window.io.outputValid
  window.io.outputReady := io.windowOutputReady
  for (index <- 0 until 9)
    io.windows(index) := window.io.outputWindow(index * 8 + 7 downto index * 8).asSInt
  val fifo = new StreamFIFO(4)
  fifo.io.inputValid := io.fifoInputValid; io.fifoInputReady := fifo.io.inputReady
  fifo.io.inputData := io.fifoInputData; io.fifoOutputValid := fifo.io.outputValid
  fifo.io.outputReady := io.fifoOutputReady; io.fifoOutputData := fifo.io.outputData

  val arbiter = new RoundRobinArbiter(dataWidth = 8, inputs = 3)
  arbiter.io.inputValid := io.arbiterInputValid
  for (index <- 0 until 3)
    arbiter.io.inputData(index) := io.arbiterInputData(index * 8 + 7 downto index * 8)
  io.arbiterInputReady := arbiter.io.inputReady
  io.arbiterOutputValid := arbiter.io.outputValid
  arbiter.io.outputReady := io.arbiterOutputReady
  io.arbiterOutputData := arbiter.io.outputData
  io.arbiterOutputIndex := arbiter.io.outputIndex

  val tensor = new TensorBuffer(elements = 16, readPorts = 2, writePorts = 4, banks = 4)
  tensor.io.clear := io.tensorClear
  tensor.io.writeValid := io.tensorWriteValid.asBools
  for (index <- 0 until 4) {
    tensor.io.writeAddress(index) :=
      io.tensorWriteAddress(4 * index + 3 downto 4 * index).asUInt
    tensor.io.writeData(index) := io.tensorWriteData(8 * index + 7 downto 8 * index).asSInt
  }
  io.tensorWriteReady := tensor.io.writeReady.asBits
  io.tensorWriteConflict := tensor.io.writeConflict
  for (index <- 0 until 2)
    tensor.io.readAddress(index) := io.tensorReadAddress(4 * index + 3 downto 4 * index).asUInt
  io.tensorReadData := tensor.io.readData.asBits
  io.tensorTransactionValid := tensor.io.transactionValid

  val reference = new ReferenceCountBuffer(dataWidth = 8, elements = 4, consumers = 3)
  reference.io.writeValid := io.referenceWriteValid
  io.referenceWriteReady := reference.io.writeReady
  reference.io.writeAddress := io.referenceWriteAddress
  reference.io.writeData := io.referenceWriteData
  for (index <- 0 until 3)
    reference.io.readAddress(index) := io.referenceReadAddress(2 * index + 1 downto 2 * index).asUInt
  io.referenceReadData := reference.io.readData.asBits
  io.referenceConsumerValid := reference.io.consumerValid
  reference.io.consumerRelease := io.referenceConsumerRelease

  val embedding = new EmbeddingLookup()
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

  val kv = new KvTensorBuffer()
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
