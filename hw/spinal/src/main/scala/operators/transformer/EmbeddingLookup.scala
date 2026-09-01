package operators.transformer

import spinal.core._

/** Row-major token embedding table with sequential parameter loading. */
class EmbeddingLookup(
    dataWidth: Int = 8,
    tokenWidth: Int = 16,
    vocabSize: Int = 4,
    embeddingDim: Int = 3
) extends Component {
  require(dataWidth >= 1 && tokenWidth >= 1 && vocabSize >= 1 && embeddingDim >= 1)
  private val tableElements = vocabSize * embeddingDim
  private val loadWidth = math.max(1, log2Up(tableElements))
  private val indexWidth = math.max(1, log2Up(embeddingDim))
  private val addressWidth = math.max(1, log2Up(tableElements))

  val io = new Bundle {
    val parameterValid = in Bool ()
    val parameterReady = out Bool ()
    val parameterData = in SInt (dataWidth bits)
    val tableLoaded = out Bool ()
    val tokenValid = in Bool ()
    val tokenReady = out Bool ()
    val tokenId = in UInt (tokenWidth bits)
    val tokenError = out Bool ()
    val outputValid = out Bool ()
    val outputReady = in Bool ()
    val outputData = out SInt (dataWidth bits)
    val outputIndex = out UInt (indexWidth bits)
    val outputLast = out Bool ()
  }

  private val table = Vec(Reg(SInt(dataWidth bits)), tableElements)
  private val loadIndex = Reg(UInt(loadWidth bits)) init 0
  private val loaded = Reg(Bool()) init False
  private val active = Reg(Bool()) init False
  private val activeToken = Reg(UInt(tokenWidth bits)) init 0
  private val activeIndex = Reg(UInt(indexWidth bits)) init 0
  private val lookupAddress =
    (activeToken.resize(addressWidth) * embeddingDim + activeIndex.resize(addressWidth))
      .resize(addressWidth)

  io.parameterReady := !loaded
  io.tableLoaded := loaded
  io.tokenError := io.tokenValid && io.tokenId >= vocabSize
  io.tokenReady := loaded && !active && !io.tokenError
  io.outputValid := active
  io.outputData := Mux(active, table(lookupAddress), S(0, dataWidth bits))
  io.outputIndex := activeIndex
  io.outputLast := active && activeIndex === embeddingDim - 1

  when(io.parameterValid && io.parameterReady) {
    table(loadIndex) := io.parameterData
    when(loadIndex === tableElements - 1) {
      loadIndex := 0
      loaded := True
    }.otherwise {
      loadIndex := loadIndex + 1
    }
  }

  when(io.tokenValid && io.tokenReady) {
    active := True
    activeToken := io.tokenId
    activeIndex := 0
  }.elsewhen(io.outputValid && io.outputReady) {
    when(io.outputLast) {
      active := False
      activeIndex := 0
    }.otherwise {
      activeIndex := activeIndex + 1
    }
  }
}
