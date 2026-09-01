package operators.transformer

import chisel3._
import chisel3.util._

/** Row-major token embedding table with sequential parameter loading.
  *
  * A token is accepted only after the complete table has been loaded. Each
  * accepted token emits `embeddingDim` signed elements. Output state is held
  * while the consumer applies backpressure.
  */
class EmbeddingLookup(
    dataWidth: Int = 8,
    tokenWidth: Int = 16,
    vocabSize: Int = 4,
    embeddingDim: Int = 3
) extends Module {
  require(dataWidth >= 1 && tokenWidth >= 1 && vocabSize >= 1 && embeddingDim >= 1)
  private val tableElements = vocabSize * embeddingDim
  private val loadWidth = math.max(1, log2Ceil(tableElements))
  private val indexWidth = math.max(1, log2Ceil(embeddingDim))
  private val addressWidth = math.max(1, log2Ceil(tableElements))

  val io = IO(new Bundle {
    val parameterValid = Input(Bool())
    val parameterReady = Output(Bool())
    val parameterData = Input(SInt(dataWidth.W))
    val tableLoaded = Output(Bool())
    val tokenValid = Input(Bool())
    val tokenReady = Output(Bool())
    val tokenId = Input(UInt(tokenWidth.W))
    val tokenError = Output(Bool())
    val outputValid = Output(Bool())
    val outputReady = Input(Bool())
    val outputData = Output(SInt(dataWidth.W))
    val outputIndex = Output(UInt(indexWidth.W))
    val outputLast = Output(Bool())
  })

  private val table = Reg(Vec(tableElements, SInt(dataWidth.W)))
  private val loadIndex = RegInit(0.U(loadWidth.W))
  private val loaded = RegInit(false.B)
  private val active = RegInit(false.B)
  private val activeToken = RegInit(0.U(tokenWidth.W))
  private val activeIndex = RegInit(0.U(indexWidth.W))
  private val lookupAddress =
    (activeToken * embeddingDim.U + activeIndex)(addressWidth - 1, 0)

  io.parameterReady := !loaded
  io.tableLoaded := loaded
  io.tokenError := io.tokenValid && io.tokenId >= vocabSize.U
  io.tokenReady := loaded && !active && !io.tokenError
  io.outputValid := active
  io.outputData := Mux(active, table(lookupAddress), 0.S)
  io.outputIndex := activeIndex
  io.outputLast := active && activeIndex === (embeddingDim - 1).U

  when(io.parameterValid && io.parameterReady) {
    table(loadIndex) := io.parameterData
    when(loadIndex === (tableElements - 1).U) {
      loadIndex := 0.U
      loaded := true.B
    }.otherwise {
      loadIndex := loadIndex + 1.U
    }
  }

  when(io.tokenValid && io.tokenReady) {
    active := true.B
    activeToken := io.tokenId
    activeIndex := 0.U
  }.elsewhen(io.outputValid && io.outputReady) {
    when(io.outputLast) {
      active := false.B
      activeIndex := 0.U
    }.otherwise {
      activeIndex := activeIndex + 1.U
    }
  }
}
