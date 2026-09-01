package memory.local

import chisel3._
import chisel3.util._

/** Append-only key/value storage with token-granular visibility.
  *
  * One append handshake stores a key/value element pair. The visible length
  * advances only after all elements of the token have been accepted. Reads use
  * a one-entry elastic response so payload remains stable during backpressure.
  */
class KvTensorBuffer(
    dataWidth: Int = 8,
    maxTokens: Int = 4,
    elementsPerToken: Int = 3
) extends Module {
  require(dataWidth >= 1 && maxTokens >= 1 && elementsPerToken >= 1)
  private val totalElements = maxTokens * elementsPerToken
  private val tokenWidth = math.max(1, log2Ceil(maxTokens))
  private val elementWidth = math.max(1, log2Ceil(elementsPerToken))
  private val lengthWidth = math.max(1, log2Ceil(maxTokens + 1))
  private val addressWidth = math.max(1, log2Ceil(totalElements))

  val io = IO(new Bundle {
    val clear = Input(Bool())
    val appendValid = Input(Bool())
    val appendReady = Output(Bool())
    val appendKey = Input(SInt(dataWidth.W))
    val appendValue = Input(SInt(dataWidth.W))
    val visibleTokens = Output(UInt(lengthWidth.W))
    val full = Output(Bool())
    val readValid = Input(Bool())
    val readReady = Output(Bool())
    val readIsValue = Input(Bool())
    val readToken = Input(UInt(tokenWidth.W))
    val readElement = Input(UInt(elementWidth.W))
    val readError = Output(Bool())
    val responseValid = Output(Bool())
    val responseReady = Input(Bool())
    val responseData = Output(SInt(dataWidth.W))
  })

  private val keyMemory = Reg(Vec(totalElements, SInt(dataWidth.W)))
  private val valueMemory = Reg(Vec(totalElements, SInt(dataWidth.W)))
  private val length = RegInit(0.U(lengthWidth.W))
  private val appendElement = RegInit(0.U(elementWidth.W))
  private val responsePending = RegInit(false.B)
  private val responseRegister = RegInit(0.S(dataWidth.W))
  private val appendAddress =
    (length * elementsPerToken.U + appendElement)(addressWidth - 1, 0)
  private val readAddress =
    (io.readToken * elementsPerToken.U + io.readElement)(addressWidth - 1, 0)
  private val readInRange = io.readToken < length && io.readElement < elementsPerToken.U

  io.visibleTokens := length
  io.full := length === maxTokens.U
  io.appendReady := !io.clear && !io.full
  io.readError := io.readValid && !readInRange
  io.readReady := !io.clear && (!responsePending || io.responseReady) && readInRange
  io.responseValid := responsePending
  io.responseData := responseRegister

  when(io.clear) {
    length := 0.U
    appendElement := 0.U
    responsePending := false.B
    responseRegister := 0.S
  }.otherwise {
    when(io.appendValid && io.appendReady) {
      keyMemory(appendAddress) := io.appendKey
      valueMemory(appendAddress) := io.appendValue
      when(appendElement === (elementsPerToken - 1).U) {
        appendElement := 0.U
        length := length + 1.U
      }.otherwise {
        appendElement := appendElement + 1.U
      }
    }

    when(io.responseValid && io.responseReady) {
      responsePending := false.B
    }
    when(io.readValid && io.readReady) {
      responseRegister := Mux(io.readIsValue, valueMemory(readAddress), keyMemory(readAddress))
      responsePending := true.B
    }
  }
}
