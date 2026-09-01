package memory.local

import spinal.core._

/** Append-only key/value storage with token-granular visibility. */
class KvTensorBuffer(
    dataWidth: Int = 8,
    maxTokens: Int = 4,
    elementsPerToken: Int = 3
) extends Component {
  require(dataWidth >= 1 && maxTokens >= 1 && elementsPerToken >= 1)
  private val totalElements = maxTokens * elementsPerToken
  private val tokenWidth = math.max(1, log2Up(maxTokens))
  private val elementWidth = math.max(1, log2Up(elementsPerToken))
  private val lengthWidth = math.max(1, log2Up(maxTokens + 1))
  private val addressWidth = math.max(1, log2Up(totalElements))

  val io = new Bundle {
    val clear = in Bool ()
    val appendValid = in Bool ()
    val appendReady = out Bool ()
    val appendKey = in SInt (dataWidth bits)
    val appendValue = in SInt (dataWidth bits)
    val visibleTokens = out UInt (lengthWidth bits)
    val full = out Bool ()
    val readValid = in Bool ()
    val readReady = out Bool ()
    val readIsValue = in Bool ()
    val readToken = in UInt (tokenWidth bits)
    val readElement = in UInt (elementWidth bits)
    val readError = out Bool ()
    val responseValid = out Bool ()
    val responseReady = in Bool ()
    val responseData = out SInt (dataWidth bits)
  }

  private val keyMemory = Vec(Reg(SInt(dataWidth bits)), totalElements)
  private val valueMemory = Vec(Reg(SInt(dataWidth bits)), totalElements)
  private val length = Reg(UInt(lengthWidth bits)) init 0
  private val appendElement = Reg(UInt(elementWidth bits)) init 0
  private val responsePending = Reg(Bool()) init False
  private val responseRegister = Reg(SInt(dataWidth bits)) init 0
  private val appendAddress =
    (length.resize(addressWidth) * elementsPerToken + appendElement.resize(addressWidth))
      .resize(addressWidth)
  private val readAddress =
    (io.readToken.resize(addressWidth) * elementsPerToken + io.readElement.resize(addressWidth))
      .resize(addressWidth)
  private val readInRange = io.readToken.resize(lengthWidth) < length && io.readElement < elementsPerToken

  io.visibleTokens := length
  io.full := length === maxTokens
  io.appendReady := !io.clear && !io.full
  io.readError := io.readValid && !readInRange
  io.readReady := !io.clear && (!responsePending || io.responseReady) && readInRange
  io.responseValid := responsePending
  io.responseData := responseRegister

  when(io.clear) {
    length := 0
    appendElement := 0
    responsePending := False
    responseRegister := 0
  }.otherwise {
    when(io.appendValid && io.appendReady) {
      keyMemory(appendAddress) := io.appendKey
      valueMemory(appendAddress) := io.appendValue
      when(appendElement === elementsPerToken - 1) {
        appendElement := 0
        length := length + 1
      }.otherwise {
        appendElement := appendElement + 1
      }
    }

    when(io.responseValid && io.responseReady) {
      responsePending := False
    }
    when(io.readValid && io.readReady) {
      responseRegister := Mux(io.readIsValue, valueMemory(readAddress), keyMemory(readAddress))
      responsePending := True
    }
  }
}
