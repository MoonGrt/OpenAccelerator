package operators.transformer

import spinal.core._

/** Combinational boundary for one embedding-table element. */
class EmbeddingNode extends Component {
  val io = new Bundle {
    val tokenId = in UInt (8 bits)
    val vocabularySize = in UInt (16 bits)
    val tableValue = in SInt (32 bits)
    val tokenError = out Bool ()
    val result = out SInt (64 bits)
  }

  io.tokenError := io.tokenId.resize(16) >= io.vocabularySize
  io.result := Mux(io.tokenError, S(0, 64 bits), io.tableValue.resize(64))
}
