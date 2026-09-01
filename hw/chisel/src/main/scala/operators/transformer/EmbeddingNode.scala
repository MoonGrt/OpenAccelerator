package operators.transformer

import chisel3._

/** Combinational boundary for one embedding-table element.
  *
  * The network scheduler calculates the table address and supplies its value;
  * this node owns the common invalid-token behavior and signed extension.
  */
class EmbeddingNode extends Module {
  val io = IO(new Bundle {
    val tokenId = Input(UInt(8.W))
    val vocabularySize = Input(UInt(16.W))
    val tableValue = Input(SInt(32.W))
    val tokenError = Output(Bool())
    val result = Output(SInt(64.W))
  })

  io.tokenError := io.tokenId.pad(16) >= io.vocabularySize
  io.result := Mux(io.tokenError, 0.S, io.tableValue.pad(64))
}
