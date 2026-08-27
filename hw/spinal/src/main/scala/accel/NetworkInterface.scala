package accel

import spinal.core._

/** Stable ready/valid interface of a generated network.
  *
  * `noIoPrefix` and the explicit names preserve the flat snake_case ABI expected by the C++ runtime
  * while the Scala implementation can use readable camelCase identifiers.
  */
private[accel] final class NetworkInterface extends Bundle {
  val enable = in Bool ()

  val paramValid = in Bool ()
  val paramReady = out Bool ()
  val paramId = in UInt (16 bits)
  val paramData = in SInt (32 bits)

  val inputValid = in Bool ()
  val inputReady = out Bool ()
  val inputData = in SInt (8 bits)

  val scoreValid = out Bool ()
  val scoreReady = in Bool ()
  val scoreIndex = out UInt (16 bits)
  val scoreData = out SInt (32 bits)

  val classValid = out Bool ()
  val classReady = in Bool ()
  val classData = out UInt (16 bits)

  paramValid.setName("param_valid")
  paramReady.setName("param_ready")
  paramId.setName("param_id")
  paramData.setName("param_data")
  inputValid.setName("input_valid")
  inputReady.setName("input_ready")
  inputData.setName("input_data")
  scoreValid.setName("score_valid")
  scoreReady.setName("score_ready")
  scoreIndex.setName("score_index")
  scoreData.setName("score_data")
  classValid.setName("class_valid")
  classReady.setName("class_ready")
  classData.setName("class_data")
}
