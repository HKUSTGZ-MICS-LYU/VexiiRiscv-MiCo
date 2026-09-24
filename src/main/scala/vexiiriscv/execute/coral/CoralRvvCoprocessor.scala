package vexiiriscv.execute.coral

import spinal.core._
import spinal.lib._

/** Host-independent wrapper around the Coral bridge. This boundary preserves the
  * bridge's RV32 instruction subset, completion timing, and memory limitations
  * without adding buffering.
  */
class CoralRvvCoprocessor(repositoryRoot: String = ".", withMemory: Boolean = false,
                          vramAt: BigInt = 0, vramBytes: Int = 0) extends Component {
  val io = new Bundle {
    val control = slave(CoralRvvControl())
    val memory = master(CoralRvvMemoryBus())
    val local = master(CoralRvvLocalBus())
  }

  val bridge = new CoralRvvBridge(repositoryRoot, withMemory, vramAt, vramBytes)
  bridge.io.host <> io.control.host
  bridge.io.vstart := io.control.vstart
  bridge.io.vxrm := io.control.vxrm
  bridge.io.vxsat := io.control.vxsat
  io.control.config := bridge.io.config
  io.control.completed := bridge.io.completed
  io.control.saturation << bridge.io.saturation
  io.memory <> bridge.io.memory
  io.local <> bridge.io.local
}
