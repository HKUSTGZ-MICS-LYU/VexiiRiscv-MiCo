package vexiiriscv.execute.coral

import vexiiriscv.ParamSimple

/** Explicit memory-mode contracts; hardware cannot verify software buffer handoff. */
object CoralRvvMemoryConfig {
  def validateMemoryMode(p: ParamSimple): Unit = {
    require(!p.withCoralRvvMemory || (!p.withMmu &&
      (!p.lsuL1Enable || p.lsuL1Coherency || p.coralRvvSoftwareCacheMaintenance)),
      "Coral RVV memory requires no MMU and coherent LSU L1 or explicit software cache maintenance")
    if (p.coralRvvSoftwareCacheMaintenance) {
      require(p.withCoralRvvMemory && p.lsuL1Enable,
        "Coral software cache maintenance requires vector memory and enabled LSU L1")
      require(!p.lsuL1Coherency && !p.withRvcbmLlc,
        "Coral software cache maintenance requires non-coherent L1 and local (not LLC) CBO")
      require(p.extension.withZicbom,
        "Coral software cache maintenance requires --with-rvZcbm (Zicbom)")
      require(p.coralRvvVramBytes == 0,
        "Coral software cache maintenance uses ordinary shared memory, not private VRAM")
    }
  }

  /** Call before SoC legalization implicitly enables coherent L1 for L2/Hub. */
  def validateTopology(p: ParamSimple, withL2Cache: Boolean, withHub: Boolean): Unit = {
    if (p.coralRvvSoftwareCacheMaintenance) {
      require(!withL2Cache && !withHub,
        "Coral software cache maintenance requires L1 without L2 or Hub")
    }
  }

  /** Hub alone is not an instantiated coherent home. */
  def validateSocMemory(p: ParamSimple, withL2Cache: Boolean): Unit = {
    validateMemoryMode(p)
    require(!p.withCoralRvvMemory || !p.lsuL1Enable || withL2Cache ||
      p.coralRvvSoftwareCacheMaintenance,
      "Coral RVV memory with LSU L1 requires the L2 coherent home or explicit software cache maintenance")
  }
}
